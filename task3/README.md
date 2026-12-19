# Task 3｜Introduction to GPU

> 2026-12-19 · [Zero to SGLang 第 3 章：GPU 入门](https://datawhalechina.github.io/zero-to-sglang/ch/part1/%E7%AC%AC3%E7%AB%A0_GPU%E5%85%A5%E9%97%A8.html)

**核心脉络**：CPU 为**延迟**优化（重控制、大缓存、少而精），GPU 为**吞吐量**优化（海量 ALU + 高带宽 HBM + Warp 切换隐藏延迟）。理解 GPU 只需抓住三条主线：**硬件层级（GPC -> SM -> Core）**、**执行模型（SIMT：Block -> Warp -> Thread）**、**内存层级（HBM -> L2 -> L1/Shared -> Register）**，三者共同决定了 LLM 推理为什么离不开 GPU。

---

## 1. 硬件架构：CPU vs GPU 与 A100 拓扑

GPU 计算单元（CUDA 核心）的演进路径：`固定管线 Shader -> 统一渲染架构 & CUDA -> 通用计算时代`。GPU 仍需由 **CPU 负责调度**，二者在芯片面积分配与存储设计上的核心差异如下：

![GPU 架构示意 1](assets/gpu-evolution-1.png)

![GPU 架构示意 2](assets/gpu-evolution-2.png)

![CPU 与 GPU 结构对比](assets/cpu-vs-gpu.png)

| 对比维度 | CPU（如 Xeon） | GPU（如 A100） |
| :--- | :--- | :--- |
| **优化目标** | 低延迟（单线程极速完成复杂逻辑） | 高吞吐量（海量并行处理同质计算） |
| **芯片面积分配** | 大量控制逻辑（乱序/分支预测/推测执行）+ 大缓存 | 极少控制逻辑 + 海量 ALU（如 A100 6912 个 FP32 核心） |
| **主存带宽** | 数百 GB/s（Xeon 6） | ~2 TB/s（HBM2e 显存堆栈） |
| **缓存控制** | 缓存完全由硬件自动管理 | L1/L2 自动，共享内存（Shared Memory）手动控制 |
| **线程寄存器** | 通用寄存器 16 个/线程（x86-64） | 最多 255 个/线程 |
| **延迟处理** | 降低延迟至上 | 通过 Warp 轻量级切换隐藏访存延迟 |
| **内存模型** | 缓存一致性协议 | 共享内存显式同步 |

### A100 硬件封装与层级拓扑

GPU 裸片与 HBM2e 显存堆栈（多层 DRAM 堆叠）通过**硅中介层**互连，共同封装在 PCB 上。内部按计算集群逐级展开：

![A100 80GB PCB 封装](assets/a100-pcb.svg)

```mermaid
flowchart LR
    A["A100 80GB 封装<br/>GPU 裸片 + 5×HBM2e"] --> B["7 × GPC<br/>图形处理簇"]
    B --> C["7~8 × TPC / GPC<br/>纹理处理簇"]
    C --> D["108 × SM<br/>流式多处理器"]
    D --> E["每 SM：64 FP32 + 64 INT32 CUDA Core<br/>4 × 第3代 Tensor Core"]
```

---

## 2. 计算核心：SM、Tensor Core 与 2:4 稀疏

**SM（流式多处理器）**是将线程块（Thread Block）映射到物理硬件并完成实际计算的根本单元：Kernel 启动后，线程块分配至空闲 SM，SM 将其内部的线程束（Warp，32 线程）解码并派发到 **CUDA Core**（通用运算）或 **Tensor Core**（专用矩阵乘加 MMA）。

![A100 SM 内部结构](assets/sm-architecture.png)

### A100 Tensor Core 算力总览（稠密 vs 2:4 结构化稀疏）

Tensor Core 采用 **Warp-Level** 编程模型（32 线程协同加载数据至寄存器再执行矩阵运算），支持创新的 **TF32**（8 位指数 + 10 位尾数，具备 FP32 数值范围与 FP16 尾数精度，乘法用 TF32、累加用 FP32）以及 **2:4 结构化稀疏**。

| 精度 | 稠密性能 | 2:4 稀疏性能 | 定位与说明 |
| :--- | :---: | :---: | :--- |
| **INT8** | 624 TOPS | 1248 TOPS | 8 位整数，AI 推理极快 |
| **FP16 / BF16** | **312 TFLOPS** | **624 TFLOPS** | 半精度，深度学习主力精度 |
| **TF32** | 156 TFLOPS | 312 TFLOPS | FP32 范围 + FP16 尾数，FP32 累加 |
| **FP64** | 19.5 TFLOPS | 19.5 TFLOPS（不支持稀疏） | 双精度，科学计算等高精度场景 |

### 2:4 结构化稀疏 vs FP8/INT4 量化

- **为什么规定每连续 4 个权重至少 2 个为 0？** GPU 并行度极高但逻辑死板，若零值随机分布，判断跳过反而拖慢速度；强制 2:4 规则后，硬件只需读取非零值与位置索引即可跳过一半计算（需剪枝抹零并微调恢复精度）。
- **为什么推理更常用量化？** Decode 是典型的访存密集型（Memory-bound），2:4 稀疏虽让算力翻倍，但因额外存储位置索引，显存体积仅减少约 **43.75%**；而 FP8 / INT4 直接将显存和搬运量压到 **1/2 ~ 1/4**，精准击中显存墙并腾出更多显存给 KV Cache。

| 对比维度 | 2:4 结构化稀疏 | FP8 / INT4 量化 |
| :--- | :--- | :--- |
| **核心收益** | 算力翻倍（偏利好 Prefill） | 显存与带宽压至 1/2 ~ 1/4（直击 Decode） |
| **精度恢复** | 易掉点，常需重新微调 | 几乎无损，免训练或仅需少量校准 |
| **工程现状** | 缺乏现成权重，极少使用 | 工业界标配，SGLang 原生支持 |

> 补充：低比特量化容易掉点的主因是**离群值（Outliers）**——99% 的数值很小（如 `-0.5 ~ 0.5`），但 1% 特别大（如 `20.0`），AWQ（INT4）与 FP8 等方案正是围绕化解离群值设计的。

---

## 3. 执行模型：SIMT 与 Block / Warp / Thread

SM 是控制粒度的基本单元，内部包含大量流处理器（SP）、**4 条独立指令流水线**（每周期可向不同 Warp 发射 4 条指令）以及 **192 KB L1 缓存/共享内存**，且 Warp 间属于几乎无开销的轻量级切换。

![SM 执行流水线](assets/sm-execution-pipeline.png)

![Block、Warp 与 Thread 层级](assets/block-warp-thread.png)

### 三级并行调度粒度

| 层级 | 硬件映射与规模 | 核心特点与约束 |
| :--- | :--- | :--- |
| **Block（线程块）** | 完整映射到 **1 个 SM**（不可跨 SM 拆分） | 程序员指定的线程组；独占本 SM 分配的共享内存与寄存器资源 |
| **Warp（线程束）** | **32 个连续线程**组成，SM 调度的**最小单元** | A100 每 SM 可驻留 **64 个 Warp**（4 调度器各管 16 个）；同 Warp 内步调一致 |
| **Thread（线程）** | 最细粒度执行单元，由 `threadIdx.x` 定位数据 | 执行相同 Kernel 代码、操作不同数据；每线程最多 **255 个私有寄存器** |

### SIMT（单指令多线程）vs SIMD 与线程束发散

SIMT 是 SM 执行指令的根本方式：Warp 调度器取一条指令广播给 Warp 内 32 个线程，各线程在独立寄存器上处理不同数据——把硬件上的 SIMD 密集计算封装成灵活的多线程编程模型。

| 特性 | SIMT（GPU） | SIMD（如 CPU AVX） |
| :--- | :--- | :--- |
| **执行粒度** | 多线程（每线程有独立指令地址计数器与寄存器状态） | 向量通道（整个向量共享单一指令地址） |
| **分支处理** | 支持线程级分支（`if/else`、循环），可走不同路径 | 所有通道必须统一执行，分支困难 |
| **硬件实现** | 硬件调度器动态管理线程掩码（Mask） | 编译器将数据打包为向量 |

**线程束发散（Warp Divergence）**：Warp 像“公交车”，32 个线程必须同站上下。如果同一 Warp 内出现 `if-else` 分支分化，SM 无法让两边同时执行，只能用**掩码（Mask）**先跑一条路径、屏蔽另一批线程，再切换跑另一条路径。因此优化 SIMT 程序的关键是**尽量避免同一 Warp 内的分支分化**。

---

## 4. 内存层级：速度、容量与局部性

**核心规律**：物理距离 SM 越近，速度越快、延迟越低，但受芯片面积限制容量越小、成本越高。数据流向自外向内逐级提速：

`全局内存（Global Memory / HBM） <-> L2 缓存 <-> L1 缓存 / 共享内存（Shared Memory） <-> 寄存器文件（Register File）`

| 层级 | 物理位置 | 容量（A100） | 带宽 / 延迟 | 控制方式 | 可见性 | 核心作用 |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **全局内存（HBM2e）** | GPU 芯片外封装堆栈 | 80 GB | ~2 TB/s · 290 周期（[CS336](https://cs336.stanford.edu/)） | 手动（`cudaMalloc`） | 全部线程 | 存权重/激活/梯度/KV Cache；PCIe 主机传输通道 |
| **L2 缓存** | GPU 片内，全 SM 共享 | 40 MB | ~5 TB/s（[较 V100 2.3x](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)）· 200 周期 | 硬件自动 | 全卡所有 SM | 全卡数据总枢纽，缓存热点权重缓解内存墙，保一致性 |
| **L1 / 共享内存** | 每个 SM 内部 | 192 KB/SM（[共享内存最高 164 KB](https://docs.nvidia.com/cuda/ampere-tuning-guide/)） | L1 33 周期；共享内存读/写 23 / 19 周期 | L1 自动；共享内存显式（`__shared__`） | L1 本 SM；共享内存同 Block | 共享内存供同 Block 线程复用分块（Tiling）数据 |
| **寄存器文件** | SM 内，CUDA 核心旁 | 256 KB/SM | 零延迟 | 编译器自动 | 线程私有（[≤255/线程](https://forums.developer.nvidia.com/t/whats-the-max-register-number-that-causes-slowdown/234969#main-container)） | 存局部变量与中间结果；用量越少，SM 可驻留 Warp 越多 |

**局部性原理与分层思路**：

- **时间局部性**：刚访问的数据很可能再次被用（如循环中的权重）-> 靠 **L2 缓存**拦截对慢速 HBM 的重复访问。
- **空间局部性**：相邻数据常一起被访问（如矩阵同行元素）-> 靠 **共享内存**手动加载分块（Tiling）数据，让同 Block 内线程高速复用，避免频繁访问全局内存。
- **广播特性**：Warp 利用常量内存广播，1 次读取可同时服务 32 个线程。

---

## 5. LLM 推理在 GPU 上的完整映射

### 为什么 LLM 推理离不开 GPU？

1. **海量矩阵运算**：Transformer 每层的 $QK^T$、加权求和、QKV 投影与 FFN 本质都是大规模 GEMM/GEMV，契合数千 CUDA Core 与专用 Tensor Core。
2. **极高显存带宽**：如 70B FP16 模型权重约 140 GB，每生成 1 个 Token 都要搬运权重，HBM ~2 TB/s 带宽远超 CPU 主存。
3. **吞吐量掩盖延迟**：推理时多 Token / 多请求并行，GPU 在等待访存时立即切换其他就绪 Warp，把内存延迟消弭在调度中。
4. **软件生态成熟**：CUDA、cuDNN、PyTorch 及针对 GPU 内存层级深度优化的算子（如 FlashAttention、PagedAttention）构成事实标准。

### 一次推理的硬件执行流程（以 A100 为例）

```mermaid
flowchart TD
    A["1. CPU 预处理<br/>加载权重至显存；请求分词得 Token IDs；下发 Kernel 启动指令"] --> B["2. 数据传输<br/>经 PCIe 4.0 x16 将 Token IDs 传入 GPU"]
    B --> C["3. 矩阵分块调度（Tiling）<br/>输出矩阵分 Tile → 分配至 Block → 拆分为 Warp 与 Thread"]
    C --> D["4. SM 内精细数据流<br/>HBM → Shared Memory → Register → CUDA/Tensor Core 计算 → 写回 HBM"]
```

### Prefill 与 Decode 在 GPU 上的瓶颈映射

| 阶段 | 核心任务 | 计算类型 | GPU 瓶颈 | 关键优化方向 |
| :--- | :--- | :--- | :--- | :--- |
| **Prefill** | 一次性并行处理完整输入 Prompt | 批量矩阵乘法（GEMM，计算密集型） | Tensor Core 算力 | 最大化并行度，充分利用矩阵乘法 |
| **Decode** | 自回归逐 Token 生成输出 | 矩阵-向量乘法（GEMV，访存密集型） | HBM 显存带宽（读权重 + KV Cache） | KV Cache、量化、Continuous Batching |

---

## 6. 课后练习与复盘

### Q1：LLM 推理的几个阶段分别是什么，各自有什么特点，为什么 GPU 成为 LLM 推理的主要工具？

- **我的初版回答**：prefill（预填充）批量处理，计算密集型；Decode（解码）逐 token 生成，内存密集型。内存多，批量计算能力强。
- **问题与不足**：
  1. 漏掉了**预处理阶段**（CPU 分词、准备 Token IDs 并经 PCIe 传至 GPU）；
  2. 「内存多」表述不准确——单卡 GPU 显存（如 80 GB）通常比服务器 CPU 主存更小，GPU 真正碾压 CPU 的是 **HBM 显存带宽极高（~2 TB/s）**而非容量大；
  3. 漏掉了 GPU 用**吞吐量（Warp 切换）掩盖延迟**以及**成熟的软件/算子生态**。
- **修正与补充**：
  - **三个阶段**：**预处理**（CPU 分词并传至 GPU）、**Prefill（预填充）**（并行批量处理整段 Prompt，GEMM 主导，计算密集型）、**Decode（解码）**（自回归逐 Token 生成，GEMV 主导，访存密集型）。
  - **为什么离不开 GPU**：① 海量 CUDA Core 与专用 Tensor Core 契合 Transformer 大规模矩阵乘；② HBM 显存**带宽极高**（~2 TB/s），满足每步搬运权重与 KV Cache 的需求；③ 通过 Warp 轻量级切换以吞吐量掩盖访存延迟；④ CUDA/cuDNN 及 FlashAttention、PagedAttention 等算子生态成熟。

### Q2：请简述 CPU 与 GPU 在架构设计上的本质区别，并说明为何 GPU 适合深度学习中的矩阵运算。

- **我的初版回答**：内存和计算能力，并行计算能力强。
- **问题与不足**：过于简略，没有答出二者最核心的设计分歧（**延迟优化 vs 吞吐量优化**）、芯片面积分配差异，以及 GPU 如何通过 SIMT、Tensor Core 与共享内存加速矩阵运算。
- **修正与补充**：
  - **架构本质区别**：CPU 为**低延迟**优化，将大量芯片面积用于复杂控制逻辑（乱序执行、分支预测、推测执行）与自动大缓存，核心少而强；GPU 为**高吞吐量**优化，仅保留极少控制逻辑，将绝大多数晶体管投入海量简单 ALU（如 A100 的 108 个 SM、6912 个 FP32 核心）与高带宽 HBM，靠 Warp 切换隐藏延迟，并提供可手动控制的共享内存。
  - **为何适合矩阵运算**：矩阵乘法可自然分块（Tiling）为海量互不依赖的乘加子任务；GPU 借 **SIMT 执行模型**（Block -> Warp -> Thread）并行处理大量相同乘加指令，配合 **Tensor Core** 硬件矩阵乘加（MMA）及 **Shared Memory** 分块复用数据，极大提升矩阵计算吞吐。

### Q3：描述 LLM 推理的 Prefill 和 Decode 两个阶段在计算类型、瓶颈资源以及典型优化手段上的不同。

- **我的初版回答**：prefill 和 Decode 消耗的分别是内存和计算能力。
- **错误与不足**：**正好说反了**——记住 **Prefill 吃算力，Decode 吃显存带宽**；此外漏掉了**计算类型（GEMM vs GEMV）**和**典型优化手段**。
- **修正与补充**：
  - **Prefill（预填充）**：计算类型为批量矩阵乘法（**GEMM**，计算密集型）；瓶颈资源为 **Tensor Core 算力**；典型优化手段为最大化并行度、充分利用矩阵乘法。
  - **Decode（解码）**：计算类型为矩阵-向量乘法（**GEMV**，访存密集型）；瓶颈资源为 **HBM 显存带宽**（反复搬运权重与 KV Cache）；典型优化手段为 **KV Cache**、**量化**、**Continuous Batching**。

---

## 7. 本机实测验证（RTX 5070 Ti Laptop GPU）

在 WSL2（PyTorch + CUDA 13.0）环境下，对本机 **NVIDIA GeForce RTX 5070 Ti Laptop GPU** 做了三组实测，直接印证本章核心概念：

### 实测 1：本机硬件拓扑 vs 教程 A100 对比

| 硬件参数 | 本机 RTX 5070 Ti Laptop（`sm_120`） | 教程参考 A100 PCIe 80GB |
| :--- | :---: | :---: |
| **SM 数量** | 46 | 108 |
| **Warp 大小** | 32 线程 | 32 线程 |
| **总显存** | 11.91 GiB（GDDR7） | 80 GB（HBM2e） |
| **每 SM 最大线程 / Block 最大线程** | 1536（48 Warp）/ 1024 | 2048（64 Warp）/ 1024 |
| **Shared Memory** | 48 KB/Block · 100 KB/SM | 最高 164 KB/SM |
| **Register File / SM** | 65,536（256 KB/SM） | 256 KB/SM |

### 实测 2：CPU vs GPU 矩阵乘法（`4096 × 4096`）

| 计算配置 | 单次耗时 | 实测算力 | 相对 CPU 加速比 |
| :--- | :---: | :---: | :---: |
| CPU FP32（Core Ultra 9 275HX） | 136.03 ms | 1.01 TFLOP/s | 1.0x |
| GPU FP32（关闭 TF32，纯 CUDA Core） | 13.20 ms | 10.41 TFLOP/s | **10.3x** |
| GPU TF32（开启 Tensor Core） | 7.37 ms | 18.65 TFLOP/s | **18.5x** |
| GPU FP16（开启 Tensor Core） | **4.01 ms** | **34.28 TFLOP/s** | **33.9x** |

### 实测 3：同一 FP16 权重矩阵 $W$（`4096 × 4096`）下 GEMV（Decode）vs GEMM（Prefill）

| 模拟阶段（输入行数 $M$） | 耗时 | 算术强度 $AI$ | 实测算力 | 有效带宽 | 硬件表现解读 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Decode（$M=1$，GEMV） | 0.092 ms | 1.0 | **0.36 TFLOP/s** | 363.9 GB/s | **Memory-bound**：算力几乎空转，时间主要花在搬运权重 |
| Small Batch（$M=32$） | 0.049 ms | 31.5 | 21.93 TFLOP/s | 695.9 GB/s | 触发 GEMM + 32 MB 权重命中 L2 缓存，有效带宽大幅提升 |
| Medium Batch（$M=256$） | 0.165 ms | 227.6 | **52.08 TFLOP/s** | 228.9 GB/s | 算力完全打满 Tensor Core |
| Prefill（$M=2048$，GEMM） | 1.633 ms | 1024.0 | **42.08 TFLOP/s** | 41.1 GB/s | **Compute-bound**：极低带宽需求即可维持高算力输出 |

**实测结论**：
1. **Tensor Core 加速效果显著**：同为 FP32 输入，仅开启 TF32 Tensor Core 就比纯 CUDA Core 快了 **1.8 倍**，切到 FP16 Tensor Core 达到 CPU 的 **33.9 倍**。
2. **GEMV vs GEMM 瓶颈分化**：同一个 `4096 × 4096` 权重矩阵，单 Token Decode（GEMV）算力仅 **0.36 TFLOP/s**，而 Prefill（GEMM）高达 **42~52 TFLOP/s**，直观印证了 Decode 受限于访存、Prefill 受限于算力。

---

> 说明：文中部分原理配图引自 [Datawhale zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang)，遵循 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 协议，仅作个人学习记录。
