# Task 2｜Introduction to inference

> 2026-12-17 · [Zero to SGLang 第 2 章：推理入门](https://datawhalechina.github.io/zero-to-sglang/ch/part1/%E7%AC%AC2%E7%AB%A0_%E6%8E%A8%E7%90%86%E5%85%A5%E9%97%A8.html)

**核心**：LLM 推理是「步间串行、步内并行」的自回归过程，分为 **Prefill（算力受限，影响 TTFT）** 与 **Decode（显存带宽受限，影响 TPOT）** 两个阶段；通过 **Roofline 模型**对比算术强度与硬件拐点，可以定量判断推理的性能瓶颈。

---

## 1. 训练与推理的差异与协作

大模型输入到输出的基本链路：`用户输入 -> Tokenizer -> Token IDs -> Embedding -> Transformer`。训练与推理阶段分离，计算方式与资源特征不同：

![训练与推理对比](assets/train-vs-inference.png)

| 维度 | 训练（Training） | 推理（Inference） |
| :--- | :--- | :--- |
| **目标** | 学习数据分布，优化模型参数 | 使用固定参数生成预测序列 |
| **参数更新** | 需要（前向 + 反向传播 + 优化器） | 不需要（仅前向传播） |
| **输入来源与并行性** | 完整标注序列，借 Causal Mask 全位置并行 | Prompt + 已生成 Token，**步间串行、步内并行** |
| **计算量估算** | 约 $6N$ / token（前向 $2N$ + 反向 $4N$） | 约 $2N \times (L_{in} + L_{out})$ |
| **核心显存占用** | 权重、梯度、优化器状态、激活值 | 权重、KV Cache、临时激活值 |
| **优化目标** | 训练吞吐量、收敛效率 | 延迟、吞吐量、服务成本 |

### 训练与推理的协作关系

形成「训练 -> 推理 -> 评估 -> 优化」的持续闭环（如验证集评估、后训练 RL 阶段先推理再由奖励模型打分更新参数）。部分推理优化空间也在训练期埋下：

- **量化与 QAT**：量化是用更低精度（如 FP16/BF16 的 2 字节压缩到 INT8 的 1 字节或 INT4/FP4 的 0.5 字节）换取显存与速度；推理若要使用低精度量化，训练期通过量化感知训练（QAT）模拟量化噪声，可减少直接量化带来的精度损失。
- **GQA（分组查询注意力）**：相比标准多头注意力（MHA，每个 Q 头对应独立 KV 头），GQA 让多个 Q 头共享 1 组 KV 头，直接降低 KV Cache 显存与带宽开销。

| 架构            | Q 头数 |       KV 头数        | KV Cache 显存与带宽 |
| :------------ | :--: | :----------------: | :------------- |
| **MHA**（标准多头） |  32  |     32（1 对 1）      | 100%（最大）       |
| **GQA**（分组共享） |  32  | 8（4 个 Q 共享 1 组 KV） | 25%（省 4 倍）     |
| **MQA**（全部共享） |  32  | 1（全部 Q 共享 1 组 KV）  | 3.1%（最省，但掉点明显） |

---

## 2. 推理生命周期：Prefill 与 Decode

从接收用户请求到返回完整文本，推理引擎（如 SGLang）依次经历：**请求调度 -> Prefill 阶段 -> Decode 阶段 -> 输出返回**。

![推理生命周期](assets/inference-lifecycle.png)

![Prefill 与 Decode 对比](assets/prefill-vs-decode.png)

| 对比维度 | Prefill（预填充） | Decode（解码生成） |
| :--- | :--- | :--- |
| **处理对象** | 整段输入 Prompt（单条或打包 Batch） | 上一步新生成的 1 个 Token |
| **Token 并行性** | 高（并行处理全部输入 Token） | 跨生成步低（自回归逐个生成） |
| **典型线性层运算** | 大规模 GEMM | 小批量时接近 GEMV |
| **权重复用率** | 较高 | 小批量时较低 |
| **KV Cache 操作** | 构建并写入初始 KV Cache | 读取历史 KV Cache 并追加新 KV |
| **算术强度 AI** | 较高（随输入长度增长） | 单请求/小批量时较低 |
| **主要瓶颈** | 算力受限（Compute-bound） | 显存带宽受限（Memory-bound）与 KV Cache 容量 |
| **影响指标** | TTFT（首 Token 延迟） | TPOT（单 Token 生成延迟） |

### 单层 Decode 计算量拆解（以 LLaMA 为例）

1 次乘法 = 1 FLOP，1 次加法 = 1 FLOP，因此 1 次乘加 = 2 FLOPs，线性层计算量约为「参数量 × 2」。设层数为 $L$、隐藏层维度为 $d$、历史 KV Cache 长度为 $S$：

1. **QKV 与输出投影**：4 个 $d \times d$ 矩阵，共 $4d^2$ 参数，计算量为 $8d^2$。
2. **FFN 层**：3 个 $d \times \frac{8}{3}d$ 矩阵，共 $8d^2$ 参数，计算量为 $16d^2$。
3. **Attention**：与历史 $S$ 个 Token 的 $K$、$V$ 分别做乘加，各占 $2Sd$，合计 $4Sd$。

汇总 $L$ 层，Decode 每生成一个 Token 的总计算量约为：

$$
\text{FLOPs}_{\text{decode}} \approx L \times (24d^2 + 4Sd)
$$

![Prefill 计算量随序列长度变化](assets/prefill-compute.png)

> Prefill 整体计算量近似线性增长，但 Attention 部分随输入长度呈二次方增长。缓解长 Prompt 二次方开销的三条思路：稀疏注意力（改算法）、Mamba/混合架构（换架构）、Prefix Cache + FlashAttention + 多卡并行（靠引擎）。

---

## 3. Roofline Model 与性能瓶颈分析

模型计算核心（Kernel）性能主要受**计算吞吐能力（峰值算力）**与**数据搬运效率（内存带宽）**限制。Roofline 模型用于定量判断任务属于算力受限还是内存受限。

![Roofline 模型](assets/roofline-model.png)

- **算术强度（AI）**：每从 DRAM/HBM 搬运 1 字节数据所执行的浮点运算次数（单位：FLOP/Byte，不含 Cache 命中）：

$$
AI = \frac{\text{FLOPs}}{\text{Bytes}}
$$

- **拐点（Ridge Point）**：算力受限与内存受限的分界线：

$$
AI_{\text{ridge}} = \frac{P_{\text{peak}}}{BW}
$$

- **理论性能上限**：
  - 当 $AI < AI_{\text{ridge}}$（左侧 **Memory-bound**）：实际性能 $\approx AI \times BW$，计算单元在等待数据。
  - 当 $AI \ge AI_{\text{ridge}}$（右侧 **Compute-bound**）：实际性能 $\approx P_{\text{peak}}$，计算单元满负荷运转。

![Roofline 分析步骤](assets/roofline-steps.png)

分析流程：**获取硬件参数算拐点 -> 计算任务 AI 值 -> 对比拐点定位瓶颈并选择优化方式**。

### GEMM 与整网算术强度推导（BF16，单元素 2 Bytes）

对矩阵乘法 $C_{M \times N} = A_{M \times K} \times B_{K \times N}$：计算量 $\text{FLOPs} = 2MKN$，搬运量 $\text{Bytes} = 2(MK + KN + MN)$，因此：

$$
AI_{\text{GEMM}} = \frac{MKN}{MK + KN + MN}
$$

矩阵规模越大，数据复用率越高，$AI$ 越大，越容易达到或超过拐点成为 Compute-bound。

整网数据搬运包含三部分：**模型权重（单层 $12d^2$）**、**输入输出激活**、**KV Cache（仅 Decode 需读取历史 $2Sd$）**。在单批次（Batch = 1）下：

| 指标 | Prefill（输入长度 $N$） | Decode（历史长度 $S$，生成 1 Token） |
| :--- | :--- | :--- |
| **总计算量（FLOPs）** | $L(24Nd^2 + 4N^2d)$ | $L(24d^2 + 4Sd)$ |
| **总搬运量（Bytes）** | $2L(12d^2 + 2Nd)$ | $2L(12d^2 + 2d + 2Sd)$ |
| **算术强度（AI）** | $(24Nd^2 + 4N^2d) / (24d^2 + 4Nd)$ | $(24d^2 + 4Sd) / (24d^2 + 4d + 4Sd)$ |
| **变化趋势与瓶颈** | 随 $N$ 线性增长（Compute-bound） | 趋近常数 $1$，几乎与 $S$ 无关（Memory-bound） |

---

## 4. 课后练习与复盘

### Q1：训练和推理的区别与联系是什么？

- **我的初版回答**：训练可并行，推理串行（局部可并行），训练参数更新，推理否。计算与存储成本训练几乎不变很高，推理随之变。二者无法离开。
- **问题与不足**：抓住了并行/串行、参数是否更新、资源变化的大方向，但缺少前反向传播与优化器差异、显存具体构成（梯度/优化器 vs KV Cache），以及「二者无法离开」背后的具体协作机制。
- **修正与补充**：
  - **区别**：训练基于完整标注序列做前向 + 反向传播并更新参数，显存主要用于权重、梯度、优化器状态和激活值，追求训练吞吐与收敛；推理固定参数仅做前向传播，Prefill 可并行而 Decode 自回归串行，显存主要用于权重、KV Cache 和临时激活值，追求低延迟、高吞吐与低服务成本。
  - **联系**：训练通过最小化 Loss 得到模型参数，推理利用参数完成预测；同时推理的性能瓶颈与线上反馈又会反过来指导训练和架构设计（如 Eval、RLHF、QAT、GQA）。

### Q2：对比 Prefill 与 Decode 的区别与联系，并分析各自的性能瓶颈？

- **我的初版回答**：Prefill 偏向于解码，Decode 更偏向编码。Prefill 受限于算力。Decode 受限于 token（存储）。
- **错误与不足**：**把 Prefill 和 Decode 的角色记反了**——Prefill 负责并行处理输入 Prompt，Decode 才是逐词自回归解码生成；另外 Decode 不只是受限于显存容量（存储），生成速度上主要受限于**显存带宽**。
- **修正与补充**：
  - **联系**：Prefill 并行处理输入序列、建立初始 KV Cache 并输出第一个 Token 的概率分布；Decode 基于已有 KV Cache，每次处理一个新 Token 并追加到 Cache 中，自回归生成后续内容。
  - **区别与瓶颈**：Prefill 并行度高，线性层为大规模 GEMM，权重复用率和 $AI$ 较高，通常受限于**算力**，决定 **TTFT**；Decode 步间串行，小批量下接近 GEMV，权重复用率和 $AI$ 较低，通常受限于**显存带宽**（同时受 KV Cache 显存容量制约），决定 **TPOT**。

### Q3：Roofline Model 的意义是什么？

- **我的初版回答**：反映内存带宽和算力需要之间的关系，拐点代表着需要内存带宽和需要算力之间的关系。
- **问题与不足**：方向对但表述笼统，没有说清楚横纵坐标定义、性能上限公式，以及拐点如何用来区分瓶颈并指导优化。
- **修正与补充**：Roofline 模型用算术强度（横轴，FLOP/Byte）和实际可达性能（纵轴，FLOP/s）刻画程序性能上限，通过拐点 $AI_{\text{ridge}} = P_{\text{peak}} / BW$ 划分 Memory-bound 与 Compute-bound，为判断任务瓶颈和选择针对性优化方向提供理论依据。

### Q4：如何用 Roofline Model 判断推理过程的性能瓶颈？（本机实测场景分析）

- **我的初版回答**：看斜率以及拐点，AI 值 =（未写出具体计算），拐点对比。
- **问题与不足**：只记住了零散关键词，没有写出「查硬件参数算拐点 -> 算算子 AI -> 对比判断」的完整流程和具体场景分析。
- **修正与本机实测场景（RTX 5070 Ti Laptop GPU + SGLang 1.0 + `Qwen/Qwen3-0.6B`）**：

**Step 1：测本机硬件参数与拐点**（PyTorch FP16 `8192×8192` GEMM 与 512 MB 显存拷贝实测）：

- 实测 FP16 算力：$P_{\text{peak}} \approx 42.48$ TFLOP/s
- 实测显存带宽：$BW \approx 510.9$ GB/s（GDDR7 理论 672 GB/s）
- 实测硬件拐点：$AI_{\text{ridge}} = 42.48 \times 1000 / 510.9 \approx 83.1$ FLOP/Byte

**Step 2：SGLang 1.0 部署 `Qwen/Qwen3-0.6B`（BF16）实测数据**（权重显存占用 `1.18 GB`，KV Cache 预分配 `5.96 GB`，均生成 `128 tokens`）：

| 实测场景 | Prompt Tokens | TTFT（ms） | TPOT（ms/tok） | 吞吐（tok/s） | Roofline 瓶颈分析 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 长 Prompt 首次（冷启） | 2646 | 179.2 | 3.71 | 269.8 | Prefill 一次处理 2646 tokens，$AI \gg 83.1$，**Compute-bound** |
| 长 Prompt 复测（Prefix Cache） | 2646 | 23.5 | 3.72 | 268.7 | 命中 Prefix Cache 跳过重复 Prefill，TTFT 降低 **7.6 倍** |
| 8 并发请求（Batch = 8） | 约 25/条 | 86.5（均值） | 3.54（均值） | **1902.0**（聚合） | 权重复用率提升 8 倍，单条 TPOT 几乎不变，总吞吐提升 **7.0 倍** |

**Step 3：对比判断与验证**：

- **Decode 为典型的 Memory-bound**：单请求 Decode 时 $AI \approx 1 \ll 83.1$（远在拐点左侧）。按实测带宽 `510.9 GB/s` 搬运 `1.18 GB` 权重估算，单请求理论上限约 `433 tok/s`，实测 `269.8 tok/s`（受限于显存带宽与 KV Cache/框架开销）。当并发提至 `Batch = 8` 时，由于算力原本大量闲置，单条 TPOT 几乎没有变慢（`3.71 ms -> 3.54 ms`），聚合吞吐却直接从 `269.8` 飙升至 `1902.0 tok/s`，直观验证了单请求 Decode 卡在显存带宽而非算力。
- **Prefill 为典型的 Compute-bound**：2646 tokens 一次性并行计算，$AI$ 远超拐点 `83.1`，首次 TTFT 为 `179.2 ms`；复用 Prefix Cache 省去重复计算后，TTFT 降至 `23.5 ms`。

### Q5：RAG + 多轮长对话金融分析场景的主要性能瓶颈是什么？

- **我的初版回答**：主要性能瓶颈在于计算能力和内存数量。
- **问题与不足**：过于笼统，没有把「RAG 拼接长文档 + 多轮累积上下文」拆解到 Prefill 计算复杂度、KV Cache 显存容量和 Decode 显存带宽三个层面，也缺少缓解手段。
- **修正与补充**：核心瓶颈来自**上下文持续增长**带来的三重压力：
  1. **Prefill 计算开销增加**：RAG 检索文档与多轮历史叠加导致输入变长，全注意力复杂度随长度呈二次增长，推高首 Token 延迟（TTFT）。
  2. **显存容量压力**：KV Cache 显存占用随上下文长度和并发数近似线性增长，限制并发能力甚至导致 OOM。
  3. **Decode 显存带宽压力**：每生成新 Token 都需读取不断变长的历史 KV Cache，带宽压力增大，拖慢生成速度。
  - **常见缓解手段**：检索结果重排序、上下文压缩、前缀缓存（Prefix Cache）、KV Cache 量化以及高效显存管理。

---

> 说明：文中部分原理配图引自 [Datawhale zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang)，遵循 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 协议，仅作个人学习记录。
