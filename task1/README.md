# Task 1｜Deploy Your First SGLang Server

> 2026-12-14 · [Zero to SGLang Part 0](https://github.com/datawhalechina/zero-to-sglang)

## 1. 实验环境

- **操作系统**：Windows + WSL2（Ubuntu 26.04.1 LTS，Kernel `6.6.87.2-microsoft-standard-WSL2`）
- **CPU / 内存**：Intel Core Ultra 9 275HX / WSL2 可用内存 15.34 GiB
- **GPU**：NVIDIA GeForce RTX 5070 Ti Laptop GPU（12 GB 显存 / `12227 MiB`）
- **驱动与 CUDA**：NVIDIA Driver `617.14`，PyTorch `2.14.1+cu130`（CUDA `13.0` 构建）
- **Python 与框架**：Python `3.12.16`（`.venv` 独立虚拟环境），SGLang `1.0.0`
- **部署模型**：`Qwen/Qwen3-0.6B`

## 2. 启动 SGLang 服务

进入项目目录并激活 `.venv` 后，使用 SGLang 1.0 新版 CLI `sglang serve` 启动服务（等价于旧版 `python -m sglang.launch_server`）：

```bash
source .venv/bin/activate
sglang serve \
  --model-path Qwen/Qwen3-0.6B \
  --host 0.0.0.0 \
  --port 30000
```

## 3. 接口验证

在新开终端检查 `/health`，再调用 OpenAI 兼容的 `/v1/chat/completions` 接口运行查看结果：

```bash
curl http://localhost:30000/health

curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "用一句话介绍一下你自己。"}],
    "max_tokens": 512
  }'
```

模型正常返回回复（含 `<think>` 思考过程，最终回答：「我是AI助手，专注于帮助用户解决问题和获取信息。」；`prompt_tokens: 13`，`completion_tokens: 183`，`total_tokens: 196`）：

![Task 1 服务验证结果](assets/task1-chat-test.jpg)

## 4. 感受

一开始装的时候出现了兼容等问题，输入教程里的指令有些问题，包括 SGLang 也有新版本了，问 AI 和自己查了查，最终成功运行，下载这步还是挺简单的。

