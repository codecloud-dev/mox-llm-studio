# 推理引擎实测笔记

> 本文基于联网调研 + llama.cpp 源码（master）研究，记录各引擎的真实能力边界，
> 作为 mox-llm-studio 引擎适配的实现依据。数据会随上游版本变化，标注日期 2026-12。

## llama.cpp（首选底座）

- 纯 C/C++，MIT，10 万+ star；CPU + CUDA / ROCm / Metal / Vulkan / SYCL / NPU 全后端；
- GGUF 量化格式（Q4_K_M 等），低内存占用是核心优势；
- 2026 年统一为 `llama`（子命令 `cli` / `server`）结构；`llama-server` 自带 OpenAI 兼容端点与 Web UI。

### 实测支持的 OpenAI 兼容路由（源码 `tools/server`）

```
/v1/chat/completions  /v1/completions  /v1/embeddings  /v1/models
/v1/health  /v1/tokenize  /v1/rerank  /v1/responses  /v1/messages
```

### 推理时特调参数（源码 + docs/speculative.md 确认）

| 能力 | 参数 | 说明 |
| --- | --- | --- |
| 上下文 | `-c / --ctx-size` | 越大占 KV Cache 越多 |
| CPU 线程 | `-t / --threads` | 纯 CPU 推理设核数或略低 |
| 采样 | `--temp --top-k --top-p --min-p --repeat-penalty` | 全部推理时可调 |
| prompt 缓存 | `--cache-prompt` | 复用 system/技能提示词 KV |
| Flash Attention | `--flash-attn / -fa` | 降 KV Cache 30–50% |
| 推测解码 | `-md <draft.gguf> --spec-type draft` | 独立草稿模型 |
| EAGLE-3 | `--spec-type draft-eagle3` | 特征级草稿，接受率更高 |
| DFlash/DSpark/MTP | `--spec-type draft-dflash / draft-dspark / mtp` | 块扩散草稿 |
| n-gram | `--spec-type ngram --draft-n N` | 免草稿，从 prompt 找 n-gram |
| 并发 | `--parallel N` | 多路并行，每路独立上下文 |

推测解码"无损"指输出仍服从目标模型分布（modified rejection sampling），
但非逐字节一致：长序列下不同 CUDA kernel / 浮点误差会略有差异。

## MLC LLM（WebGPU / 移动端）

- TVM 编译路线，把模型预编译成各 GPU 后端产物（Vulkan / Metal / WebGPU）；
- 跨平台移动参考实现，与 moxwebgpu 的 WebGPU 路线天然契合；
- 自带 OpenAI 兼容 REST 端点；编译期开销是代价。

## ONNX Runtime GenAI（Windows NPU）

- 微软跨平台推理运行时，驱动 Foundry Local / Windows ML / VS Code AI Toolkit；
- 后端覆盖 CPU / CUDA / DirectML / TensorRT-RTX / OpenVINO / QNN / WebGPU；
- 适合 Windows NPU 与 ONNX 工作流；OpenAI 兼容需适配层。

## 选型决策（GUI 引擎页的默认建议）

- 桌面 CPU / 无独显 → llama.cpp（GGUF，Q4_K_M，开 `--cache-prompt`）
- NVIDIA 独显 → llama.cpp（`-ngl` 全部卸载）或 vLLM 系（多并发服务）
- Apple Silicon → llama.cpp（Metal）或 MLC LLM（Metal 编译产物）
- Windows NPU 笔记本 → ONNX Runtime GenAI（DirectML/QNN）
- 浏览器内 / 移动 Web → MLC LLM（WebGPU）

## 速度量级参考（64GB DDR5 + Qwen2.5-7B Q4_K_M，纯 CPU）

| 引擎 | 单请求 | 8 并发 | 峰值内存 |
| --- | --- | --- | --- |
| Ollama | 12–15 tok/s | 稳定 | 5.8GB |
| llama.cpp | 15–18 tok/s | 较高 | 5.2GB |
| vLLM | 18–20 tok/s | 优秀 | 7.5GB |

（来自公开实测，仅作量级参考；实际随硬件/温度/prompt 长度大幅波动。）
