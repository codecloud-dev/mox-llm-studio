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

## CLI 设计参考（来自 llama.cpp 源码）

`moxllm` 的命令行设计直接参考 llama.cpp `tools/cli` + `common/arg.cpp` 的成熟做法：

| llama.cpp 机制 | 源码位置 | moxllm 对应实现 |
| --- | --- | --- |
| 声明式参数表 `common_arg(name).set_env("LLAMA_ARG_*")` | `common/arg.cpp:1434+` | `src/cli.rs::parse` 的 match 表 + 环境变量默认值 |
| 环境变量覆盖，命令行优先 | `common/arg.cpp:114` `getenv(env)` | `MOX_LLM_*` 作默认值，argv 覆盖 |
| 反向布尔变量 `LLAMA_ARG_NO_*` | `common/arg.cpp:107` `string_replace_all` | 预留（当前 CLI 无布尔开关） |
| 短名/长名双写（`-t`/`--threads`） | `tools/cli/README.md` 参数表 | `-m`/`--model`、`-p`/`--port` 等 |
| 帮助文本自动从参数表生成 | `llama-gen-docs` | `help_text()` 从同一份注册表拼装 |

### 为什么值得抄这套

1. **声明式 > 命令式**：参数名/默认值/环境变量名集中在一处，不会散落各处导致文档与代码不一致；
2. **环境变量优先做默认值**：CI / systemd / Docker 里改环境变量就能改配置，不用改命令行；
3. **零三方依赖**：llama.cpp 自己实现 `common_arg`，我们也零依赖（纯 Rust match），Android/浏览器都能用。

### 引擎类别的 CLI 形态参考

- **llama.cpp**：`llama-cli`（一次性/交互推理）+ `llama-server`（OpenAI 服务），一套参数表两用 → 我们的 `serve` / `run` 沿用；
- **llamafile**：把引擎 + 模型打成单个可执行文件，自带 HTTP 服务，双击即跑 → 值得做进未来的打包管线；
- **MLC LLM**：`mlc_llm serve` / `mlc_llm chat`，编译期产物 + 运行时分离 → 对应我们的"编译态模型 + 启动计划"。
