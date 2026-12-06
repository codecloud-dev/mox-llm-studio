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

## llamafile：CPU 单文件推理参考

llamafile（Mozilla Builders / Mozilla.ai，Apache-2.0）是用户提到的"CPU 项目"原型：
把 **llama.cpp + 模型 + Cosmopolitan Libc** 压成**单个可执行文件**，双击即跑、免安装、跨 OS/CPU 架构。

### 三个值得抄的设计

1. **运行时 CPU 特性探测**（`llamafile/check_cpu.c`）：
   用 `__attribute__((constructor(101)))` 在 C++ 动态分配内存**之前**检查 SSE3 / SSSE3 / AVX / AVX2；
   缺特性直接报错退出，并给友好提示："2017 后 AMD / 2013 后 Intel 通常可用"。
   → 对我们的启示：启动器应先探测 CPU 能力，再决定加载哪个量化档/后端，避免直接崩溃。
2. **两层 CLI**（`docs/cli_arguments.md`）：
   wrapper 层（`--server` / `--chat` / `--cli` / `--gpu`）+ 透传层（llama.cpp 原生参数）；
   帮助按模式分视图（`--help` / `--server --help` / `--chat --help` / `--cli --help`）。
   → 对应我们的 `serve` / `run` 子命令 + 引擎参数透传。
3. **模型与引擎同封**：单文件自带模型，彻底消除"环境配置"门槛。
   → 未来的打包管线可借鉴（对应 moxsh-proot 的资产分发经验）。

### 与本项目目标的关系

llamafile 证明了"CPU 跑大模型"在工程上完全可行——关键是量化（Q4_K_M/Q8_0）+ CPU 特性利用 + 单文件分发。
mox-llm-studio 的差异化在于**多引擎调度 + 推理时特调**（推测解码/自适应采样），
把 llamafile 的"能跑"推进到"又快又保质、且能在 GPU/NPU 上继续翻几倍"。

## MLC LLM：编译态与运行态分离参考

MLC LLM（mlc-ai，Apache-2.0）源码研究（`python/mlc_llm/cli/`）：

- **子命令体系**：`compile` / `convert_weight` / `gen_config` / `chat` / `serve` / `check_device` / `package`；
  主入口 `__main__.py` 按子命令**懒加载**对应模块（用到才 import，启动快）。
  → 对应我们的 `engines` / `tune-list` / `serve` / `run` 子命令设计。
- **编译态与运行态分离**：权重转换 + 编译（`compile`）产出平台产物，`serve`/`chat` 只加载产物。
  → 对应我们的"引擎注册表（能力描述）+ 启动计划（运行时）"分层。
- **设备检查**：`check_device` 子命令显式暴露后端探测。
  → 与 llamafile 的 CPU 探测同理，启动器应先探测再选后端。
