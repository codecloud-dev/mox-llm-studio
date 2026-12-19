# Changelog

## [0.3.0] - 2026-12-19

### 方向纠正

- 明确定位：本项目是 MoX **自己研发的、内置的、零第三方依赖**推理引擎，不是第三方引擎（llama.cpp / MLC / ONNX）的调度壳。
- 0.2.0 及以前的多引擎注册表/后端插槽/启动计划/进程运行时保留为兼容层，**不再参与任何真实推理**。

### Added — 纯自研内核

- `nn::tensor`：手写行主序张量，`matmul` / `matvec` / softmax / RMSNorm / SiLU / RoPE / 确定性 LCG。
- `nn::tokenizer`：自研 byte-level BPE 分词器，内置词表（256 字节 + 6 合并）与自定义词表/合并规则加载。
- `nn::weights`：自有 `.mox` 权重格式（magic `MOXWGT\0\x01`）+ 内置微模型（2 层 / dim 32 / 4 头 / vocab 262 / seed 20261219）。
- `nn::sampler`：greedy / temperature / top-k / top-p / min-p / repeat penalty，确定性 PRNG，可复现。
- `nn::model`：自研 decoder-only Transformer 前向（Embedding → GQA → KV cache → FFN → LM head）。
- `engine_core::NativeEngine`：进程内引擎门面，`kernel.inference` 作为 MFP 不可替换内置推理插槽。
- `http_server`：纯 std 手写 HTTP/1.1 + JSON + OpenAI 兼容端点（`/health` / `/v1/models` / `/v1/chat/completions`）+ SSE 流式。
- `docs/model-format.md`：`.mox` 权重格式规范。

### Changed

- `moxllm smoke` / `run` / `serve` 全部改走进程内自研引擎，零外部进程、零 fork。
- `serve` 不再拉起 `llama-server`，改为进程内引擎 + 纯 std HTTP 服务。
- README 中英双语、CLI 帮助、库文档全面改写为自研定位；`docs/engines.md` 标注为历史调研底稿。
- 版本统一到 `0.3.0`，Cargo.toml 依赖表保持为空（零三方依赖）。

### Verified

- `cargo test --all-targets`：82 passed；`cargo build --release`：成功。
- `moxllm --version` → 0.3.0；`moxllm smoke` 真跑自研前向与采样（非 mock）。
- `moxllm serve` 真跑：`/health` / `/v1/models` / `/v1/chat/completions`（含 stream SSE）全部返回正确。

## [0.2.0] - 2026-12-17

### Added

- 新增 `runtime::EngineProcess`：真正拉起引擎子进程、等待本地端点可连接、阻塞等待退出、停止时回收进程，避免僵尸进程。
- `moxllm serve` 从“只打印启动计划”升级为受管启动：打印计划与 pid，等待端点就绪后才提示终端可连接；启动失败、端口未就绪、引擎异常退出全部显式报错。
- 新增 5 个运行时单测：`HTTP/HTTPS` 端点解析、本地端口就绪探测、超时失败、启动失败命名、真实退出状态；全仓共 51 个单测。
- 新增本变更日志。

### Changed

- `Cargo.toml` / `lib.rs` / README 中英双语版本统一到 `0.2.0`。
- README 明确：这是自研本地推理引擎工作台，不是单纯的小模型占位仓库；核心包含引擎能力注册表、可替换后端插槽、推理时特调、启动计划、进程运行时与 MFP 插件入口。
- `run` 保持只输出计划的语义，真正一次性生成继续由 `smoke` 与引擎 CLI 负责，避免误报成功。

### Verified

- `cargo fmt`
- `cargo test --all-targets`：51 passed
- `cargo clippy --all-targets -- -D warnings`：0 warnings
