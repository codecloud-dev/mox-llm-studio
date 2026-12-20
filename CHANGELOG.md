# Changelog

## [0.4.0.0100] - 2026-12-20

> 版本规则升级：在现有版本后追加第四段 4 位小数，按改动规模分级（大改仓 `.0100` / 小改仓 `.0001`）。本仓是**完全自研、内置、零三方依赖的推理引擎**（非第三方引擎调度壳，也非小模型），按大改仓 `0.4.0 → 0.4.0.0100`，tag `v0.4.0.0100`。Cargo semver 不接受四段（实测 `cargo build` 报 `unexpected character '.' after patch version number`），故 `Cargo.toml` / `Cargo.lock` 保持三段 `0.4.0`；四段版本以 `src/lib.rs` 的 `VERSION` 常量、`moxllm --version`、README、本 CHANGELOG、tag / Release 为准。

### 新增

- `docs/edge-deployment.md`：端侧部署形态文档，覆盖 Android ARM64 NEON（纯安全 Rust，编译器自动向量化）、CPU-only 快速路径、CPU+GPU 异构层切分、Q8/Q4 低比特、WES 休眠释放、温控/电池治理、zero-silent-fallback，附 `moxllm devices` / `moxllm bench` 等真机可复制命令；明确"自研内核 + 博采众长"立场与零三方依赖边界。

### 变更

- `src/lib.rs` 的 `VERSION` 常量 `0.4.0 → 0.4.0.0100`，`moxllm --version` 输出四段。
- moxsh-suite 兼容矩阵以大改仓 `.0100` 登记本仓目标版本；真正排除的是未克隆的小模型仓 `molecule-lm`。

### 验证

- `cargo test --all-targets`：**107 passed / 0 failed / 0 ignored**，与 0.4.0 持平。
- `cargo build` 对四段版本报 `unexpected character '.' after patch version number`（已实测），因此 `Cargo.toml` / `Cargo.lock` 保持三段 `0.4.0`，四段只在 `VERSION` 常量与文档 / tag / Release 体现。

## [0.4.0] - 2026-12-19

### 多设备计算架构（内核自研 + 博采众长）

- **方向补充**：自研 ≠ 闭门造车。大量参考 candle `Device`、ggml backend/Q8·Q4、
  ONNX ExecutionProvider、llama.cpp 层切分等成熟设计，但全部自研实现、零三方依赖；
  目标是提供比第三方引擎**更多设备、更多量化档位、更多异构策略、更多参数与用法**。
- `compute::device`：CPU/CUDA/Vulkan/WebGPU/Metal/Hybrid/Auto 设备抽象与真实探测，
  `software` 路径诚实标注、不冒充硬件加速，`auto` 给出带理由的建议。
- `compute::backend`：`ComputeBackend` trait + 多线程 CPU（4 路展开点积、`chunks_mut` 行分片）、
  GPU 软件 SIMT 路径、Hybrid 异构分派；`build_backend()` 工厂，真实硬件后端实现同一 trait 即可接入。
- `compute::scheduler`：`LayerPlan` + first/last/interleave/even 四种 CPU+GPU 层切分策略。
- `compute::quant`：Q8/Q4 逐行对称量化（权重内存 1/4、1/8），精度可测，收益来自内存带宽（如实说明）。
- `compute::context`：模型级计算上下文，把后端+量化权重+真实统计绑定，前向经 `mv()` 统一分派。
- `nn::model`：可选挂载 `ComputeContext`，所有 matvec 经可插拔后端；无上下文保持向后兼容。
- `engine_core`：`EngineConfig` 支持设备/量化/线程/异构切分，`EngineInfo` 展示设备与量化，暴露 `stats()`。
- `cli` / `bin`：新增 `--device` `--quant` `--gpu-layers` `--split`，新增 `devices`（设备探测）、
  `bench`（6 种配置真实性能基准）命令。
- `bench`：真实计时与算子计数，输出 CPU/GPU/异构/量化对比，异构用例显示 `GPU/CPU` 两条路径调用数。

### 验证

- `cargo test --all-targets`：107 passed（新增 device/backend/scheduler/quant/context/bench 单测）。
- 关键一致性测试：CPU 多后端无量化与原路径**逐 token 完全一致**；异构+Q8 两条路径均真实执行。
- 真跑：`devices` / `bench` / 各设备参数 `smoke` / 异构+量化 `serve`（三端点含 SSE）全部通过。
- 诚实边界：本沙箱无真实 GPU，`--device cuda` 等走软件 SIMT；微模型上量化收益不明显已如实说明。

### 文档

- README 中英更新多设备定位与"参考但不闭门造车"立场；新增 `docs/compute.md` 架构文档（含参考来源对照）。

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
