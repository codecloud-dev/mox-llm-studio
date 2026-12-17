# Changelog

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
