//! mox-llm-studio 核心库。
//!
//! 本地大模型工作台：多引擎推理 + 推理时特调（不改权重）+ 对接 moxsh-terminal 端侧 AI。
//!
//! - `engine`：引擎能力注册表（llama.cpp / MLC LLM / ONNX GenAI）；
//! - `backend`：可替换推理后端插槽（MFP `inference-backend`，llama.cpp 为内置实现）；
//! - `tuning`：推理时特调配置（推测解码 / 自适应采样 / prompt 缓存 / Flash Attention）；
//! - `server`：启动计划生成（引擎参数 + 本地端点，供 GUI/CLI 共用）；
//! - `mfp`：MFP v1 最小插件进程入口（initialize / ping / contribution）。
//!
//! 全部零三方依赖、纯逻辑，便于桌面（Tauri）、Android、WebAssembly 多端复用。

pub mod backend;
pub mod cli;
pub mod engine;
pub mod mfp;
pub mod runtime;
pub mod server;
pub mod tuning;

/// 核心库版本（与 Cargo.toml 对齐，GUI 关于页展示）。
pub const VERSION: &str = "0.2.0";
