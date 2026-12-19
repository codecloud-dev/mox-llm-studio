//! mox-llm-studio 核心库。
//!
//! MoX 自研内置推理引擎：张量算子 / 分词 / 模型前向 / 采样 / 权重格式 / HTTP 服务全部手写，
//! 零三方依赖、进程内推理，对接 moxsh-terminal 端侧 AI。
//!
//! 真实推理路径（0.3.0 起）:
//! - `nn::tensor` / `nn::tokenizer` / `nn::weights` / `nn::model` / `nn::sampler`：自研内核；
//! - `engine_core`：进程内引擎门面 `NativeEngine`（MFP `kernel.inference` 内置插槽）；
//! - `http_server`：纯 std HTTP/1.1 + JSON + OpenAI 兼容端点 + SSE；
//! - `cli`：CLI 参数解析（零三方依赖）。
//!
//! 兼容层（保留供 MFP 协议兼容与参数命名参考，不参与真实推理）:
//! - `engine` / `backend` / `tuning` / `server` / `runtime` / `mfp`：0.1–0.2 多引擎描述与配置层。
//!
//! 全部零三方依赖、纯逻辑，便于桌面（Tauri）、Android、WebAssembly 多端复用。

pub mod backend;
pub mod cli;
pub mod engine;
pub mod engine_core;
pub mod http_server;
pub mod nn;
pub mod mfp;
pub mod runtime;
pub mod server;
pub mod tuning;

/// 核心库版本（与 Cargo.toml 对齐，GUI 关于页展示）。
pub const VERSION: &str = "0.3.0";
