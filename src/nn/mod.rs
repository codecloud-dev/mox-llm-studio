//! 自研推理内核（neural net）—— 纯 Rust、零三方依赖。
//!
//! `tensor` 手写算子 → `weights` 自有模型格式 → `tokenizer` BPE →
//! `sampler` 采样策略 → `model` decoder-only Transformer 前向。
//! 这一层完全不感知进程 / HTTP / 插件，可独立单测、可编到 WASM/Android。

pub mod model;
pub mod sampler;
pub mod tensor;
pub mod tokenizer;
pub mod weights;
