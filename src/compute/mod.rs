//! 多设备计算架构 —— mox-llm-studio 0.4.0 起的核心能力。
//!
//! 本模块把"推理在哪里、怎么算"从模型前向里解耦出来，提供：
//!   - [`device`]：CPU / CUDA / Vulkan / WebGPU / Metal / 异构 / 自动 设备抽象与探测；
//!   - [`backend`]：可插拔计算后端（多线程 CPU、SIMT 软件 GPU、异构分派）；
//!   - [`scheduler`]：CPU+GPU 层切分策略（first/last/interleave/even）；
//!   - [`quant`]：Q8/Q4 权重量化（内存带宽加速 + 精度可控）。
//!
//! 架构思想参考 candle / ggml / ONNX ExecutionProvider / llama.cpp，
//! 但全部为自研实现、零三方依赖，可在桌面 / Android / WebAssembly 复用。
//! 真实硬件后端通过 [`backend::ComputeBackend`] trait 接入，默认提供零依赖的可移植路径。

pub mod backend;
pub mod context;
pub mod device;
pub mod quant;
pub mod scheduler;

pub use backend::{BackendKind, ComputeBackend, ComputeStats};
pub use context::ComputeContext;
pub use device::{detect, resolve_auto, Device, DeviceInfo, GpuApi};
pub use quant::{mean_abs_error, QuantKind, QuantizedTensor};
pub use scheduler::{LayerPlan, SplitPolicy};
