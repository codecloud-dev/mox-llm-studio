//! 自研推理引擎门面 —— 进程内运行，零三方依赖、零外部进程。
//!
//! 这就是 mox-llm-studio 的"引擎本身"：加载 `.mox` 权重（或内置微模型）后，直接在当前
//! 进程里跑 `nn::Model` 的前向与采样，对外提供同步的生成接口。
//!
//! 0.4.0 起：引擎持有可插拔 [`ComputeContext`]，支持 CPU / GPU / 异构 / 量化；
//! 默认（`builtin()` / `from_files()`）走 CPU 路径，保持向后兼容。
//! 用 `with_device()` 显式指定设备、量化、线程数，前向即经多后端分派。
//!
//! 与 MFP 插槽的关系：本引擎是内置默认推理后端（保留名 `kernel.inference`，
//! 不可替换），插件可通过 `market.*` 之外的插槽注册替代实现——但选择权在用户，
//! 默认永远跑这份自研内核。

use std::sync::Mutex;

use crate::compute::context::ComputeContext;
use crate::compute::device::Device;
use crate::compute::quant::QuantKind;
use crate::compute::scheduler::SplitPolicy;
use crate::compute::ComputeStats;
use crate::nn::model::{Generation, Model};
use crate::nn::weights::Weights;
use crate::nn::tokenizer::Tokenizer;
use crate::tuning::{InferenceTuning, SamplingConfig};

/// 引擎加载错误。
#[derive(Debug, Clone, PartialEq)]
pub enum EngineError {
    Load(String),
    Generate(String),
    Busy(String),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Load(d) => write!(f, "模型加载失败：{}", d),
            Self::Generate(d) => write!(f, "生成失败：{}", d),
            Self::Busy(d) => write!(f, "引擎忙：{}", d),
        }
    }
}
impl std::error::Error for EngineError {}

/// 引擎身份信息（GUI / `/v1/models` 展示）。
#[derive(Debug, Clone, PartialEq)]
pub struct EngineInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub version: &'static str,
    pub model_name: String,
    pub vocab_size: usize,
    pub max_seq: usize,
    /// 0.4.0：当前计算设备展示名。
    pub device: String,
    /// 0.4.0：量化级别展示名。
    pub quant: String,
}

/// 设备/量化配置（构造引擎时传入）。
#[derive(Debug, Clone, PartialEq)]
pub struct EngineConfig {
    pub device: Device,
    pub quant: QuantKind,
    pub threads: usize,
    pub gpu_warps: usize,
    pub split: SplitPolicy,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            device: Device::Cpu,
            quant: QuantKind::F32,
            threads: 0,
            gpu_warps: 0,
            split: SplitPolicy::First,
        }
    }
}

/// 自研进程内引擎。
pub struct NativeEngine {
    model: Mutex<Model>,
    info: EngineInfo,
    tuning: InferenceTuning,
    config: EngineConfig,
}

impl NativeEngine {
    /// 用内置微模型构造（无需任何外部文件），默认 CPU 路径。
    pub fn builtin() -> Result<Self, EngineError> {
        let weights = Weights::builtin_tiny();
        let tok = Tokenizer::builtin();
        Self::from_parts(weights, tok, "mox-tiny-builtin".into(), EngineConfig::default())
    }

    /// 从 `.mox` 权重文件 + 词表文件加载，默认 CPU 路径。
    pub fn from_files(
        model_path: &str,
        vocab_path: &str,
        merges_path: &str,
    ) -> Result<Self, EngineError> {
        let weights = Weights::load(model_path).map_err(EngineError::Load)?;
        let tok = Tokenizer::from_files(vocab_path, merges_path).map_err(EngineError::Load)?;
        let name = model_path.rsplit('/').next().unwrap_or(model_path).to_string();
        Self::from_parts(weights, tok, name, EngineConfig::default())
    }

    /// 按显式配置构造（支持设备/量化/线程/异构切分）。
    pub fn with_config(
        weights: Weights,
        tok: Tokenizer,
        model_name: String,
        config: EngineConfig,
    ) -> Result<Self, EngineError> {
        Self::from_parts(weights, tok, model_name, config)
    }

    fn from_parts(
        weights: Weights,
        tok: Tokenizer,
        model_name: String,
        config: EngineConfig,
    ) -> Result<Self, EngineError> {
        let resolved_device = match &config.device {
            Device::Auto => crate::compute::resolve_auto().0,
            d => d.clone(),
        };
        let ctx = ComputeContext::new(
            &resolved_device,
            &weights,
            config.quant,
            config.threads,
            config.gpu_warps,
            config.split,
        )
        .map_err(EngineError::Load)?;
        let backend_name = ctx.backend_name();
        let model = Model::new(weights, tok)
            .map_err(EngineError::Load)?
            .with_compute(ctx);
        let info = EngineInfo {
            id: "kernel.inference",
            name: "MoX 自研推理引擎",
            version: crate::VERSION,
            model_name,
            vocab_size: model.config().vocab_size,
            max_seq: model.config().max_seq,
            device: backend_name,
            quant: config.quant.as_str().to_string(),
        };
        Ok(Self {
            model: Mutex::new(model),
            info,
            tuning: InferenceTuning::default(),
            config,
        })
    }

    pub fn info(&self) -> &EngineInfo {
        &self.info
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// 供 HTTP 层把单个 token id 解码成流式 delta 文本。
    pub fn model_tokenizer(&self) -> std::sync::MutexGuard<'_, Model> {
        self.model.lock().expect("引擎锁未被毒化")
    }

    pub fn set_tuning(&mut self, tuning: InferenceTuning) {
        self.tuning = tuning;
    }

    /// 计算统计快照（真实计数）。
    pub fn stats(&self) -> ComputeStats {
        self.model
            .lock()
            .map(|m| m.compute().map(|c| c.stats_snapshot()).unwrap_or_default())
            .unwrap_or_default()
    }

    /// 清空计算统计（bench 前调用）。
    pub fn reset_stats(&self) {
        if let Ok(m) = self.model.lock() {
            if let Some(c) = m.compute() {
                c.reset_stats();
            }
        }
    }

    /// 同步生成（进程内直接前向，无 IPC、无子进程）。
    pub fn generate(&self, prompt: &str, max_new: usize, seed: u64) -> Result<Generation, EngineError> {
        let model = self.model.lock().map_err(|e| EngineError::Busy(e.to_string()))?;
        let sampling: SamplingConfig = self.tuning.effective_sampling();
        model
            .generate(prompt, max_new, &sampling, seed)
            .map_err(EngineError::Generate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_engine_info() {
        let e = NativeEngine::builtin().unwrap();
        assert_eq!(e.info().id, "kernel.inference");
        assert!(e.info().name.contains("自研"));
        assert!(e.info().vocab_size > 0);
        assert!(e.info().device.contains("CPU"));
    }

    #[test]
    fn builtin_engine_generates() {
        let e = NativeEngine::builtin().unwrap();
        let out = e.generate("hello", 3, 42).unwrap();
        assert_eq!(out.token_ids.len(), 3);
    }

    #[test]
    fn engine_is_kernel_reserved_slot() {
        let e = NativeEngine::builtin().unwrap();
        assert!(e.info().id.starts_with("kernel."));
    }

    #[test]
    fn configured_engine_exposes_device_and_stats() {
        let e = NativeEngine::with_config(
            Weights::builtin_tiny(),
            Tokenizer::builtin(),
            "bench-model".into(),
            EngineConfig {
                device: Device::Hybrid {
                    api: crate::compute::device::GpuApi::Cuda,
                    gpu_layers: 1,
                },
                quant: QuantKind::Q8,
                threads: 2,
                gpu_warps: 2,
                split: SplitPolicy::First,
            },
        )
        .unwrap();
        assert!(e.info().device.contains("异构"));
        assert_eq!(e.info().quant, "q8");
        let _ = e.generate("hello", 3, 1).unwrap();
        let s = e.stats();
        assert!(s.gpu_matvec_calls > 0 && s.cpu_matvec_calls > 0);
        e.reset_stats();
        assert_eq!(e.stats().matvec_calls, 0);
    }
}
