//! 自研推理引擎门面 —— 进程内运行，零三方依赖、零外部进程。
//!
//! 这就是 mox-llm-studio 的"引擎本身"：不再 fork llama-server，也不引用
//! llama.cpp / MLC / ONNX。加载 `.mox` 权重（或内置微模型）后，直接在当前
//! 进程里跑 `nn::Model` 的前向与采样，对外提供同步的生成接口。
//!
//! 与 MFP 插槽的关系：本引擎是内置默认推理后端（保留名 `kernel.inference`，
//! 不可替换），插件可通过 `market.*` 之外的插槽注册替代实现——但选择权在
//! 用户，默认永远跑这份自研内核。

use std::sync::Mutex;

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
}

/// 自研进程内引擎。
pub struct NativeEngine {
    model: Mutex<Model>,
    info: EngineInfo,
    tuning: InferenceTuning,
}

impl NativeEngine {
    /// 用内置微模型构造（无需任何外部文件）。
    pub fn builtin() -> Result<Self, EngineError> {
        let model = Model::builtin().map_err(EngineError::Load)?;
        let info = EngineInfo {
            id: "kernel.inference",
            name: "MoX 自研推理引擎",
            version: crate::VERSION,
            model_name: "mox-tiny-builtin".into(),
            vocab_size: model.config().vocab_size,
            max_seq: model.config().max_seq,
        };
        Ok(Self {
            model: Mutex::new(model),
            info,
            tuning: InferenceTuning::default(),
        })
    }

    /// 从 `.mox` 权重文件 + 词表文件加载。
    pub fn from_files(
        model_path: &str,
        vocab_path: &str,
        merges_path: &str,
    ) -> Result<Self, EngineError> {
        let weights = Weights::load(model_path).map_err(EngineError::Load)?;
        let tok = Tokenizer::from_files(vocab_path, merges_path).map_err(EngineError::Load)?;
        let model = Model::new(weights, tok).map_err(EngineError::Load)?;
        let name = model_path.rsplit('/').next().unwrap_or(model_path).to_string();
        let info = EngineInfo {
            id: "kernel.inference",
            name: "MoX 自研推理引擎",
            version: crate::VERSION,
            model_name: name,
            vocab_size: model.config().vocab_size,
            max_seq: model.config().max_seq,
        };
        Ok(Self {
            model: Mutex::new(model),
            info,
            tuning: InferenceTuning::default(),
        })
    }

    pub fn info(&self) -> &EngineInfo {
        &self.info
    }

    /// 供 HTTP 层把单个 token id 解码成流式 delta 文本。
    pub fn model_tokenizer(&self) -> std::sync::MutexGuard<'_, Model> {
        self.model.lock().expect("引擎锁未被毒化")
    }

    pub fn set_tuning(&mut self, tuning: InferenceTuning) {
        self.tuning = tuning;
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
    }

    #[test]
    fn builtin_engine_generates() {
        let e = NativeEngine::builtin().unwrap();
        let out = e.generate("hello", 3, 42).unwrap();
        assert_eq!(out.token_ids.len(), 3);
    }

    #[test]
    fn engine_is_kernel_reserved_slot() {
        // 内置引擎 id 用 kernel. 保留名，符合 MFP 不可替换插槽约定。
        let e = NativeEngine::builtin().unwrap();
        assert!(e.info().id.starts_with("kernel."));
    }
}
