//! 推理时特调（Inference-Time Tuning）。
//!
//! 核心原则（用户明确要求）：**不改模型权重**，只在推理阶段调节策略——
//!  1. 推测解码（Speculative Decoding）：草稿模型/特征级草稿先猜 K 个 token，
//!     目标模型一次前向验证，输出分布无损、速度 2–6x；
//!  2. 自适应采样（Adaptive Sampling）：按 token 熵动态调 temperature/top-k/top-p/min-p，
//!     不确定处多探索、确定处更贪心；
//!  3. Prompt 缓存：复用 system/技能提示词的 KV Cache，Agent 循环降首 token 延迟；
//!  4. Flash Attention：降 KV Cache 占用，同显存换更长上下文。
//!
//! 本模块只做**配置建模 + 合法性校验 + 生成引擎启动参数**，不实际跑进程，
//! 因此零依赖、可纯逻辑单测。参数命名对齐 llama.cpp 实测 CLI（见 docs/engines.md）。

use crate::engine::{EngineDescriptor, TuningCapability};

/// 推测解码的方式（都不改目标模型权重）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpeculativeMode {
    /// 关闭。
    Off,
    /// 独立草稿模型（llama-server `-md` + `--spec-type draft-simple`）。
    DraftModel { draft_path: String },
    /// EAGLE-3 特征级草稿（读目标模型 hidden states，接受率更高）。
    Eagle3 { draft_path: String },
    /// n-gram 免草稿（无需额外模型，从 prompt 里找 n-gram 猜词）。
    Ngram { n: u32 },
}

impl SpeculativeMode {
    /// 需要的能力（用于校验引擎是否支持）。
    pub fn required_capability(&self) -> Option<TuningCapability> {
        match self {
            SpeculativeMode::Off => None,
            SpeculativeMode::DraftModel { .. } => Some(TuningCapability::SpeculativeDraft),
            SpeculativeMode::Eagle3 { .. } => Some(TuningCapability::SpeculativeEagle),
            SpeculativeMode::Ngram { .. } => Some(TuningCapability::SpeculativeNgram),
        }
    }

    /// 是否启用推测解码。
    pub fn is_enabled(&self) -> bool {
        !matches!(self, SpeculativeMode::Off)
    }
}

/// 采样策略（推理时可调，不改权重）。
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingConfig {
    /// 采样温度 0.0-2.0（Agent 场景偏低 0.3，创作偏高 0.8）。
    pub temperature: f32,
    /// top-k 采样（0 = 关闭）。
    pub top_k: u32,
    /// top-p 核采样 0.0-1.0。
    pub top_p: f32,
    /// min-p 过滤（比 top-p 更稳的新型过滤，llama.cpp 支持）。
    pub min_p: f32,
    /// 重复惩罚 1.0 = 关闭。
    pub repeat_penalty: f32,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.0,
        }
    }
}

/// 自适应采样档位（token 级动态调节，推理时特调的进阶项）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaptiveProfile {
    /// 关闭：全程用固定 SamplingConfig。
    Fixed,
    /// 代码/Agent 模式：低温低 top-p，减少幻觉工具调用。
    Precision,
    /// 创作模式：高温高 top-p，鼓励多样性。
    Creative,
    /// 平衡模式：按 token 熵在中段抬温、稳定段降温。
    Balanced,
}

/// 一份完整的推理时特调配置。
#[derive(Debug, Clone, PartialEq)]
pub struct InferenceTuning {
    pub speculative: SpeculativeMode,
    pub sampling: SamplingConfig,
    pub adaptive: AdaptiveProfile,
    /// 是否启用 prompt 缓存（Agent 技能提示词复用）。
    pub prompt_cache: bool,
    /// 是否启用 Flash Attention。
    pub flash_attn: bool,
    /// 上下文长度。
    pub ctx_size: u32,
    /// CPU 线程数（0 = 引擎自动）。
    pub threads: u32,
}

impl Default for InferenceTuning {
    fn default() -> Self {
        Self {
            speculative: SpeculativeMode::Off,
            sampling: SamplingConfig::default(),
            adaptive: AdaptiveProfile::Balanced,
            prompt_cache: true,
            flash_attn: false,
            ctx_size: 4096,
            threads: 0,
        }
    }
}

/// 校验错误。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TuningError {
    /// 某能力不被引擎支持。
    Unsupported {
        capability: TuningCapability,
        engine: &'static str,
    },
    /// 参数越界。
    OutOfRange { field: &'static str, detail: String },
}

impl std::fmt::Display for TuningError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TuningError::Unsupported { capability, engine } => {
                write!(f, "引擎 {} 不支持特调 {:?}", engine, capability)
            }
            TuningError::OutOfRange { field, detail } => {
                write!(f, "参数 {} 越界：{}", field, detail)
            }
        }
    }
}

impl InferenceTuning {
    /// 校验配置：参数范围 + 引擎能力。
    pub fn validate(&self, engine: &EngineDescriptor) -> Result<(), TuningError> {
        if !(0.0..=2.0).contains(&self.sampling.temperature) {
            return Err(TuningError::OutOfRange {
                field: "temperature",
                detail: format!("{} 不在 0.0-2.0", self.sampling.temperature),
            });
        }
        if !(0.0..=1.0).contains(&self.sampling.top_p) {
            return Err(TuningError::OutOfRange {
                field: "top_p",
                detail: format!("{} 不在 0.0-1.0", self.sampling.top_p),
            });
        }
        if !(0.0..=1.0).contains(&self.sampling.min_p) {
            return Err(TuningError::OutOfRange {
                field: "min_p",
                detail: format!("{} 不在 0.0-1.0", self.sampling.min_p),
            });
        }
        if self.sampling.repeat_penalty < 1.0 {
            return Err(TuningError::OutOfRange {
                field: "repeat_penalty",
                detail: format!("{} 小于 1.0", self.sampling.repeat_penalty),
            });
        }
        if self.ctx_size == 0 {
            return Err(TuningError::OutOfRange {
                field: "ctx_size",
                detail: "不能为 0".into(),
            });
        }
        if let Some(cap) = self.speculative.required_capability() {
            if !engine.supports_tuning(cap) {
                return Err(TuningError::Unsupported {
                    capability: cap,
                    engine: engine.id,
                });
            }
            if let SpeculativeMode::Ngram { n } = &self.speculative {
                if *n == 0 || *n > 64 {
                    return Err(TuningError::OutOfRange {
                        field: "ngram.n",
                        detail: format!("{} 不在 1-64", n),
                    });
                }
            }
        }
        if self.flash_attn && !engine.supports_tuning(TuningCapability::FlashAttention) {
            return Err(TuningError::Unsupported {
                capability: TuningCapability::FlashAttention,
                engine: engine.id,
            });
        }
        if self.prompt_cache && !engine.supports_tuning(TuningCapability::PromptCache) {
            return Err(TuningError::Unsupported {
                capability: TuningCapability::PromptCache,
                engine: engine.id,
            });
        }
        Ok(())
    }

    /// 按自适应档位解析出实际采样参数（token 级动态调节在服务端/采样器执行，
    /// 这里给出档位对应的基准值，便于 GUI 预览与单测）。
    pub fn effective_sampling(&self) -> SamplingConfig {
        let mut s = self.sampling.clone();
        match self.adaptive {
            AdaptiveProfile::Fixed => s,
            AdaptiveProfile::Precision => {
                s.temperature = s.temperature.min(0.3);
                s.top_p = s.top_p.min(0.9);
                s
            }
            AdaptiveProfile::Creative => {
                s.temperature = s.temperature.max(0.8);
                s.top_p = s.top_p.max(0.95);
                s
            }
            AdaptiveProfile::Balanced => s,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{LLAMA_CPP, MLC_LLM, ONNX_GENAI};

    #[test]
    fn default_tuning_valid_on_all_engines() {
        let t = InferenceTuning::default();
        for e in crate::engine::ALL_ENGINES {
            assert!(t.validate(e).is_ok(), "默认配置应在 {} 上合法", e.id);
        }
    }

    #[test]
    fn adaptive_profiles_change_sampling_without_touching_weights() {
        let mut t = InferenceTuning {
            sampling: SamplingConfig {
                temperature: 0.7,
                ..Default::default()
            },
            adaptive: AdaptiveProfile::Precision,
            ..Default::default()
        };
        assert!(t.effective_sampling().temperature <= 0.3);
        t.adaptive = AdaptiveProfile::Creative;
        assert!(t.effective_sampling().temperature >= 0.8);
        // 原配置不被改（纯函数，权重与配置都不变）。
        assert_eq!(t.sampling.temperature, 0.7);
        assert_eq!(t.adaptive, AdaptiveProfile::Creative);
    }

    #[test]
    fn speculative_capability_gating() {
        let t = InferenceTuning {
            speculative: SpeculativeMode::Eagle3 {
                draft_path: "/models/eagle3.gguf".into(),
            },
            ..Default::default()
        };
        assert!(t.validate(&LLAMA_CPP).is_ok());
        // ONNX 不支持 EAGLE-3，应拒绝。
        assert!(matches!(
            t.validate(&ONNX_GENAI),
            Err(TuningError::Unsupported { .. })
        ));
    }

    #[test]
    fn out_of_range_rejected() {
        let t = InferenceTuning {
            sampling: SamplingConfig {
                temperature: 3.0,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(matches!(
            t.validate(&LLAMA_CPP),
            Err(TuningError::OutOfRange {
                field: "temperature",
                ..
            })
        ));
        let t = InferenceTuning {
            ctx_size: 0,
            ..Default::default()
        };
        assert!(t.validate(&LLAMA_CPP).is_err());
    }

    #[test]
    fn ngram_bounds() {
        for (n, ok) in [(0, false), (8, true), (65, false)] {
            let t = InferenceTuning {
                speculative: SpeculativeMode::Ngram { n },
                ..Default::default()
            };
            assert_eq!(t.validate(&LLAMA_CPP).is_ok(), ok, "ngram.n={}", n);
        }
    }

    #[test]
    fn flash_attn_gating() {
        let t = InferenceTuning {
            flash_attn: true,
            ..Default::default()
        };
        assert!(t.validate(&LLAMA_CPP).is_ok());
        assert!(matches!(
            t.validate(&MLC_LLM),
            Err(TuningError::Unsupported { .. })
        ));
    }
}
