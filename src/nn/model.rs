//! 自研 decoder-only Transformer 前向 —— 零三方依赖。
//!
//! 实现 Llama/Qwen 系架构的推理路径（预填充 + 逐 token 解码）：
//!   token embedding → [RMSNorm → QKV → RoPE → 多头注意力(KV cache) → O 投影 → 残差
//!                      → RMSNorm → gate/up → SiLU 乘积 → down → 残差] × N 层
//!   → final RMSNorm → lm_head → logits
//!
//! 所有运算调用本仓库 `tensor` 模块的手写算子，不调用任何第三方推理库。

use super::sampler::Sampler;
use super::tensor::{rmsnorm, rope, silu, softmax, Tensor};
use super::tokenizer::Tokenizer;
use super::weights::Weights;
use crate::tuning::SamplingConfig;

/// 逐层 KV 缓存：每层缓存已生成序列的 K、V（[seq, dim]）。
#[derive(Debug, Clone)]
pub struct KvCache {
    k: Vec<Tensor>,
    v: Vec<Tensor>,
    len: usize,
}

impl KvCache {
    pub fn new(n_layers: usize, max_seq: usize, dim: usize) -> Self {
        Self {
            k: vec![Tensor::zeros(max_seq, dim); n_layers],
            v: vec![Tensor::zeros(max_seq, dim); n_layers],
            len: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    fn append(&mut self, layer: usize, k: &[f32], v: &[f32]) -> Result<(), String> {
        let pos = self.len;
        if pos >= self.k[layer].rows {
            return Err("KV cache 超出 max_seq，上下文已满".into());
        }
        self.k[layer].row_mut(pos).copy_from_slice(k);
        self.v[layer].row_mut(pos).copy_from_slice(v);
        Ok(())
    }
}

/// 一次生成结果。
#[derive(Debug, Clone, PartialEq)]
pub struct Generation {
    pub token_ids: Vec<u32>,
    pub text: String,
    /// 实际前向的 token 数（含 prompt），用于统计。
    pub tokens_processed: usize,
}

/// 自研Transformer 模型（加载权重后可多次生成）。
pub struct Model {
    w: Weights,
    tok: Tokenizer,
}

impl Model {
    pub fn new(w: Weights, tok: Tokenizer) -> Result<Self, String> {
        if w.config.vocab_size != tok.vocab_size() {
            return Err(format!(
                "词表尺寸不匹配：模型 {} vs 分词器 {}",
                w.config.vocab_size,
                tok.vocab_size()
            ));
        }
        Ok(Self { w, tok })
    }

    /// 加载内置微模型（无外部文件），用于自测与演示。
    pub fn builtin() -> Result<Self, String> {
        Self::new(Weights::builtin_tiny(), Tokenizer::builtin())
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }

    pub fn config(&self) -> &super::weights::ModelConfig {
        &self.w.config
    }

    /// 单 token 前向，返回 logits 向量（长度 = vocab_size）。
    /// `cache` 跨 token 复用；`pos` 为当前 token 在序列中的位置。
    fn forward_token(&self, token: u32, pos: usize, cache: &mut KvCache) -> Result<Vec<f32>, String> {
        let c = &self.w.config;
        let hd = c.head_dim();
        let dim = c.dim;

        // token embedding（取词嵌入矩阵对应行）。
        let mut x = self.w.get("tok_emb")?.row(token as usize).to_vec();
        if x.len() != dim {
            return Err(format!("词嵌入维度错误：{} != {}", x.len(), dim));
        }

        for layer in 0..c.n_layers {
            let p = format!("layer{}.", layer);

            // ── 注意力子层 ──
            let norm_w = self.w.get(&format!("{}attn_norm", p))?.row(0);
            let xn = rmsnorm(&x, norm_w, c.rms_eps);
            let mut q = self.w.get(&format!("{}wq", p))?.matvec(&xn)?;
            let mut k = self.w.get(&format!("{}wk", p))?.matvec(&xn)?;
            let v = self.w.get(&format!("{}wv", p))?.matvec(&xn)?;
            rope(&mut q, hd, pos);
            rope(&mut k, hd, pos);
            cache.append(layer, &k, &v)?;

            // 多头注意力：对每个 head 单独算 softmax(q·k/√hd)·v。
            let mut attn_out = vec![0.0; dim];
            let scale = (hd as f32).sqrt();
            for h in 0..c.n_heads {
                let qh = &q[h * hd..(h + 1) * hd];
                let mut scores = Vec::with_capacity(cache.len() + 1);
                for t in 0..=pos {
                    let kh = &cache.k[layer].row(t)[h * hd..(h + 1) * hd];
                    let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum();
                    scores.push(dot / scale);
                }
                let probs = softmax(&scores);
                for d in 0..hd {
                    let mut val = 0.0;
                    for (t, &pr) in probs.iter().enumerate() {
                        val += pr * cache.v[layer].row(t)[h * hd + d];
                    }
                    attn_out[h * hd + d] = val;
                }
            }
            let wo = self.w.get(&format!("{}wo", p))?.matvec(&attn_out)?;
            for i in 0..dim {
                x[i] += wo[i];
            }

            // ── 前馈子层 ──
            let norm_w2 = self.w.get(&format!("{}ffn_norm", p))?.row(0);
            let xn2 = rmsnorm(&x, norm_w2, c.rms_eps);
            let gate = self.w.get(&format!("{}w_gate", p))?.matvec(&xn2)?;
            let up = self.w.get(&format!("{}w_up", p))?.matvec(&xn2)?;
            let mut h = vec![0.0; c.hidden_dim];
            for i in 0..c.hidden_dim {
                h[i] = silu(gate[i]) * up[i];
            }
            let down = self.w.get(&format!("{}w_down", p))?.matvec(&h)?;
            for i in 0..dim {
                x[i] += down[i];
            }
        }

        let final_norm = self.w.get("final_norm")?.row(0);
        let x = rmsnorm(&x, final_norm, c.rms_eps);
        self.w.get("lm_head")?.matvec(&x)
    }

    /// 从 prompt 生成 token。
    /// `max_new` 为最多新生成的 token 数；`sampling` 为采样策略；`seed` 决定可复现性。
    pub fn generate(
        &self,
        prompt: &str,
        max_new: usize,
        sampling: &SamplingConfig,
        seed: u64,
    ) -> Result<Generation, String> {
        let c = &self.w.config;
        let prompt_ids = self.tok.encode(prompt)?;
        if prompt_ids.is_empty() {
            return Err("prompt 为空".into());
        }
        let total = prompt_ids.len() + max_new;
        if total > c.max_seq {
            return Err(format!(
                "请求长度 {} 超过模型上限 {}",
                total, c.max_seq
            ));
        }

        let mut cache = KvCache::new(c.n_layers, c.max_seq, c.dim);
        let mut sampler = Sampler::new(seed);
        let mut generated: Vec<u32> = Vec::new();
        let mut logits = Vec::new();

        // 预填充：逐个 prompt token 前向，只保留最后一个的 logits。
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            logits = self.forward_token(tid, pos, &mut cache)?;
        }

        // 解码：按采样策略依次产出新 token。
        let mut all_ids = prompt_ids.clone();
        for _ in 0..max_new {
            let next = sampler.sample(&logits, sampling, &all_ids)?;
            all_ids.push(next);
            generated.push(next);
            let pos = all_ids.len() - 1;
            logits = self.forward_token(next, pos, &mut cache)?;
        }

        let text = self.tok.decode(&generated);
        Ok(Generation {
            token_ids: generated,
            text,
            tokens_processed: all_ids.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tuning::SamplingConfig;

    #[test]
    fn builtin_model_generates_real_tokens() {
        let m = Model::builtin().unwrap();
        let cfg = SamplingConfig {
            temperature: 0.0,
            ..Default::default()
        };
        let prompt_tokens = m.tokenizer().encode("hello").unwrap().len();
        let out = m.generate("hello", 4, &cfg, 1).unwrap();
        assert_eq!(out.token_ids.len(), 4);
        assert_eq!(out.tokens_processed, prompt_tokens + 4);
        assert!(!out.text.is_empty());
    }

    #[test]
    fn greedy_is_deterministic() {
        let m = Model::builtin().unwrap();
        let cfg = SamplingConfig {
            temperature: 0.0,
            ..Default::default()
        };
        let a = m.generate("hi", 3, &cfg, 1).unwrap();
        let b = m.generate("hi", 3, &cfg, 1).unwrap();
        assert_eq!(a.token_ids, b.token_ids);
    }

    #[test]
    fn context_overflow_rejected() {
        let m = Model::builtin().unwrap();
        let cfg = SamplingConfig::default();
        let long = "x".repeat(200);
        assert!(m.generate(&long, 1, &cfg, 1).is_err());
    }

    #[test]
    fn logits_have_vocab_length() {
        let m = Model::builtin().unwrap();
        let mut cache = KvCache::new(m.config().n_layers, m.config().max_seq, m.config().dim);
        let logits = m.forward_token(0, 0, &mut cache).unwrap();
        assert_eq!(logits.len(), m.config().vocab_size);
        assert!(logits.iter().all(|v| v.is_finite()));
    }
}
