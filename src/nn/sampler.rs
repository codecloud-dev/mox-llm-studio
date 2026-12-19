//! 自研采样器 —— 零三方依赖。
//!
//! 把模型输出的 logits 按采样策略转成下一个 token id：
//!   - greedy（temperature=0）：取 argmax；
//!   - temperature：缩放 logits；
//!   - top-k：只保留概率最高的 k 个；
//!   - top-p（核采样）：只保留累计概率达到 p 的最小集合；
//!   - min-p：低于 max_prob × min_p 的剔除；
//!   - repeat penalty：对已生成 token 的 logit 降权。
//!
//! 随机源是可注入的小状态 PRNG，不依赖系统熵也不依赖 rand crate：
//! 同一 seed 永远得到同一序列，既方便测试复现，也方便端侧确定输出。

use crate::tuning::SamplingConfig;

/// 采样器（持有可复现的 PRNG 状态）。
#[derive(Debug, Clone)]
pub struct Sampler {
    state: u64,
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// xorshift64* 下一个 [0,1) 浮点。
    fn next_f32(&mut self) -> f32 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        let v = x.wrapping_mul(2685821657736338717) >> 40;
        (v as f32) / ((1u64 << 24) as f32)
    }

    /// 按配置与已生成 token 从 logits 采样一个 id。
    pub fn sample(
        &mut self,
        logits: &[f32],
        config: &SamplingConfig,
        previous: &[u32],
    ) -> Result<u32, String> {
        if logits.is_empty() {
            return Err("logits 为空，无法采样".into());
        }

        // 1. 重复惩罚：对出现过的 token 降 logit（>1 惩罚，<1 奖励）。
        let mut vals = logits.to_vec();
        if config.repeat_penalty != 1.0 {
            let mut seen: Vec<(u32, u32)> = Vec::new();
            for &t in previous {
                if let Some(e) = seen.iter_mut().find(|(id, _)| *id == t) {
                    e.1 += 1;
                } else {
                    seen.push((t, 1));
                }
            }
            for (id, count) in seen {
                if let Some(v) = vals.get_mut(id as usize) {
                    *v /= config.repeat_penalty.powi(count as i32);
                }
            }
        }

        // 2. greedy：temperature=0 直接取 argmax。
        if config.temperature <= 0.0 {
            return Ok(argmax(&vals) as u32);
        }

        // 3. temperature 缩放。
        let t = config.temperature.max(1e-6);
        for v in &mut vals {
            *v /= t;
        }

        // 4. top-k 过滤。
        if config.top_k > 0 && (config.top_k as usize) < vals.len() {
            let threshold = kth_largest(&vals, config.top_k as usize);
            for v in &mut vals {
                if *v < threshold {
                    *v = f32::NEG_INFINITY;
                }
            }
        }

        // 5. softmax → top-p / min-p 过滤。
        let mut probs = softmax_stable(&vals);
        let max_p = probs.iter().copied().fold(0.0f32, f32::max);
        if config.min_p > 0.0 {
            let floor = max_p * config.min_p;
            for p in &mut probs {
                if *p < floor {
                    *p = 0.0;
                }
            }
            renorm(&mut probs);
        }
        if config.top_p < 1.0 && config.top_p > 0.0 {
            let mut order: Vec<usize> = (0..probs.len()).collect();
            order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            let mut cum = 0.0;
            let mut keep = order.len();
            for (rank, &idx) in order.iter().enumerate() {
                cum += probs[idx];
                if cum >= config.top_p {
                    keep = rank + 1;
                    break;
                }
            }
            let mut mask = vec![false; probs.len()];
            for &idx in &order[..keep] {
                mask[idx] = true;
            }
            for (i, p) in probs.iter_mut().enumerate() {
                if !mask[i] {
                    *p = 0.0;
                }
            }
            renorm(&mut probs);
        }

        // 6. 按概率轮盘赌抽样。
        let r = self.next_f32();
        let mut cum = 0.0;
        for (i, &p) in probs.iter().enumerate() {
            cum += p;
            if r < cum {
                return Ok(i as u32);
            }
        }
        // 浮点误差兜底：返回最后一个非零概率项。
        Ok(probs
            .iter()
            .rposition(|&p| p > 0.0)
            .unwrap_or_else(|| argmax(logits)) as u32)
    }
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best
}

fn kth_largest(v: &[f32], k: usize) -> f32 {
    let mut sorted = v.to_vec();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
    sorted[k - 1]
}

fn softmax_stable(v: &[f32]) -> Vec<f32> {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return vec![0.0; v.len()];
    }
    let mut out = Vec::with_capacity(v.len());
    let mut sum = 0.0;
    for &x in v {
        let e = (x - max).exp();
        out.push(e);
        sum += e;
    }
    for p in &mut out {
        *p /= sum;
    }
    out
}

fn renorm(p: &mut [f32]) {
    let sum: f32 = p.iter().sum();
    if sum > 0.0 {
        for x in p {
            *x /= sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax() {
        let mut s = Sampler::new(1);
        let cfg = SamplingConfig {
            temperature: 0.0,
            ..Default::default()
        };
        let id = s.sample(&[0.1, 0.2, 5.0, 0.3], &cfg, &[]).unwrap();
        assert_eq!(id, 2);
    }

    #[test]
    fn top_k_excludes_low_logits() {
        let mut s = Sampler::new(7);
        let cfg = SamplingConfig {
            temperature: 1.0,
            top_k: 1,
            ..Default::default()
        };
        // top_k=1 等价于只留最大项。
        for _ in 0..20 {
            let id = s.sample(&[0.0, 100.0, 0.0], &cfg, &[]).unwrap();
            assert_eq!(id, 1);
        }
    }

    #[test]
    fn repeat_penalty_reduces_recent_token() {
        let mut s = Sampler::new(3);
        let cfg = SamplingConfig {
            temperature: 0.0,
            repeat_penalty: 2.0,
            ..Default::default()
        };
        // token 0 原始 logit 略高，但被惩罚两次后应低于 token 1。
        let id = s.sample(&[1.0, 0.8], &cfg, &[0, 0]).unwrap();
        assert_eq!(id, 1);
    }

    #[test]
    fn deterministic_with_same_seed() {
        let cfg = SamplingConfig::default();
        let logits = [0.3, 0.5, 0.1, 0.9, 0.2];
        let mut a = Sampler::new(123);
        let mut b = Sampler::new(123);
        for _ in 0..30 {
            assert_eq!(
                a.sample(&logits, &cfg, &[]).unwrap(),
                b.sample(&logits, &cfg, &[]).unwrap()
            );
        }
    }

    #[test]
    fn distribution_respects_weights() {
        // 高概率 token 应被更频繁抽中（统计性断言，给足样本与宽松阈值）。
        let mut s = Sampler::new(99);
        let cfg = SamplingConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            ..Default::default()
        };
        let mut count0 = 0;
        for _ in 0..2000 {
            if s.sample(&[2.0, 0.0], &cfg, &[]).unwrap() == 0 {
                count0 += 1;
            }
        }
        assert!(count0 > 1500, "高概率项应占多数，实际 {}", count0);
    }
}
