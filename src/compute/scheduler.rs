//! 异构层调度 —— 决定哪些 Transformer 层跑在 GPU、哪些跑在 CPU。
//!
//! 参考 llama.cpp 的 `--n-gpu-layers` 层切分思想，自研实现多种切分策略：
//!   - `first`：前 N 层 GPU（显存优先放前层，常见于显存受限场景）；
//!   - `last`：后 N 层 GPU（末层 logits 计算量大，放 GPU 收益高）；
//!   - `interleave`：奇偶交替（均衡两类设备负载）；
//!   - `even`：均匀间隔（按步长铺开，避免连续层集中）。
//!
//! 切分计划是纯数据，零依赖、可单测；真正执行由 `backend::HybridBackend` 消费。

use std::fmt;

/// GPU 层切分策略。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SplitPolicy {
    #[default]
    First,
    Last,
    Interleave,
    Even,
}

impl SplitPolicy {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "first" | "front" | "head" => Ok(Self::First),
            "last" | "back" | "tail" => Ok(Self::Last),
            "interleave" | "alternate" => Ok(Self::Interleave),
            "even" | "spread" => Ok(Self::Even),
            _ => Err(format!(
                "未知切分策略 '{}'，可用：first / last / interleave / even",
                s
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::First => "first",
            Self::Last => "last",
            Self::Interleave => "interleave",
            Self::Even => "even",
        }
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::First => "前 N 层",
            Self::Last => "后 N 层",
            Self::Interleave => "奇偶交替",
            Self::Even => "均匀间隔",
        }
    }
}

impl fmt::Display for SplitPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.display_name())
    }
}

/// 层分配计划。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPlan {
    pub total: usize,
    pub gpu_count: usize,
    pub policy: SplitPolicy,
    /// 在 GPU 执行的层索引（升序）。
    pub gpu: Vec<usize>,
    /// 在 CPU 执行的层索引（升序）。
    pub cpu: Vec<usize>,
}

impl LayerPlan {
    /// 构造切分计划。`gpu_count` 会被裁剪到 `[0, total]`。
    pub fn new(total: usize, gpu_count: usize, policy: SplitPolicy) -> Self {
        let gpu_count = gpu_count.min(total);
        let gpu: Vec<usize> = match policy {
            SplitPolicy::First => (0..gpu_count).collect(),
            SplitPolicy::Last => (total - gpu_count..total).collect(),
            SplitPolicy::Interleave => (0..total)
                .filter(|i| i % 2 == 0)
                .take(gpu_count)
                .collect(),
            SplitPolicy::Even => {
                if gpu_count == 0 {
                    Vec::new()
                } else if gpu_count == total {
                    (0..total).collect()
                } else {
                    // 按步长均匀铺开：第 k 个 GPU 层落在 round(k*total/gpu_count)。
                    (0..gpu_count)
                        .map(|k| ((k * total) / gpu_count).min(total.saturating_sub(1)))
                        .collect()
                }
            }
        };
        let cpu: Vec<usize> = (0..total).filter(|i| !gpu.contains(i)).collect();
        Self {
            total,
            gpu_count,
            policy,
            gpu,
            cpu,
        }
    }

    /// 该层是否在 GPU 执行。
    pub fn is_gpu(&self, layer: usize) -> bool {
        self.gpu.binary_search(&layer).is_ok()
    }

    /// 是否在 CPU 执行。
    pub fn is_cpu(&self, layer: usize) -> bool {
        !self.is_gpu(layer)
    }

    /// 人类可读摘要。
    pub fn describe(&self) -> String {
        format!(
            "{} 层：GPU {} 层（{}）=[{}]，CPU {} 层=[{}]",
            self.total,
            self.gpu_count,
            self.policy,
            self.gpu
                .iter()
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join(","),
            self.cpu.len(),
            self.cpu
                .iter()
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_policy() {
        let p = LayerPlan::new(8, 3, SplitPolicy::First);
        assert_eq!(p.gpu, vec![0, 1, 2]);
        assert_eq!(p.cpu, vec![3, 4, 5, 6, 7]);
        assert!(p.is_gpu(0));
        assert!(p.is_cpu(7));
    }

    #[test]
    fn last_and_interleave() {
        let last = LayerPlan::new(8, 2, SplitPolicy::Last);
        assert_eq!(last.gpu, vec![6, 7]);
        let inter = LayerPlan::new(8, 3, SplitPolicy::Interleave);
        assert_eq!(inter.gpu, vec![0, 2, 4]);
    }

    #[test]
    fn even_policy_spreads() {
        let e = LayerPlan::new(10, 3, SplitPolicy::Even);
        assert_eq!(e.gpu.len(), 3);
        // 均匀铺开，不应全部集中在开头。
        assert!(e.gpu[2] > e.gpu[0]);
    }

    #[test]
    fn clamp_and_full() {
        let over = LayerPlan::new(4, 99, SplitPolicy::First);
        assert_eq!(over.gpu_count, 4);
        assert!(over.cpu.is_empty());
        let zero = LayerPlan::new(4, 0, SplitPolicy::First);
        assert!(zero.gpu.is_empty());
        assert_eq!(zero.cpu.len(), 4);
    }

    #[test]
    fn parse_policy() {
        assert_eq!(SplitPolicy::parse("front").unwrap(), SplitPolicy::First);
        assert_eq!(SplitPolicy::parse("tail").unwrap(), SplitPolicy::Last);
        assert_eq!(SplitPolicy::parse("even").unwrap(), SplitPolicy::Even);
        assert!(SplitPolicy::parse("random").is_err());
    }
}
