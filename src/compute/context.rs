//! 模型级计算上下文 —— 把后端、量化权重与统计绑定在一起，供前向调用。
//!
//! `Model` 持有可选的 `ComputeContext`：
//!   - 无上下文（兼容旧行为）：张量直接走 `Tensor::matvec` 单路径；
//!   - 有上下文：所有 matvec 经 `ComputeBackend` 分派（CPU/GPU/异构），
//!     量化级别非 f32 时改用量化权重，统计真实累加。

use std::collections::BTreeMap;
use std::sync::Mutex;

use super::backend::{build_backend, ComputeBackend, ComputeStats};
use super::device::Device;
use super::quant::{QuantKind, QuantizedTensor};
use super::scheduler::SplitPolicy;
use crate::nn::weights::Weights;

/// 模型级计算上下文。
pub struct ComputeContext {
    pub backend: Box<dyn ComputeBackend>,
    pub device: Device,
    pub quant: QuantKind,
    /// 量化权重表（仅 rows>1 的矩阵参与量化）。
    pub qw: BTreeMap<String, QuantizedTensor>,
    stats: Mutex<ComputeStats>,
}

impl ComputeContext {
    /// 根据设备/量化配置构造上下文，并预量化权重矩阵。
    pub fn new(
        device: &Device,
        weights: &Weights,
        quant: QuantKind,
        threads: usize,
        gpu_warps: usize,
        split: SplitPolicy,
    ) -> Result<Self, String> {
        let backend = build_backend(device, weights.config.n_layers, threads, gpu_warps, split);
        let mut qw = BTreeMap::new();
        if quant != QuantKind::F32 {
            for (name, t) in &weights.tensors {
                if t.rows > 1 {
                    qw.insert(name.clone(), QuantizedTensor::quantize(t, quant)?);
                }
            }
        }
        Ok(Self {
            backend,
            device: device.clone(),
            quant,
            qw,
            stats: Mutex::new(ComputeStats::default()),
        })
    }

    /// 取量化权重（若存在）。
    pub fn quantized(&self, name: &str) -> Option<&QuantizedTensor> {
        self.qw.get(name)
    }

    /// 累加一次 matvec 的统计。
    pub fn record_matvec(
        &self,
        w: &crate::nn::tensor::Tensor,
        v: &[f32],
        layer: usize,
        qw: Option<&QuantizedTensor>,
    ) -> Result<Vec<f32>, String> {
        let mut guard = self
            .stats
            .lock()
            .map_err(|_| "计算统计锁被毒化".to_string())?;
        self.backend.matvec(w, v, layer, qw, &mut guard)
    }

    /// 统计快照。
    pub fn stats_snapshot(&self) -> ComputeStats {
        self.stats
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// 清空统计。
    pub fn reset_stats(&self) {
        if let Ok(mut g) = self.stats.lock() {
            g.reset();
        }
    }

    /// 后端展示名。
    pub fn backend_name(&self) -> String {
        self.backend.name()
    }

    pub fn layer_plan(&self) -> Option<&super::scheduler::LayerPlan> {
        self.backend.layer_plan()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_builds_and_quantizes() {
        let w = Weights::builtin_tiny();
        let ctx = ComputeContext::new(
            &Device::Cpu,
            &w,
            QuantKind::Q8,
            2,
            2,
            SplitPolicy::First,
        )
        .unwrap();
        assert!(!ctx.qw.is_empty());
        assert!(ctx.quantized("layer0.wq").is_some());
        assert!(ctx.quantized("layer0.attn_norm").is_none()); // 1 行，不量化
    }

    #[test]
    fn context_records_stats() {
        let w = Weights::builtin_tiny();
        let ctx = ComputeContext::new(
            &Device::Cpu,
            &w,
            QuantKind::F32,
            2,
            2,
            SplitPolicy::First,
        )
        .unwrap();
        let t = w.get("layer0.wq").unwrap();
        let _ = ctx.record_matvec(t, &vec![0.0; t.cols], 0, None).unwrap();
        let s = ctx.stats_snapshot();
        assert_eq!(s.cpu_matvec_calls, 1);
        assert!(s.mac_ops > 0);
        ctx.reset_stats();
        assert_eq!(ctx.stats_snapshot().cpu_matvec_calls, 0);
    }

    #[test]
    fn hybrid_context_has_plan() {
        let w = Weights::builtin_tiny();
        let ctx = ComputeContext::new(
            &Device::Hybrid { api: super::super::device::GpuApi::Cuda, gpu_layers: 1 },
            &w,
            QuantKind::F32,
            2,
            2,
            SplitPolicy::First,
        )
        .unwrap();
        assert!(ctx.layer_plan().is_some());
        assert_eq!(ctx.layer_plan().unwrap().gpu_count, 1);
    }
}
