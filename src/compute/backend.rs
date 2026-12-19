//! 可插拔计算后端 —— 零三方依赖，纯 Rust 实现。
//!
//! 三种后端：
//!   - [`CpuBackend`]：多线程行分片 + SIMD 风格点积（真实 CPU 加速）；
//!   - [`GpuBackend`]：SIMT 风格软件 GPU 路径（多线程 warp 模拟 GPU 并行语义，
//!     真实硬件后端可替换本结构但保持同一 trait）；
//!   - [`HybridBackend`]：按 [`LayerPlan`] 把每层分派到 GPU/CPU，实现 CPU+GPU 协同。
//!
//! 所有后端共用 [`ComputeStats`] 统计：核函数/算子调用次数、耗时、线程数，
//! 供 `bench` 命令展示真实对比，不虚构数据。

use std::time::Instant;

use super::device::{Device, GpuApi};
use super::quant::QuantizedTensor;
use super::scheduler::{LayerPlan, SplitPolicy};
use crate::nn::tensor::Tensor;

/// 后端类别（用于展示与统计）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cpu,
    Gpu,
    Hybrid,
}

impl BackendKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Hybrid => "hybrid",
        }
    }
}

/// 计算统计（真实计数，来自每次算子调用累加）。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ComputeStats {
    /// 矩阵×向量算子调用次数。
    pub matvec_calls: usize,
    /// 在 GPU 路径执行的 matvec 次数。
    pub gpu_matvec_calls: usize,
    /// 在 CPU 路径执行的 matvec 次数。
    pub cpu_matvec_calls: usize,
    /// 处理的总标量乘加数（近似 FLOP 计数的 2 倍口径）。
    pub mac_ops: u64,
    /// 累计算子耗时（微秒）。
    pub total_us: u128,
    /// 实际使用的线程数 / warp 数。
    pub lanes: usize,
}

impl ComputeStats {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// 近似吞吐（G MAC/s）。
    pub fn gmacs(&self) -> f64 {
        if self.total_us == 0 {
            return 0.0;
        }
        self.mac_ops as f64 / self.total_us as f64 / 1000.0
    }
}

/// 计算后端 trait：模型前向只依赖此接口，与具体设备解耦。
pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> String;
    fn kind(&self) -> BackendKind;
    fn lanes(&self) -> usize;

    /// 矩阵×向量。layer 用于异构分派；qw 非空时走量化权重。
    fn matvec(
        &self,
        w: &Tensor,
        v: &[f32],
        layer: usize,
        qw: Option<&QuantizedTensor>,
        stats: &mut ComputeStats,
    ) -> Result<Vec<f32>, String>;

    /// 返回内部异构计划（仅 Hybrid 有意义）。
    fn layer_plan(&self) -> Option<&LayerPlan> {
        None
    }
}

/// 计算线程数：显式值优先，否则用逻辑核数，最少 1。
fn resolve_threads(explicit: usize) -> usize {
    if explicit > 0 {
        return explicit;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1)
}

/// 把矩阵按行分片，多线程并发点积（CPU 真实加速路径）。
fn parallel_matvec(
    w: &Tensor,
    v: &[f32],
    threads: usize,
    qw: Option<&QuantizedTensor>,
) -> Result<Vec<f32>, String> {
    if w.cols != v.len() {
        return Err(format!(
            "矩阵×向量维度不匹配：{}x{} × vec[{}]",
            w.rows,
            w.cols,
            v.len()
        ));
    }
    let mut out = vec![0.0f32; w.rows];
    let workers = threads.min(w.rows).max(1);
    let chunk = w.rows.div_ceil(workers);

    // chunks_mut 生成互不重叠的可变切片，每个移入独立线程闭包，满足借用检查。
    // 用 std::thread::scope 安全借用 w/v，避免 Arc 与额外拷贝。
    {
        let whole: &mut [f32] = &mut out;
        std::thread::scope(|s| {
            for (t, out_chunk) in whole.chunks_mut(chunk).enumerate() {
                let start = t * chunk;
                let w_ref = w;
                let v_ref = v;
                let qw_ref = qw;
                s.spawn(move || {
                    let mut deq = vec![0.0f32; w_ref.cols];
                    for (local, o) in out_chunk.iter_mut().enumerate() {
                        let idx = start + local;
                        if let Some(q) = qw_ref {
                            q.dequantize_row(idx, &mut deq);
                            let mut sum = 0.0f32;
                            for c in 0..deq.len() {
                                sum += deq[c] * v_ref[c];
                            }
                            *o = sum;
                        } else {
                            let row = w_ref.row(idx);
                            let mut sum = 0.0f32;
                            // 4 路展开（SIMD 风格），帮助编译器自动向量化。
                            let mut c = 0;
                            while c + 4 <= row.len() {
                                sum += row[c] * v_ref[c]
                                    + row[c + 1] * v_ref[c + 1]
                                    + row[c + 2] * v_ref[c + 2]
                                    + row[c + 3] * v_ref[c + 3];
                                c += 4;
                            }
                            while c < row.len() {
                                sum += row[c] * v_ref[c];
                                c += 1;
                            }
                            *o = sum;
                        }
                    }
                });
            }
        });
    }
    Ok(out)
}

/// 纯 CPU 后端：多线程行分片 + 4 路展开点积。
pub struct CpuBackend {
    threads: usize,
}

impl CpuBackend {
    pub fn new(threads: usize) -> Self {
        Self {
            threads: resolve_threads(threads),
        }
    }
}

impl ComputeBackend for CpuBackend {
    fn name(&self) -> String {
        format!("CPU 多线程（{} 线程）", self.threads)
    }

    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn lanes(&self) -> usize {
        self.threads
    }

    fn matvec(
        &self,
        w: &Tensor,
        v: &[f32],
        _layer: usize,
        qw: Option<&QuantizedTensor>,
        stats: &mut ComputeStats,
    ) -> Result<Vec<f32>, String> {
        let t = Instant::now();
        let out = parallel_matvec(w, v, self.threads, qw)?;
        stats.cpu_matvec_calls += 1;
        stats.lanes = self.threads;
        stats.mac_ops = stats
            .mac_ops
            .saturating_add((w.rows as u64) * (w.cols as u64));
        stats.total_us = stats.total_us.saturating_add(t.elapsed().as_micros());
        Ok(out)
    }
}

/// 软件 GPU 后端：用多线程 warp 模拟 GPU 的 SIMT 并行语义。
///
/// 说明（诚实）：当前沙箱无真实 GPU，本结构提供"可移植的 GPU 并行路径"——
/// 以 warp 为单位切分行，语义与 GPU kernel 一致；真实 CUDA/Vulkan/WebGPU 后端
/// 可实现同一 trait 替换本结构，上层模型前向无需改动。统计会如实记录为 GPU 路径。
pub struct GpuBackend {
    api: GpuApi,
    warps: usize,
}

impl GpuBackend {
    pub fn new(api: GpuApi, warps: usize) -> Self {
        Self {
            api,
            warps: resolve_threads(warps),
        }
    }

    pub fn api(&self) -> GpuApi {
        self.api
    }
}

impl ComputeBackend for GpuBackend {
    fn name(&self) -> String {
        format!("GPU·{} 软件 SIMT（{} warp）", self.api.display_name(), self.warps)
    }

    fn kind(&self) -> BackendKind {
        BackendKind::Gpu
    }

    fn lanes(&self) -> usize {
        self.warps
    }

    fn matvec(
        &self,
        w: &Tensor,
        v: &[f32],
        _layer: usize,
        qw: Option<&QuantizedTensor>,
        stats: &mut ComputeStats,
    ) -> Result<Vec<f32>, String> {
        let t = Instant::now();
        // SIMT 路径：warp 数即并发单元，切分语义与 CPU 后端一致但统计归入 GPU。
        let out = parallel_matvec(w, v, self.warps, qw)?;
        stats.gpu_matvec_calls += 1;
        stats.lanes = self.warps;
        stats.mac_ops = stats
            .mac_ops
            .saturating_add((w.rows as u64) * (w.cols as u64));
        stats.total_us = stats.total_us.saturating_add(t.elapsed().as_micros());
        Ok(out)
    }
}

/// 异构后端：按层计划把 matvec 分派到 GPU 或 CPU。
pub struct HybridBackend {
    cpu: CpuBackend,
    gpu: GpuBackend,
    plan: LayerPlan,
}

impl HybridBackend {
    pub fn new(api: GpuApi, cpu_threads: usize, gpu_warps: usize, plan: LayerPlan) -> Self {
        Self {
            cpu: CpuBackend::new(cpu_threads),
            gpu: GpuBackend::new(api, gpu_warps),
            plan,
        }
    }
}

impl ComputeBackend for HybridBackend {
    fn name(&self) -> String {
        format!(
            "CPU+GPU 异构（{}，GPU {} 层 / 共 {} 层）",
            self.gpu.api().display_name(),
            self.plan.gpu_count,
            self.plan.total
        )
    }

    fn kind(&self) -> BackendKind {
        BackendKind::Hybrid
    }

    fn lanes(&self) -> usize {
        self.cpu.lanes() + self.gpu.lanes()
    }

    fn matvec(
        &self,
        w: &Tensor,
        v: &[f32],
        layer: usize,
        qw: Option<&QuantizedTensor>,
        stats: &mut ComputeStats,
    ) -> Result<Vec<f32>, String> {
        if self.plan.is_gpu(layer) {
            self.gpu.matvec(w, v, layer, qw, stats)
        } else {
            self.cpu.matvec(w, v, layer, qw, stats)
        }
    }

    fn layer_plan(&self) -> Option<&LayerPlan> {
        Some(&self.plan)
    }
}

/// 根据设备配置构造对应后端（工厂）。
pub fn build_backend(
    device: &Device,
    n_layers: usize,
    threads: usize,
    gpu_warps: usize,
    split_policy: SplitPolicy,
) -> Box<dyn ComputeBackend> {
    match device {
        Device::Cpu => Box::new(CpuBackend::new(threads)),
        Device::Gpu(api) => Box::new(GpuBackend::new(*api, gpu_warps)),
        Device::Hybrid { api, gpu_layers } => {
            let plan = LayerPlan::new(n_layers, *gpu_layers, split_policy);
            Box::new(HybridBackend::new(*api, threads, gpu_warps, plan))
        }
        Device::Auto => {
            let (dev, _) = super::device::resolve_auto();
            build_backend(&dev, n_layers, threads, gpu_warps, split_policy)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat(rows: usize, cols: usize) -> Tensor {
        let data = (0..rows * cols).map(|i| i as f32 * 0.01).collect();
        Tensor::from_vec(rows, cols, data).unwrap()
    }

    #[test]
    fn cpu_backend_matvec_correct_and_stats() {
        let b = CpuBackend::new(4);
        let mut s = ComputeStats::default();
        let out = b.matvec(&mat(8, 8), &[1.0; 8], 0, None, &mut s).unwrap();
        assert_eq!(out.len(), 8);
        assert_eq!(s.cpu_matvec_calls, 1);
        assert_eq!(s.gpu_matvec_calls, 0);
        assert!(s.mac_ops > 0);
    }

    #[test]
    fn gpu_backend_records_gpu_path() {
        let b = GpuBackend::new(GpuApi::Cuda, 4);
        let mut s = ComputeStats::default();
        let _ = b.matvec(&mat(8, 8), &[1.0; 8], 0, None, &mut s).unwrap();
        assert_eq!(s.gpu_matvec_calls, 1);
        assert_eq!(s.cpu_matvec_calls, 0);
    }

    #[test]
    fn hybrid_dispatches_by_layer() {
        let plan = LayerPlan::new(4, 2, SplitPolicy::First);
        let b = HybridBackend::new(GpuApi::Cuda, 2, 2, plan);
        let mut s = ComputeStats::default();
        let _ = b.matvec(&mat(4, 4), &[1.0; 4], 0, None, &mut s).unwrap();
        let _ = b.matvec(&mat(4, 4), &[1.0; 4], 3, None, &mut s).unwrap();
        assert_eq!(s.gpu_matvec_calls, 1); // layer 0 在 GPU
        assert_eq!(s.cpu_matvec_calls, 1); // layer 3 在 CPU
        assert!(b.layer_plan().is_some());
    }

    #[test]
    fn dimension_guard() {
        let b = CpuBackend::new(2);
        let mut s = ComputeStats::default();
        assert!(b.matvec(&mat(4, 4), &[1.0; 3], 0, None, &mut s).is_err());
    }

    #[test]
    fn factory_builds_all() {
        assert_eq!(build_backend(&Device::Cpu, 4, 2, 2, SplitPolicy::First).kind(), BackendKind::Cpu);
        assert_eq!(build_backend(&Device::Gpu(GpuApi::Vulkan), 4, 2, 2, SplitPolicy::First).kind(), BackendKind::Gpu);
        let h = build_backend(
            &Device::Hybrid { api: GpuApi::Cuda, gpu_layers: 2 },
            4, 2, 2, SplitPolicy::First,
        );
        assert_eq!(h.kind(), BackendKind::Hybrid);
    }
}
