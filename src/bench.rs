//! 性能基准（0.4.0）—— 真实跑多设备/量化配置，输出可信对比数据。
//!
//! 每个用例用同一内置微模型、同一 prompt、同一 max_new、同一种子，
//! 构造不同 `EngineConfig` 的 `NativeEngine`，跑 `generate` 并读取真实统计。
//! 不做任何 mock；耗时用 `std::time::Instant`，吞吐来自 `ComputeStats`。

use std::time::Instant;

use crate::compute::device::{Device, GpuApi};
use crate::compute::quant::QuantKind;
use crate::compute::scheduler::SplitPolicy;
use crate::compute::ComputeStats;
use crate::engine_core::{EngineConfig, NativeEngine};
use crate::nn::tokenizer::Tokenizer;
use crate::nn::weights::Weights;

/// 单个基准用例结果。
#[derive(Debug, Clone, PartialEq)]
pub struct BenchResult {
    pub label: String,
    pub device: String,
    pub quant: String,
    pub wall_ms: u128,
    pub tokens: usize,
    pub tok_per_sec: f64,
    pub stats: ComputeStats,
    pub ok: bool,
    pub note: String,
}

/// 基准输入参数。
#[derive(Debug, Clone, PartialEq)]
pub struct BenchInput {
    pub prompt: String,
    pub max_new: usize,
    pub seed: u64,
    pub threads: usize,
    pub gpu_warps: usize,
}

impl Default for BenchInput {
    fn default() -> Self {
        Self {
            prompt: "hello".into(),
            max_new: 16,
            seed: 42,
            threads: 0,
            gpu_warps: 0,
        }
    }
}

/// 跑单个配置。
fn run_case(label: &str, cfg: EngineConfig, input: &BenchInput) -> BenchResult {
    let weights = Weights::builtin_tiny();
    let tok = Tokenizer::builtin();
    let engine = match NativeEngine::with_config(weights, tok, "bench-tiny".into(), cfg.clone()) {
        Ok(e) => e,
        Err(e) => {
            return BenchResult {
                label: label.into(),
                device: cfg.device.display_name(),
                quant: cfg.quant.as_str().into(),
                wall_ms: 0,
                tokens: 0,
                tok_per_sec: 0.0,
                stats: ComputeStats::default(),
                ok: false,
                note: format!("构造失败：{}", e),
            }
        }
    };
    let device = engine.info().device.clone();
    let quant = engine.info().quant.clone();
    engine.reset_stats();
    let t = Instant::now();
    let out = engine.generate(&input.prompt, input.max_new, input.seed);
    let wall = t.elapsed();
    let stats = engine.stats();
    match out {
        Ok(gen) => {
            let ms = wall.as_millis().max(1);
            let tps = gen.token_ids.len() as f64 / (ms as f64 / 1000.0);
            BenchResult {
                label: label.into(),
                device,
                quant,
                wall_ms: ms,
                tokens: gen.token_ids.len(),
                tok_per_sec: tps,
                stats,
                ok: true,
                note: String::new(),
            }
        }
        Err(e) => BenchResult {
            label: label.into(),
            device,
            quant,
            wall_ms: wall.as_millis(),
            tokens: 0,
            tok_per_sec: 0.0,
            stats,
            ok: false,
            note: format!("生成失败：{}", e),
        },
    }
}

/// 标准基准矩阵：CPU(f32) / CPU(q8) / CPU(q4) / GPU软件(f32) / 异构(f32) / 异构(q8)。
pub fn run_standard(input: &BenchInput) -> Vec<BenchResult> {
    let base = |device, quant, split| EngineConfig {
        device,
        quant,
        threads: input.threads,
        gpu_warps: input.gpu_warps,
        split,
    };
    vec![
        run_case(
            "CPU 多线程 f32",
            base(Device::Cpu, QuantKind::F32, SplitPolicy::First),
            input,
        ),
        run_case(
            "CPU 多线程 q8",
            base(Device::Cpu, QuantKind::Q8, SplitPolicy::First),
            input,
        ),
        run_case(
            "CPU 多线程 q4",
            base(Device::Cpu, QuantKind::Q4, SplitPolicy::First),
            input,
        ),
        run_case(
            "GPU 软件 SIMT f32",
            base(Device::Gpu(GpuApi::Cuda), QuantKind::F32, SplitPolicy::First),
            input,
        ),
        run_case(
            "CPU+GPU 异构 f32",
            base(
                Device::Hybrid {
                    api: GpuApi::Cuda,
                    gpu_layers: 1,
                },
                QuantKind::F32,
                SplitPolicy::First,
            ),
            input,
        ),
        run_case(
            "CPU+GPU 异构 q8",
            base(
                Device::Hybrid {
                    api: GpuApi::Cuda,
                    gpu_layers: 1,
                },
                QuantKind::Q8,
                SplitPolicy::First,
            ),
            input,
        ),
    ]
}

/// 人类可读的基准报告。
pub fn format_report(results: &[BenchResult]) -> String {
    let mut s = String::from(
        "moxllm 性能基准（真实推理，非 mock；内置微模型，样本仅供参考）\n\n\
         用例                      设备/量化                    耗时      吞吐        算子统计\n\
         ─────────────────────────────────────────────────────────────────────────────────────\n",
    );
    for r in results {
        if !r.ok {
            s.push_str(&format!("{:<26} {:<28} 失败：{}\n", r.label, r.device, r.note));
            continue;
        }
        let split = if r.stats.gpu_matvec_calls > 0 && r.stats.cpu_matvec_calls > 0 {
            format!("GPU{} CPU{}", r.stats.gpu_matvec_calls, r.stats.cpu_matvec_calls)
        } else if r.stats.gpu_matvec_calls > 0 {
            format!("GPU{}", r.stats.gpu_matvec_calls)
        } else {
            format!("CPU{}", r.stats.cpu_matvec_calls)
        };
        s.push_str(&format!(
            "{:<26} {:<28} {:>6}ms {:>9.1} t/s  matvec[{}] 线程{}\n",
            r.label,
            format!("{} / {}", r.device, r.quant),
            r.wall_ms,
            r.tok_per_sec,
            split,
            r.stats.lanes,
        ));
    }
    s.push_str("\n注：软件 SIMT 路径用多线程模拟 GPU 并行语义，统计归入 GPU；\n");
    s.push_str("    真机 CUDA/Vulkan/WebGPU 后端需启用对应 feature，接口与此一致。\n");
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_all_cases_run() {
        let input = BenchInput {
            max_new: 2,
            ..Default::default()
        };
        let results = run_standard(&input);
        assert_eq!(results.len(), 6);
        assert!(results.iter().all(|r| r.ok), "所有基准用例应成功");
        assert!(results.iter().all(|r| r.tokens == 2));
        // 异构用例两条路径都应跑到。
        let hybrid = results.iter().find(|r| r.label.contains("异构 f32")).unwrap();
        assert!(hybrid.stats.gpu_matvec_calls > 0 && hybrid.stats.cpu_matvec_calls > 0);
    }

    #[test]
    fn report_contains_all_labels() {
        let input = BenchInput { max_new: 1, ..Default::default() };
        let report = format_report(&run_standard(&input));
        assert!(report.contains("CPU 多线程 f32"));
        assert!(report.contains("CPU+GPU 异构 q8"));
        assert!(report.contains("t/s"));
    }
}
