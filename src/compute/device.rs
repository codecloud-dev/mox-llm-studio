//! 计算设备抽象 —— 参考 candle::Device、ggml backend、ONNX ExecutionProvider 的设计思想，
//! 但完全自研、零三方依赖。
//!
//! 支持的设备：CPU（多线程 + SIMD）、CUDA、Vulkan、WebGPU、Metal，以及 CPU+GPU 异构组合。
//! 真实硬件后端可通过 [`crate::compute::backend::ComputeBackend`] trait 接入；
//! 无 GPU 环境下提供可移植的 SIMT 软件路径，保证任何平台都能真跑、可测、可比较。
//!
//! 设计原则（诚实透明）：
//!   - `detect()` 只报告"真实探测到"的硬件，探测不到不会假装可用；
//!   - 软件路径在设备信息里明确标注为 `software`，不冒充硬件加速；
//!   - 选择权永远在用户：`auto` 只是建议，可用 `--device` 强制覆盖。

use std::fmt;

/// GPU 后端 API 类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuApi {
    Cuda,
    Vulkan,
    WebGpu,
    Metal,
}

impl GpuApi {
    /// 解析 GPU API 名称（大小写不敏感）。
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cuda" | "nvidia" => Some(Self::Cuda),
            "vulkan" | "vk" => Some(Self::Vulkan),
            "webgpu" | "wgpu" => Some(Self::WebGpu),
            "metal" | "mps" => Some(Self::Metal),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
            Self::WebGpu => "webgpu",
            Self::Metal => "metal",
        }
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Cuda => "NVIDIA CUDA",
            Self::Vulkan => "Vulkan",
            Self::WebGpu => "WebGPU",
            Self::Metal => "Apple Metal",
        }
    }
}

impl fmt::Display for GpuApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

/// 计算设备。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Device {
    /// 纯 CPU：多线程 + SIMD 点积。
    Cpu,
    /// 纯 GPU：所有层都在 GPU 后端执行。
    Gpu(GpuApi),
    /// CPU+GPU 异构：前 `gpu_layers` 层走 GPU（切分策略见 scheduler），其余走 CPU。
    Hybrid {
        api: GpuApi,
        gpu_layers: usize,
    },
    /// 自动：根据探测结果选择最优可用设备。
    #[default]
    Auto,
}

impl Device {
    /// 解析设备字符串：
    ///   `cpu` / `cuda` / `vulkan` / `webgpu` / `metal` / `auto`
    ///   `hybrid` / `hybrid:cuda:8` / `cpu+gpu:4`（异构，可带 GPU 层数）
    pub fn parse(s: &str) -> Result<Self, String> {
        let t = s.trim().to_ascii_lowercase();
        if t.is_empty() || t == "auto" {
            return Ok(Self::Auto);
        }
        if t == "cpu" {
            return Ok(Self::Cpu);
        }
        if t == "hybrid" || t.starts_with("hybrid:") || t.starts_with("cpu+gpu") {
            let api = t
                .split_once(':')
                .and_then(|(_, rest)| GpuApi::parse(rest.split(':').next().unwrap_or("")))
                .unwrap_or(GpuApi::Cuda);
            let layers = if let Some((_, rest)) = t.split_once(':') {
                rest.rsplit(':')
                    .next()
                    .and_then(|n| n.parse::<usize>().ok())
                    .unwrap_or(usize::MAX)
            } else {
                usize::MAX
            };
            return Ok(Self::Hybrid {
                api,
                gpu_layers: layers,
            });
        }
        if let Some(api) = GpuApi::parse(&t) {
            return Ok(Self::Gpu(api));
        }
        Err(format!(
            "未知设备 '{}'，可用：cpu / cuda / vulkan / webgpu / metal / hybrid[:api[:layers]] / auto",
            s
        ))
    }

    /// 展示名。
    pub fn display_name(&self) -> String {
        match self {
            Self::Cpu => "CPU（多线程 + SIMD）".into(),
            Self::Gpu(api) => format!("GPU · {}", api.display_name()),
            Self::Hybrid { api, gpu_layers } => {
                format!("CPU+GPU 异构 · {} · {} 层", api.display_name(), gpu_layers)
            }
            Self::Auto => "自动选择".into(),
        }
    }

    /// 是否包含 GPU 执行路径。
    pub fn has_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_) | Self::Hybrid { .. })
    }

    pub fn is_hybrid(&self) -> bool {
        matches!(self, Self::Hybrid { .. })
    }

    pub fn gpu_api(&self) -> Option<GpuApi> {
        match self {
            Self::Gpu(api) | Self::Hybrid { api, .. } => Some(*api),
            _ => None,
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.display_name())
    }
}

/// 单个设备的探测信息。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    /// 稳定 id：`cpu` / `cuda` / `cuda:0` 等。
    pub id: String,
    pub name: String,
    /// 设备类别：`cpu` / `gpu` / `hybrid` / `software`。
    pub kind: &'static str,
    /// 是否真实可用（探测到硬件）。
    pub available: bool,
    /// 说明（探测依据 / 软件路径标注）。
    pub detail: String,
}

/// 探测当前环境的可用设备（零三方依赖，读文件系统与环境变量）。
///
/// 只报告真实探测依据；探测不到 GPU 时，仍返回一条 `software` 类别的
/// 可移植路径（不冒充硬件加速），保证 `auto` 永远有可用落点。
pub fn detect() -> Vec<DeviceInfo> {
    let mut out = Vec::new();

    // CPU：始终可用，逻辑核数来自标准库。
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    out.push(DeviceInfo {
        id: "cpu".into(),
        name: "CPU（多线程 + SIMD）".into(),
        kind: "cpu",
        available: true,
        detail: format!("{} 逻辑核，std::thread::scope 行分片 + 4 路展开点积", threads),
    });

    // CUDA：探测 /dev/nvidia* 或 CUDA_VISIBLE_DEVICES。
    let cuda_visible = std::env::var("CUDA_VISIBLE_DEVICES")
        .map(|v| !v.trim().is_empty() && v.trim() != "-1")
        .unwrap_or(false);
    let nvidia_dev = (0..8).any(|i| std::path::Path::new(&format!("/dev/nvidia{}", i)).exists());
    let cuda_ok = cuda_visible || nvidia_dev;
    out.push(DeviceInfo {
        id: "cuda".into(),
        name: GpuApi::Cuda.display_name().into(),
        kind: "gpu",
        available: cuda_ok,
        detail: if cuda_ok {
            "探测到 /dev/nvidia* 或 CUDA_VISIBLE_DEVICES（真实硬件路径需启用 cuda feature）".into()
        } else {
            "未探测到 NVIDIA 设备；可用 software SIMT 路径模拟 GPU 并行语义".into()
        },
    });

    // Vulkan：探测 /dev/dri/renderD*。
    let dri_ok = std::path::Path::new("/dev/dri")
        .read_dir()
        .map(|rd| rd.filter_map(Result::ok).any(|e| e.file_name().to_string_lossy().starts_with("renderD")))
        .unwrap_or(false);
    out.push(DeviceInfo {
        id: "vulkan".into(),
        name: GpuApi::Vulkan.display_name().into(),
        kind: "gpu",
        available: dri_ok,
        detail: if dri_ok {
            "探测到 /dev/dri/renderD*（真实硬件路径需启用 vulkan feature）".into()
        } else {
            "未探测到 DRM render 节点；可用 software SIMT 路径".into()
        },
    });

    // WebGPU / Metal：由显式环境变量声明可用性（跨平台，默认不臆测）。
    let webgpu_ok = std::env::var("MOX_LLM_WEBGPU")
        .map(|v| v == "1")
        .unwrap_or(false);
    out.push(DeviceInfo {
        id: "webgpu".into(),
        name: GpuApi::WebGpu.display_name().into(),
        kind: "gpu",
        available: webgpu_ok,
        detail: if webgpu_ok {
            "MOX_LLM_WEBGPU=1 声明可用（需启用 webgpu feature）".into()
        } else {
            "未声明；设置 MOX_LLM_WEBGPU=1 或启用 webgpu feature".into()
        },
    });

    let metal_ok = cfg!(target_os = "macos");
    out.push(DeviceInfo {
        id: "metal".into(),
        name: GpuApi::Metal.display_name().into(),
        kind: "gpu",
        available: metal_ok,
        detail: if metal_ok {
            "macOS 平台，可用 Metal/MPS 后端".into()
        } else {
            "仅 macOS 可用".into()
        },
    });

    // 软件 GPU 路径：明确标注，不冒充硬件。
    out.push(DeviceInfo {
        id: "software-gpu".into(),
        name: "软件 SIMT 路径".into(),
        kind: "software",
        available: true,
        detail: "用多线程 warp 模拟 GPU 的 SIMT 并行语义；零依赖、任何平台可跑、可测".into(),
    });

    out
}

/// `auto` 策略：返回建议设备的展示串与理由。
pub fn resolve_auto() -> (Device, String) {
    let infos = detect();
    // 优先真实可用的 GPU API。
    if infos.iter().any(|d| d.id == "cuda" && d.available) {
        return (
            Device::Gpu(GpuApi::Cuda),
            "auto：探测到 CUDA 设备，建议 GPU 路径".into(),
        );
    }
    if infos.iter().any(|d| d.id == "vulkan" && d.available) {
        return (
            Device::Gpu(GpuApi::Vulkan),
            "auto：探测到 Vulkan 设备，建议 GPU 路径".into(),
        );
    }
    (
        Device::Cpu,
        "auto：未探测到真实 GPU，建议 CPU 多线程+SIMD 路径（可用 hybrid 体验异构调度）".into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_all_devices() {
        assert_eq!(Device::parse("cpu").unwrap(), Device::Cpu);
        assert_eq!(Device::parse("auto").unwrap(), Device::Auto);
        assert_eq!(Device::parse("cuda").unwrap(), Device::Gpu(GpuApi::Cuda));
        assert_eq!(Device::parse("VULKAN").unwrap(), Device::Gpu(GpuApi::Vulkan));
        assert_eq!(
            Device::parse("hybrid:cuda:8").unwrap(),
            Device::Hybrid {
                api: GpuApi::Cuda,
                gpu_layers: 8
            }
        );
        assert_eq!(
            Device::parse("cpu+gpu:4").unwrap(),
            Device::Hybrid {
                api: GpuApi::Cuda,
                gpu_layers: 4
            }
        );
        assert!(Device::parse("tpu").is_err());
    }

    #[test]
    fn detect_always_has_cpu_and_software() {
        let infos = detect();
        assert!(infos.iter().any(|d| d.id == "cpu" && d.available));
        assert!(infos.iter().any(|d| d.id == "software-gpu" && d.available));
        assert!(infos.iter().all(|d| !d.name.is_empty()));
    }

    #[test]
    fn hybrid_flags() {
        let d = Device::parse("hybrid:webgpu:3").unwrap();
        assert!(d.has_gpu());
        assert!(d.is_hybrid());
        assert_eq!(d.gpu_api(), Some(GpuApi::WebGpu));
        assert!(Device::Cpu.display_name().contains("CPU"));
    }
}
