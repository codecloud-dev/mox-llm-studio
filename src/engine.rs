//! 推理引擎抽象层。
//!
//! mox-llm-studio 不绑定单一引擎：不同硬件/平台用不同引擎发挥各自特长——
//!  - llama.cpp：CPU / GGUF / 全平台， portable 底座，内置推测解码；
//!  - MLC LLM：WebGPU / Metal / Vulkan，浏览器与移动端，复用 moxwebgpu；
//!  - ONNX GenAI：Windows NPU / DirectML / Intel OpenVINO，系统加速。
//!
//! 本模块只定义**引擎能力描述与注册表**（纯数据 + 纯逻辑，零 IO），
//! 具体进程的启动/停止在 `server` 层按配置生成命令，GUI 与 CLI 共用同一份描述。

use std::fmt;

/// 引擎支持的后端（执行硬件路径）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Backend {
    /// 纯 CPU（llama.cpp 的 ggml 后端，全平台可跑）。
    Cpu,
    /// CUDA（NVIDIA）。
    Cuda,
    /// Vulkan（跨厂商 GPU）。
    Vulkan,
    /// Metal（Apple Silicon）。
    Metal,
    /// WebGPU（浏览器 / 跨平台，moxwebgpu 的战场）。
    WebGpu,
    /// DirectML（Windows GPU/NPU）。
    DirectMl,
    /// Intel NPU / OpenVINO。
    Npu,
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Backend::Cpu => "cpu",
            Backend::Cuda => "cuda",
            Backend::Vulkan => "vulkan",
            Backend::Metal => "metal",
            Backend::WebGpu => "webgpu",
            Backend::DirectMl => "directml",
            Backend::Npu => "npu",
        };
        f.write_str(s)
    }
}

/// 模型权重格式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelFormat {
    /// llama.cpp 的 GGUF 量化格式（Q4_K_M 等）。
    Gguf,
    /// ONNX 格式（ONNX GenAI / Foundry Local）。
    Onnx,
    /// MLC 编译产物（MLCEngine 的预编译模型库）。
    Mlc,
}

impl fmt::Display for ModelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            ModelFormat::Gguf => "gguf",
            ModelFormat::Onnx => "onnx",
            ModelFormat::Mlc => "mlc",
        };
        f.write_str(s)
    }
}

/// 推理时特调能力（均不改模型权重）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TuningCapability {
    /// 独立草稿模型推测解码。
    SpeculativeDraft,
    /// EAGLE-3 / DFlash 等特征级推测。
    SpeculativeEagle,
    /// n-gram 免草稿推测解码。
    SpeculativeNgram,
    /// prompt 缓存（RadixAttention / --cache-prompt）。
    PromptCache,
    /// token 级自适应采样（动态温度/top-k/top-p）。
    AdaptiveSampling,
    /// Flash Attention（降低 KV Cache 占用）。
    FlashAttention,
}

/// 一个引擎的静态能力描述。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineDescriptor {
    /// 稳定 id（配置里引用）。
    pub id: &'static str,
    /// 界面展示名。
    pub display_name: &'static str,
    /// 支持的后端。
    pub backends: &'static [Backend],
    /// 支持的模型格式。
    pub formats: &'static [ModelFormat],
    /// 支持的推理时特调能力。
    pub tuning: &'static [TuningCapability],
    /// 是否自带 OpenAI 兼容 HTTP server（可直接对接终端 AiProvider.Local）。
    pub openai_compatible_server: bool,
    /// 默认监听端口。
    pub default_port: u16,
}

impl EngineDescriptor {
    /// 是否支持某后端。
    pub fn supports_backend(&self, b: Backend) -> bool {
        self.backends.contains(&b)
    }

    /// 是否支持某特调能力。
    pub fn supports_tuning(&self, c: TuningCapability) -> bool {
        self.tuning.contains(&c)
    }

    /// 是否能加载某格式。
    pub fn supports_format(&self, f: ModelFormat) -> bool {
        self.formats.contains(&f)
    }
}

/// llama.cpp：portable 底座，CPU + 全 GPU 后端，GGUF，推测解码最全。
pub const LLAMA_CPP: EngineDescriptor = EngineDescriptor {
    id: "llama-cpp",
    display_name: "llama.cpp",
    backends: &[Backend::Cpu, Backend::Cuda, Backend::Vulkan, Backend::Metal],
    formats: &[ModelFormat::Gguf],
    tuning: &[
        TuningCapability::SpeculativeDraft,
        TuningCapability::SpeculativeEagle,
        TuningCapability::SpeculativeNgram,
        TuningCapability::PromptCache,
        TuningCapability::AdaptiveSampling,
        TuningCapability::FlashAttention,
    ],
    openai_compatible_server: true,
    default_port: 8080,
};

/// MLC LLM：TVM 编译，WebGPU/Vulkan/Metal，浏览器与移动端。
pub const MLC_LLM: EngineDescriptor = EngineDescriptor {
    id: "mlc-llm",
    display_name: "MLC LLM",
    backends: &[Backend::WebGpu, Backend::Vulkan, Backend::Metal],
    formats: &[ModelFormat::Mlc],
    tuning: &[
        TuningCapability::PromptCache,
        TuningCapability::AdaptiveSampling,
    ],
    openai_compatible_server: true,
    default_port: 8081,
};

/// ONNX Runtime GenAI：Windows NPU / DirectML / OpenVINO。
pub const ONNX_GENAI: EngineDescriptor = EngineDescriptor {
    id: "onnx-genai",
    display_name: "ONNX Runtime GenAI",
    backends: &[Backend::Cpu, Backend::DirectMl, Backend::Npu, Backend::Cuda],
    formats: &[ModelFormat::Onnx],
    tuning: &[
        TuningCapability::PromptCache,
        TuningCapability::AdaptiveSampling,
    ],
    openai_compatible_server: false,
    default_port: 8082,
};

/// 全部内置引擎（注册表）。GUI 引擎选择页直接遍历此表。
pub const ALL_ENGINES: &[EngineDescriptor] = &[LLAMA_CPP, MLC_LLM, ONNX_GENAI];

/// 按 id 查引擎。
pub fn by_id(id: &str) -> Option<&'static EngineDescriptor> {
    ALL_ENGINES.iter().find(|e| e.id == id)
}

/// 找出同时满足「格式 + 后端」要求的引擎（GUI 里做兼容性过滤）。
pub fn matching(format: ModelFormat, backend: Backend) -> Vec<&'static EngineDescriptor> {
    ALL_ENGINES
        .iter()
        .filter(|e| e.supports_format(format) && e.supports_backend(backend))
        .collect()
}

/// 找支持某特调能力的引擎。
pub fn with_tuning(c: TuningCapability) -> Vec<&'static EngineDescriptor> {
    ALL_ENGINES
        .iter()
        .filter(|e| e.supports_tuning(c))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_has_three_engines() {
        assert_eq!(ALL_ENGINES.len(), 3);
        assert_eq!(by_id("llama-cpp").unwrap().display_name, "llama.cpp");
        assert_eq!(by_id("mlc-llm").unwrap().display_name, "MLC LLM");
        assert_eq!(
            by_id("onnx-genai").unwrap().display_name,
            "ONNX Runtime GenAI"
        );
        assert!(by_id("not-exist").is_none());
    }

    #[test]
    fn llama_cpp_is_portable_base() {
        assert!(LLAMA_CPP.supports_backend(Backend::Cpu));
        assert!(LLAMA_CPP.supports_backend(Backend::Vulkan));
        assert!(LLAMA_CPP.supports_format(ModelFormat::Gguf));
        let cpp = by_id("llama-cpp").unwrap();
        assert!(cpp.openai_compatible_server);
        assert_eq!(cpp.default_port, 8080);
        // 终端 AiProvider.Local 默认端点就是 8080——对齐。
    }

    #[test]
    fn tuning_capabilities_per_engine() {
        // 推测解码是 llama.cpp 的强项，ONNX 没有。
        assert!(LLAMA_CPP.supports_tuning(TuningCapability::SpeculativeEagle));
        assert!(!ONNX_GENAI.supports_tuning(TuningCapability::SpeculativeEagle));
        // 三引擎都支持 prompt 缓存与自适应采样（推理时特调的基础项）。
        for e in ALL_ENGINES {
            assert!(e.supports_tuning(TuningCapability::PromptCache), "{}", e.id);
            assert!(
                e.supports_tuning(TuningCapability::AdaptiveSampling),
                "{}",
                e.id
            );
        }
    }

    #[test]
    fn matching_filters_correctly() {
        let cpu_gguf = matching(ModelFormat::Gguf, Backend::Cpu);
        assert_eq!(cpu_gguf.len(), 1);
        assert_eq!(cpu_gguf[0].id, "llama-cpp");

        let webgpu = matching(ModelFormat::Mlc, Backend::WebGpu);
        assert_eq!(webgpu.len(), 1);
        assert_eq!(webgpu[0].id, "mlc-llm");

        let npu_onnx = matching(ModelFormat::Onnx, Backend::Npu);
        assert_eq!(npu_onnx.len(), 1);
        assert_eq!(npu_onnx[0].id, "onnx-genai");

        // GGUF + NPU 无引擎支持。
        assert!(matching(ModelFormat::Gguf, Backend::Npu).is_empty());
    }

    #[test]
    fn with_tuning_finds_speculative_engines() {
        let spec = with_tuning(TuningCapability::SpeculativeDraft);
        assert_eq!(spec.len(), 1);
        assert_eq!(spec[0].id, "llama-cpp");
    }

    #[test]
    fn display_strings() {
        assert_eq!(Backend::WebGpu.to_string(), "webgpu");
        assert_eq!(ModelFormat::Gguf.to_string(), "gguf");
    }
}
