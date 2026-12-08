//! 推理后端插槽（对齐 MFP §3 `inference-backend`，可替换）。
//!
//! 协议铁律：官方保留名 `market.*` / `kernel.*` 不可注册、不可替换，其余插槽
//! 后注册者替换同名前任，卸载时按逆序恢复前任实现。llama.cpp 目前是唯一内置
//! 实现；未来从插件市场安装的后端只需实现 [`InferenceBackend`] 并注册进来。
//!
//! 本模块只做纯逻辑（能力描述 + 启动计划委托），不 fork 进程，可单测。

use std::fmt;

use crate::engine::{
    Backend as HardwareBackend, EngineDescriptor, ModelFormat, TuningCapability, LLAMA_CPP,
};
use crate::server::LaunchPlan;
use crate::tuning::{InferenceTuning, TuningError};

/// 能力探测阶段：后端路径在编译期固化，还是运行期可切换。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapabilityStage {
    /// 编译期决定（如 GPU 后端、CPU 加速、量化格式）。
    CompileTime,
    /// 运行期可切换（如采样、上下文、推测解码、卸载层数）。
    RunTime,
}

impl fmt::Display for CapabilityStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::CompileTime => "编译期",
            Self::RunTime => "运行期",
        })
    }
}

/// 一次能力探测的结果（供 `backends` 子命令与 GUI 展示）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendCapabilities {
    /// 该后端对应的引擎描述。
    pub engine: &'static EngineDescriptor,
    /// 执行硬件路径（通常由编译期决定）。
    pub hardware: &'static [HardwareBackend],
    /// 支持的模型格式（通常由转换期决定）。
    pub formats: &'static [ModelFormat],
    /// 支持的推理时特调能力。
    pub tuning: &'static [TuningCapability],
    /// 能力探测阶段：后端路径是编译期固化还是运行期可切换。
    pub stage: CapabilityStage,
    /// 运行期开关（可复制给 CLI 核对）。
    pub runtime_switches: &'static [&'static str],
    /// 一次性冒烟推理使用的可执行文件。
    pub smoke_executable: &'static str,
}

/// 可替换的推理引擎后端插槽。
pub trait InferenceBackend: fmt::Debug {
    /// 稳定插槽名（MFP contribution 的 `name`）。
    fn name(&self) -> &str;

    /// 能力探测：报告后端路径是编译期还是运行期决定，以及可调项。
    fn probe(&self) -> BackendCapabilities;

    /// 生成本后端的启动计划（不含进程执行）。
    fn build_launch_plan(
        &self,
        model_path: &str,
        tuning: &InferenceTuning,
        host: &str,
        port: u16,
    ) -> Result<LaunchPlan, TuningError>;
}

/// 内置 llama.cpp 后端：`build_launch_plan` 复用既有 `server::plan_llama_server`。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LlamaCppBackend;

impl InferenceBackend for LlamaCppBackend {
    fn name(&self) -> &str {
        "llama.cpp"
    }

    fn probe(&self) -> BackendCapabilities {
        BackendCapabilities {
            engine: &LLAMA_CPP,
            hardware: LLAMA_CPP.backends,
            formats: LLAMA_CPP.formats,
            tuning: LLAMA_CPP.tuning,
            stage: CapabilityStage::CompileTime,
            runtime_switches: &[
                "--device",
                "-ngl",
                "-t",
                "-c",
                "--temp",
                "--top-p",
                "--spec-type",
                "--spec-draft-n-max",
                "--cache-prompt",
                "--flash-attn",
            ],
            smoke_executable: "llama-cli",
        }
    }

    fn build_launch_plan(
        &self,
        model_path: &str,
        tuning: &InferenceTuning,
        host: &str,
        port: u16,
    ) -> Result<LaunchPlan, TuningError> {
        crate::server::plan_llama_server(model_path, tuning, host, port)
    }
}

/// 官方保留前缀（`ERR_RESERVED_SLOT`）。
pub const RESERVED_PREFIXES: [&str; 2] = ["market.", "kernel."];

/// 注册表错误。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegistryError {
    /// 空插槽名。
    EmptyName,
    /// 命中官方保留前缀。
    ReservedName(String),
    /// `replace: false` 时同名插槽已存在。
    AlreadyExists(String),
}

impl fmt::Display for RegistryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => write!(f, "后端名不能为空"),
            Self::ReservedName(name) => {
                write!(f, "保留名 {} 不可注册或替换（ERR_RESERVED_SLOT）", name)
            }
            Self::AlreadyExists(name) => write!(f, "后端 {} 已存在且未声明替换", name),
        }
    }
}

/// 一个插槽的名字 + 版本栈（栈顶为当前生效实现，卸载时 pop 恢复前任）。
#[derive(Debug)]
struct Slot {
    name: String,
    versions: Vec<Box<dyn InferenceBackend>>,
}

/// 推理后端注册表：按 name 注册 / 替换 / 列举 / 卸载恢复。
#[derive(Debug, Default)]
pub struct BackendRegistry {
    slots: Vec<Slot>,
}

impl BackendRegistry {
    /// 空注册表（测试或插件进程自行装配时使用）。
    pub fn new() -> Self {
        Self::default()
    }

    /// 内置注册表：预装 llama.cpp。
    pub fn with_builtins() -> Self {
        let mut registry = Self::new();
        registry
            .register(Box::new(LlamaCppBackend))
            .expect("内置后端名非保留名");
        registry
    }

    /// 是否为官方保留名（含 `market.official` 与所有 `kernel.*`）。
    pub fn is_reserved(name: &str) -> bool {
        RESERVED_PREFIXES.iter().any(|p| name.starts_with(p))
    }

    /// 注册后端；同名后注册者替换前任（MFP §0「其余一切皆可替换」）。
    pub fn register(&mut self, backend: Box<dyn InferenceBackend>) -> Result<(), RegistryError> {
        self.register_with_replace(backend, true)
    }

    /// 注册后端并显式声明是否替换同名实现（对齐 contribution 的 `replace`）。
    pub fn register_with_replace(
        &mut self,
        backend: Box<dyn InferenceBackend>,
        replace: bool,
    ) -> Result<(), RegistryError> {
        let name = backend.name().to_string();
        if name.is_empty() {
            return Err(RegistryError::EmptyName);
        }
        if Self::is_reserved(&name) {
            return Err(RegistryError::ReservedName(name));
        }
        match self.slots.iter_mut().find(|slot| slot.name == name) {
            Some(slot) if replace => slot.versions.push(backend),
            Some(_) => return Err(RegistryError::AlreadyExists(name)),
            None => self.slots.push(Slot {
                name,
                versions: vec![backend],
            }),
        }
        Ok(())
    }

    /// 当前生效的后端（同名取最后一次注册）。
    pub fn get(&self, name: &str) -> Option<&dyn InferenceBackend> {
        self.slots
            .iter()
            .find(|slot| slot.name == name)
            .and_then(|slot| slot.versions.last().map(Box::as_ref))
    }

    /// 卸载当前实现，恢复被它替换的前任；返回是否真的卸载了一个版本。
    pub fn unregister(&mut self, name: &str) -> bool {
        match self.slots.iter_mut().find(|slot| slot.name == name) {
            Some(slot) => {
                let removed = slot.versions.pop().is_some();
                if slot.versions.is_empty() {
                    self.slots.retain(|s| s.name != name);
                }
                removed
            }
            None => false,
        }
    }

    /// 当前生效后端名（按首次注册顺序）。
    pub fn names(&self) -> Vec<&str> {
        self.slots.iter().map(|slot| slot.name.as_str()).collect()
    }

    /// 遍历当前生效的后端。
    pub fn iter(&self) -> impl Iterator<Item = &dyn InferenceBackend> {
        self.slots
            .iter()
            .filter_map(|slot| slot.versions.last().map(Box::as_ref))
    }

    /// 人类可读的插槽清单（CLI `backends` 子命令直接打印）。
    pub fn describe(&self) -> String {
        if self.slots.is_empty() {
            return String::from("推理后端插槽为空（可用插件安装 inference-backend）。\n");
        }
        let mut out =
            String::from("推理后端插槽（MFP inference-backend；同名后注册者替换前任）:\n");
        for backend in self.iter() {
            let cap = backend.probe();
            out.push_str(&format!(
                "\n[{}]\n  引擎: {}\n  硬件后端: {}（{}）\n  模型格式: {}\n  能力阶段: {}（后端路径）/ 运行期（采样、推测、上下文）\n  运行期开关: {}\n  特调能力: {}\n  冒烟执行器: {}\n",
                backend.name(),
                cap.engine.id,
                cap.hardware.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(", "),
                cap.stage,
                cap.formats.iter().map(|f| f.to_string()).collect::<Vec<_>>().join(", "),
                cap.stage,
                cap.runtime_switches.join(", "),
                cap.tuning.iter().map(|t| format!("{:?}", t)).collect::<Vec<_>>().join(", "),
                cap.smoke_executable,
            ));
        }
        out.push_str("\n保留名 market.* / kernel.* 不可注册或替换（ERR_RESERVED_SLOT）。\n");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct StubBackend {
        name: String,
        smoke: &'static str,
    }

    impl StubBackend {
        fn new(name: &str, smoke: &'static str) -> Self {
            Self {
                name: name.to_string(),
                smoke,
            }
        }
    }

    impl InferenceBackend for StubBackend {
        fn name(&self) -> &str {
            &self.name
        }

        fn probe(&self) -> BackendCapabilities {
            BackendCapabilities {
                engine: &LLAMA_CPP,
                hardware: LLAMA_CPP.backends,
                formats: LLAMA_CPP.formats,
                tuning: LLAMA_CPP.tuning,
                stage: CapabilityStage::RunTime,
                runtime_switches: &[],
                smoke_executable: self.smoke,
            }
        }

        fn build_launch_plan(
            &self,
            model_path: &str,
            tuning: &InferenceTuning,
            host: &str,
            port: u16,
        ) -> Result<LaunchPlan, TuningError> {
            crate::server::plan_llama_server(model_path, tuning, host, port)
        }
    }

    #[test]
    fn builtin_registry_lists_llama_backend() {
        let registry = BackendRegistry::with_builtins();
        assert_eq!(registry.names(), vec!["llama.cpp"]);
        let backend = registry.get("llama.cpp").expect("内置后端");
        assert_eq!(backend.name(), "llama.cpp");
        let cap = backend.probe();
        assert_eq!(cap.engine.id, "llama-cpp");
        assert_eq!(cap.stage, CapabilityStage::CompileTime);
        assert!(cap.hardware.contains(&HardwareBackend::Cpu));
        assert!(cap.formats.contains(&ModelFormat::Gguf));
        assert!(cap.runtime_switches.contains(&"--spec-type"));
        assert_eq!(cap.smoke_executable, "llama-cli");
    }

    #[test]
    fn replacement_replaces_in_place_and_lists_all() {
        let mut registry = BackendRegistry::with_builtins();
        registry
            .register(Box::new(StubBackend::new("mlc-llm", "mlc-smoke")))
            .unwrap();
        registry
            .register(Box::new(StubBackend::new("llama.cpp", "third-party-smoke")))
            .unwrap();
        assert_eq!(registry.names(), vec!["llama.cpp", "mlc-llm"]);
        assert_eq!(
            registry.get("llama.cpp").unwrap().probe().smoke_executable,
            "third-party-smoke"
        );
        assert!(registry.get("mlc-llm").is_some());
        assert!(registry.get("missing").is_none());
    }

    #[test]
    fn replace_false_rejects_existing_name() {
        let mut registry = BackendRegistry::with_builtins();
        assert_eq!(
            registry.register_with_replace(Box::new(StubBackend::new("llama.cpp", "x")), false),
            Err(RegistryError::AlreadyExists("llama.cpp".into()))
        );
        assert_eq!(registry.get("llama.cpp").unwrap().name(), "llama.cpp");
        assert!(registry
            .register_with_replace(Box::new(StubBackend::new("fresh", "x")), false)
            .is_ok());
    }

    #[test]
    fn reserved_prefixes_are_rejected() {
        for name in ["market.official", "market.foo", "kernel.pty", "kernel."] {
            assert!(BackendRegistry::is_reserved(name), "{}", name);
            let mut registry = BackendRegistry::new();
            assert_eq!(
                registry.register(Box::new(StubBackend::new(name, "x"))),
                Err(RegistryError::ReservedName(name.into())),
                "{}",
                name
            );
            assert!(registry.names().is_empty());
        }
        assert!(!BackendRegistry::is_reserved("llama.cpp"));
        assert!(!BackendRegistry::is_reserved("marketplace"));
    }

    #[test]
    fn empty_name_rejected() {
        let mut registry = BackendRegistry::new();
        assert_eq!(
            registry.register(Box::new(StubBackend::new("", "x"))),
            Err(RegistryError::EmptyName)
        );
    }

    #[test]
    fn unregister_restores_previous_implementation() {
        let mut registry = BackendRegistry::with_builtins();
        registry
            .register(Box::new(StubBackend::new("llama.cpp", "plugin-smoke")))
            .unwrap();
        assert_eq!(
            registry.get("llama.cpp").unwrap().probe().smoke_executable,
            "plugin-smoke"
        );
        assert!(registry.unregister("llama.cpp"));
        assert_eq!(
            registry.get("llama.cpp").unwrap().probe().smoke_executable,
            "llama-cli"
        );
        assert!(registry.unregister("llama.cpp"));
        assert!(registry.names().is_empty());
        assert!(!registry.unregister("llama.cpp"));
        assert!(!registry.unregister("unknown"));
    }

    #[test]
    fn describe_shows_capabilities_and_reserved_rule() {
        let text = BackendRegistry::with_builtins().describe();
        assert!(text.contains("[llama.cpp]"));
        assert!(text.contains("能力阶段: 编译期"));
        assert!(text.contains("--spec-type"));
        assert!(text.contains("ERR_RESERVED_SLOT"));
        assert!(BackendRegistry::new().describe().contains("插槽为空"));
    }

    #[test]
    fn builtin_backend_builds_llama_plan() {
        let registry = BackendRegistry::with_builtins();
        let plan = registry
            .get("llama.cpp")
            .unwrap()
            .build_launch_plan(
                "/models/tiny.gguf",
                &InferenceTuning::default(),
                "127.0.0.1",
                8080,
            )
            .unwrap();
        assert_eq!(plan.executable, "llama-server");
        assert_eq!(plan.engine_id, "llama-cpp");
        assert_eq!(plan.endpoint, "http://127.0.0.1:8080/v1");
    }
}
