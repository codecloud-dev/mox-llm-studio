//! CLI 参数解析（零三方依赖，参考 llama.cpp 的声明式参数表 + 环境变量覆盖）。
//!
//! 参考 llama.cpp `tools/cli` 的设计：
//!  - 每个参数有短名/长名/默认值/环境变量名；
//!  - 环境变量形如 `MOX_LLM_<NAME>`，命令行优先；
//!  - 解析逻辑纯函数，可单测，main 只做 IO。

use std::collections::HashMap;
use std::path::Path;

use crate::backend::BackendRegistry;
use crate::engine;
use crate::server::{self, LEGAL_SPEC_TYPES};
use crate::tuning::{InferenceTuning, SamplingConfig, SpeculativeMode, TuningError};

/// 解析后的全局参数。
#[derive(Debug, Clone, PartialEq)]
pub struct CliArgs {
    pub command: Command,
    pub model: Option<String>,
    pub engine: String,
    /// 选中的推理后端插槽名（MFP inference-backend）。
    pub backend: String,
    /// `use <name>` 的目标后端。
    pub use_target: Option<String>,
    pub host: String,
    pub port: u16,
    pub ctx_size: u32,
    pub threads: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub speculative: Option<String>,
    pub draft: Option<String>,
    /// `run` 的提示词（第一个位置参数）。
    pub prompt: Option<String>,
    /// 采样随机种子（0 = 引擎默认）。
    pub seed: u64,
    /// 自研引擎加载词表路径。
    pub vocab: Option<String>,
    /// 自研引擎加载 BPE 合并规则路径。
    pub merges: Option<String>,
    /// 0.4.0：计算设备（cpu/cuda/vulkan/webgpu/metal/hybrid/auto）。
    pub device: String,
    /// 0.4.0：量化级别（f32/q8/q4）。
    pub quant: String,
    /// 0.4.0：异构 GPU 层数（0 = 不卸载到 GPU）。
    pub gpu_layers: usize,
    /// 0.4.0：异构切分策略（first/last/interleave/even）。
    pub split: String,
}

/// 子命令。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    /// 启动 OpenAI 兼容服务（对接终端 Local）。
    Serve,
    /// 一次性推理（打印启动计划，真正执行交给 server 层未来接入）。
    Run,
    /// 列出内置引擎与能力。
    Engines,
    /// 列出已注册推理后端插槽及能力。
    Backends,
    /// 选择默认推理后端（写入配置）。
    Use,
    /// 列出推理时特调预设。
    TuneList,
    /// 只打印启动计划，不执行。
    Plan,
    /// 用真实极小模型跑一次推理冒烟。
    Smoke,
    /// 以 MFP 插件进程模式运行（stdin/stdout NDJSON）。
    Mfp,
    /// 显示帮助。
    Help,
    /// 显示版本。
    Version,
    /// 0.4.0：列出探测到的计算设备与可移植路径。
    Devices,
    /// 0.4.0：CPU/GPU/异构/量化 性能基准对比。
    Bench,
}

/// 解析错误。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    UnknownCommand(String),
    UnknownOption(String),
    MissingValue(String),
    InvalidValue { option: String, value: String },
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParseError::UnknownCommand(c) => write!(f, "未知子命令：{}", c),
            ParseError::UnknownOption(o) => write!(f, "未知选项：{}", o),
            ParseError::MissingValue(o) => write!(f, "选项 {} 缺少值", o),
            ParseError::InvalidValue { option, value } => {
                write!(f, "选项 {} 的值无效：{}", option, value)
            }
        }
    }
}

/// 从键值对（已 token 化的 argv 与环境变量）解析。
///
/// `argv`: 不含程序名，如 `["serve", "-m", "qwen.gguf", "--port", "8080"]`。
/// `env`:  环境变量映射（如 `MOX_LLM_PORT`），命令行优先。
pub fn parse(argv: &[String], env: &HashMap<String, String>) -> Result<CliArgs, ParseError> {
    let command = match argv.first().map(|s| s.as_str()) {
        Some("serve") => Command::Serve,
        Some("run") => Command::Run,
        Some("engines") => Command::Engines,
        Some("backends") => Command::Backends,
        Some("use") => Command::Use,
        Some("tune-list") => Command::TuneList,
        Some("plan") => Command::Plan,
        Some("smoke") => Command::Smoke,
        Some("mfp") => Command::Mfp,
        Some("devices") => Command::Devices,
        Some("bench") => Command::Bench,
        Some("help") | Some("-h") | Some("--help") | None => Command::Help,
        Some("--version") | Some("-V") => Command::Version,
        Some(other) => return Err(ParseError::UnknownCommand(other.to_string())),
    };

    // 默认值先取环境变量（参考 llama.cpp LLAMA_ARG_* 覆盖机制）。
    let env_get = |k: &str| env.get(k).map(|s| s.as_str());
    let mut args = CliArgs {
        command,
        model: env_get("MOX_LLM_MODEL").map(str::to_string),
        engine: env_get("MOX_LLM_ENGINE").unwrap_or("llama-cpp").to_string(),
        backend: env_get("MOX_LLM_BACKEND")
            .unwrap_or("llama.cpp")
            .to_string(),
        use_target: None,
        host: env_get("MOX_LLM_HOST").unwrap_or("127.0.0.1").to_string(),
        port: parse_u16(env_get("MOX_LLM_PORT").unwrap_or("8080"), "MOX_LLM_PORT")?,
        ctx_size: parse_u32(
            env_get("MOX_LLM_CTX_SIZE").unwrap_or("4096"),
            "MOX_LLM_CTX_SIZE",
        )?,
        threads: parse_u32(env_get("MOX_LLM_THREADS").unwrap_or("0"), "MOX_LLM_THREADS")?,
        temperature: parse_f32(
            env_get("MOX_LLM_TEMPERATURE").unwrap_or("0.7"),
            "MOX_LLM_TEMPERATURE",
        )?,
        top_p: parse_f32(env_get("MOX_LLM_TOP_P").unwrap_or("0.95"), "MOX_LLM_TOP_P")?,
        speculative: env_get("MOX_LLM_SPECULATIVE").map(str::to_string),
        draft: env_get("MOX_LLM_DRAFT").map(str::to_string),
        prompt: None,
        seed: parse_u64(env_get("MOX_LLM_SEED").unwrap_or("0"), "MOX_LLM_SEED")?,
        vocab: env_get("MOX_LLM_VOCAB").map(str::to_string),
        merges: env_get("MOX_LLM_MERGES").map(str::to_string),
        device: env_get("MOX_LLM_DEVICE").unwrap_or("auto").to_string(),
        quant: env_get("MOX_LLM_QUANT").unwrap_or("f32").to_string(),
        gpu_layers: parse_u32(env_get("MOX_LLM_GPU_LAYERS").unwrap_or("0"), "MOX_LLM_GPU_LAYERS")?
            as usize,
        split: env_get("MOX_LLM_SPLIT").unwrap_or("first").to_string(),
    };

    // 命令行覆盖环境变量；`use <name>` 的第一个位置参数是目标后端。
    let mut i = 1usize;
    if args.command == Command::Use {
        args.use_target = Some(
            argv.get(1)
                .cloned()
                .ok_or_else(|| ParseError::MissingValue("use <name>".into()))?,
        );
        i = 2;
    }
    while i < argv.len() {
        let key = argv[i].as_str();
        let mut take = |opt: &str| -> Result<String, ParseError> {
            i += 1;
            argv.get(i)
                .cloned()
                .ok_or_else(|| ParseError::MissingValue(opt.to_string()))
        };
        match key {
            "-m" | "--model" => args.model = Some(take(key)?),
            "-e" | "--engine" => args.engine = take(key)?,
            "--backend" => args.backend = take(key)?,
            "--host" => args.host = take(key)?,
            "-p" | "--port" => args.port = parse_u16(&take(key)?, key)?,
            "-c" | "--ctx-size" => args.ctx_size = parse_u32(&take(key)?, key)?,
            "-t" | "--threads" => args.threads = parse_u32(&take(key)?, key)?,
            "--temp" | "--temperature" => args.temperature = parse_f32(&take(key)?, key)?,
            "--top-p" => args.top_p = parse_f32(&take(key)?, key)?,
            "--speculative" => args.speculative = Some(take(key)?),
            "-md" | "--draft" => args.draft = Some(take(key)?),
            "--seed" => args.seed = parse_u64(&take(key)?, key)?,
            "--vocab" => args.vocab = Some(take(key)?),
            "--merges" => args.merges = Some(take(key)?),
            "--device" => args.device = take(key)?,
            "--quant" => args.quant = take(key)?,
            "--gpu-layers" => args.gpu_layers = parse_u32(&take(key)?, key)? as usize,
            "--split" => args.split = take(key)?,
            // 位置参数：run 的提示词（收集空格分隔的剩余 token）。
            other if !other.starts_with('-') && args.command == Command::Run => {
                let mut text = other.to_string();
                while i + 1 < argv.len() && !argv[i + 1].starts_with('-') {
                    i += 1;
                    text.push(' ');
                    text.push_str(&argv[i]);
                }
                args.prompt = Some(text);
            }
            other => return Err(ParseError::UnknownOption(other.to_string())),
        }
        i += 1;
    }
    Ok(args)
}

/// 按参数构造推理时特调配置（供 serve/run 使用）。
pub fn tuning_from(args: &CliArgs) -> Result<InferenceTuning, TuningError> {
    let speculative = match args.speculative.as_deref() {
        Some("eagle3") => {
            let path = args.draft.clone().unwrap_or_default();
            if path.is_empty() {
                return Err(TuningError::OutOfRange {
                    field: "draft",
                    detail: "eagle3 需指定 -md/--draft".into(),
                });
            }
            SpeculativeMode::Eagle3 { draft_path: path }
        }
        Some("draft") => {
            let path = args.draft.clone().unwrap_or_default();
            if path.is_empty() {
                return Err(TuningError::OutOfRange {
                    field: "draft",
                    detail: "draft 需指定 -md/--draft".into(),
                });
            }
            SpeculativeMode::DraftModel { draft_path: path }
        }
        Some("ngram") => SpeculativeMode::Ngram { n: 8 },
        Some(other) => {
            return Err(TuningError::OutOfRange {
                field: "speculative",
                detail: format!("未知模式 {}", other),
            })
        }
        None => SpeculativeMode::Off,
    };
    Ok(InferenceTuning {
        speculative,
        sampling: SamplingConfig {
            temperature: args.temperature,
            top_p: args.top_p,
            ..Default::default()
        },
        ctx_size: args.ctx_size,
        threads: args.threads,
        ..Default::default()
    })
}

/// 生成帮助文本（供 main 打印）。
pub fn help_text() -> String {
    let mut s = String::from(
        "moxllm — MoX 自研内置推理引擎 CLI（零三方依赖，进程内推理）\n\n\
         用法（自研内核，进程内真实推理）:\n\
         \x20 moxllm smoke                        自研引擎冒烟：内置微模型真实前向（非 mock）\n\
         \x20 moxllm run [--prompt <文本>]         进程内一次性生成（--seed 可复现）\n\
         \x20 moxllm serve [-p <端口>]             启动 OpenAI 兼容服务（进程内引擎 + 纯 std HTTP）\n\
         \x20 moxllm devices                      列出探测到的计算设备（CPU/GPU/异构/软件路径）\n\
         \x20 moxllm bench                         CPU/GPU/异构/量化 真实性能基准对比\n\
         \x20 moxllm help / --help                显示本帮助\n\
         \x20 moxllm --version                    显示版本\n\n\
         兼容层命令（0.1–0.2 多引擎描述/配置，保留供 MFP 协议兼容，不参与真实推理）:\n\
         \x20 moxllm plan    -m <model> [选项]     只打印启动计划，不执行\n\
         \x20 moxllm engines                      列出历史引擎描述（调研参考）\n\
         \x20 moxllm backends                     列出推理后端插槽（MFP 兼容）\n\
         \x20 moxllm use <name>                   选择默认推理后端（写配置，兼容层）\n\
         \x20 moxllm tune-list                    列出推理时特调预设\n\
         \x20 moxllm mfp                          以 MFP 插件进程模式运行（NDJSON）\n\n\
         自研引擎选项（serve/run 真正生效）:\n\
         \x20 -m, --model <路径>       .mox 权重文件（不给则用内置微模型）\n\
         \x20 --vocab <路径>           .mox 词表（加载自定义模型时必需）\n\
         \x20 --merges <路径>          .mox BPE 合并规则（加载自定义模型时必需）\n\
         \x20 --seed <N>               采样种子（确定性复现）\n\
         \x20 --host <地址>            监听地址（默认 127.0.0.1）\n\
         \x20 -p, --port <端口>        监听端口（默认 8080）\n\
         \x20 --device <设备>          cpu/cuda/vulkan/webgpu/metal/hybrid[:api[:N]]/auto\n\
         \x20 --quant <级别>           f32/q8/q4（权重量化，省内存带宽）\n\
         \x20 --gpu-layers <N>         异构卸载到 GPU 的层数（配合 --device hybrid）\n\
         \x20 --split <策略>           first/last/interleave/even（异构层切分）\n\n\
         兼容层选项（仅影响 plan/engines/backends，不参与自研推理）:\n\
         \x20 --backend <name>         后端插槽（默认 llama.cpp，兼容层）\n\
         \x20 -e, --engine <id>        引擎：llama-cpp / mlc-llm / onnx-genai（兼容层）\n\
         \x20 -c, --ctx-size <N>       上下文长度（默认 4096）\n\
         \x20 -t, --threads <N>        CPU 线程数（0=自动）\n\
         \x20 --temp <N>              采样温度 0-2（默认 0.7）\n\
         \x20 --top-p <N>             核采样 0-1（默认 0.95）\n\
         \x20 --speculative <模式>    off/draft/eagle3/ngram（兼容层）\n\
         \x20 -md, --draft <路径>     草稿模型路径（兼容层）\n\n",
    );
    s.push_str("自研内核组件（真实推理路径）:\n\
                \x20 tensor  — 手写 matmul/matvec/softmax/RMSNorm/SiLU/RoPE\n\
                \x20 tokenizer — byte-level BPE（内置词表 + 自定义加载）\n\
                \x20 weights  — 自有 .mox 格式 + 内置微模型\n\
                \x20 model    — decoder-only Transformer + KV cache\n\
                \x20 sampler  — greedy/temp/top-k/top-p/min-p/repeat penalty\n\
                \x20 http     — 纯 std OpenAI 兼容端点 + SSE\n");
    s
}

/// 引擎列表文本（历史调研底稿，0.3.0 起不参与真实推理）。
pub fn engines_text() -> String {
    let mut s = String::from(
        "历史引擎描述（0.3.0 调研底稿，仅供参数命名参考，不参与真实推理）:\n\
         真实推理统一走自研内核 nn/* + engine_core.rs，详见 README。\n",
    );
    for e in engine::ALL_ENGINES {
        s.push_str(&format!(
            "\n[{}] {}\n  格式: {}\n  后端: {}\n  OpenAI 服务: {}\n  默认端口: {}\n  推理时特调: {}\n",
            e.id,
            e.display_name,
            e.formats.iter().map(|f| f.to_string()).collect::<Vec<_>>().join(", "),
            e.backends.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(", "),
            if e.openai_compatible_server { "自带" } else { "需适配层" },
            e.default_port,
            e.tuning.iter().map(|t| format!("{:?}", t)).collect::<Vec<_>>().join(", "),
        ));
    }
    s
}

/// 推理后端插槽列表文本（MFP `inference-backend`）。
pub fn backends_text(registry: &BackendRegistry) -> String {
    registry.describe()
}

/// 计算设备列表文本（0.4.0：真实探测 + 软件路径，诚实标注）。
pub fn devices_text() -> String {
    use crate::compute::{detect, resolve_auto};
    let mut s = String::from(
        "moxllm 计算设备（0.4.0 多设备架构）\n\
         说明：只报告真实探测到的硬件；software 路径为可移植模拟，不冒充硬件加速。\n\n",
    );
    for d in detect() {
        let flag = if d.available { "可用" } else { "不可用" };
        s.push_str(&format!(
            "[{flag}] {:<12} {:<20} 类别={}\n      {}\n",
            d.id, d.name, d.kind, d.detail
        ));
    }
    let (dev, reason) = resolve_auto();
    s.push_str(&format!("\nauto 建议：{} —— {}\n", dev.display_name(), reason));
    s.push_str("\n用法：--device cpu|cuda|vulkan|webgpu|metal|hybrid[:api[:N]]|auto\n");
    s.push_str("      --quant f32|q8|q4   --gpu-layers N   --split first|last|interleave|even\n");
    s
}

/// 特调预设列表文本。
pub fn tune_list_text() -> String {
    String::from(
        "推理时特调预设（都不改模型权重）:\n\
         \n\
         推测解码 — 无损加速，目标模型一次前向验证草稿：\n\
         \x20 --speculative draft  -md <draft.gguf>      独立草稿模型\n\
         \x20 --speculative eagle3 -md <eagle3.gguf>     EAGLE-3 特征级草稿\n\
         \x20 --speculative ngram                        n-gram 免草稿\n\
         \n\
         自适应采样档位（代码层 AdaptiveProfile）：\n\
         \x20 Precision  低温低 top-p，Agent/代码少幻觉\n\
         \x20 Creative   高温高 top-p，创作多样性\n\
         \x20 Balanced   按 token 熵动态调节\n\
         \x20 Fixed      固定采样参数\n\
         \n\
         其他：--cache-prompt 复用提示词 KV、--flash-attn 降 KV 占用。\n",
    )
}

/// 为 serve/run/plan 生成启动计划（返回人类可读文本）。
/// 后端由注册表按 name 解析，计划由后端自己生成——可替换插槽的核心收口。
pub fn plan_text(args: &CliArgs, registry: &BackendRegistry) -> Result<String, String> {
    let model = args
        .model
        .as_deref()
        .filter(|m| !m.is_empty())
        .ok_or_else(|| "缺少 -m/--model 模型路径".to_string())?;
    let backend = registry.get(&args.backend).ok_or_else(|| {
        format!(
            "未知推理后端 {}，可用: {}",
            args.backend,
            registry.names().join(", ")
        )
    })?;
    let engine = engine::by_id(&args.engine)
        .ok_or_else(|| format!("未知引擎 {}，可用: engines 查看", args.engine))?;
    let cap = backend.probe();
    if engine.id != cap.engine.id {
        return Err(format!(
            "后端 {} 绑定引擎 {}，与 --engine {} 冲突；请用 --backend 选择匹配后端",
            backend.name(),
            cap.engine.id,
            engine.id
        ));
    }
    let tuning = tuning_from(args).map_err(|e| e.to_string())?;
    let plan = backend
        .build_launch_plan(model, &tuning, &args.host, args.port)
        .map_err(|e| e.to_string())?;
    Ok(format!(
        "推理后端: {}\n引擎: {}\n命令: {}\n本地端点: {}\n\n{}",
        backend.name(),
        plan.engine_id,
        command_text(&plan.executable, &plan.args),
        plan.endpoint,
        server::terminal_local_hint(&plan)
    ))
}

/// 把参数拼成可直接复制的 shell 命令（含空格的参数加引号）。
pub fn command_text(executable: &str, args: &[String]) -> String {
    let joined = args
        .iter()
        .map(|a| {
            if a.chars().any(char::is_whitespace) {
                format!("\"{}\"", a)
            } else {
                a.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    format!("{} {}", executable, joined)
}

/// 一次性推理冒烟用的极小模型下载指引（来自 docs/engines.md §2.5）。
const SMOKE_DOWNLOAD_HINT: &str = "执行 `llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF` 自动下载 0.8B 极小 GGUF 模型，再把保存路径传给 -m（见 docs/engines.md §2.5）。";

/// 冒烟命令；真正执行在 `bin/moxllm.rs`，核心层不 fork 进程。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmokePlan {
    pub executable: String,
    pub args: Vec<String>,
}

/// 构造冒烟计划：模型必须真实存在，否则明确报错并给下载指引（不假装成功）。
pub fn smoke_plan(args: &CliArgs, registry: &BackendRegistry) -> Result<SmokePlan, String> {
    let model = args
        .model
        .as_deref()
        .filter(|m| !m.is_empty())
        .ok_or_else(|| {
            format!(
                "smoke 需要 -m/--model 指向一个真实存在的极小 GGUF 模型；不会凭空成功。\n下载指引：{}",
                SMOKE_DOWNLOAD_HINT
            )
        })?;
    if !Path::new(model).exists() {
        return Err(format!(
            "模型文件不存在：{}\n下载指引：{}",
            model, SMOKE_DOWNLOAD_HINT
        ));
    }
    let backend = registry.get(&args.backend).ok_or_else(|| {
        format!(
            "未知推理后端 {}，可用: {}",
            args.backend,
            registry.names().join(", ")
        )
    })?;
    let cap = backend.probe();
    // 参数名取自 llama.cpp tools/cli/README.md：-m/-p/-n/-st（单轮非交互）。
    let mut cmd_args = vec![
        "-m".to_string(),
        model.to_string(),
        "-p".to_string(),
        "Reply with OK".to_string(),
        "-n".to_string(),
        "8".to_string(),
        "-st".to_string(),
    ];
    if args.threads > 0 {
        cmd_args.push("-t".to_string());
        cmd_args.push(args.threads.to_string());
    }
    Ok(SmokePlan {
        executable: cap.smoke_executable.to_string(),
        args: cmd_args,
    })
}

/// 供测试核对的 `--spec-type` 合法值清单。
pub fn legal_spec_types() -> &'static [&'static str] {
    LEGAL_SPEC_TYPES
}

// ---- 纯解析辅助（可单测） ----
fn parse_u16(v: &str, opt: &str) -> Result<u16, ParseError> {
    v.parse::<u16>().map_err(|_| ParseError::InvalidValue {
        option: opt.into(),
        value: v.into(),
    })
}
fn parse_u32(v: &str, opt: &str) -> Result<u32, ParseError> {
    v.parse::<u32>().map_err(|_| ParseError::InvalidValue {
        option: opt.into(),
        value: v.into(),
    })
}
fn parse_f32(v: &str, opt: &str) -> Result<f32, ParseError> {
    v.parse::<f32>().map_err(|_| ParseError::InvalidValue {
        option: opt.into(),
        value: v.into(),
    })
}
fn parse_u64(v: &str, opt: &str) -> Result<u64, ParseError> {
    v.parse::<u64>().map_err(|_| ParseError::InvalidValue {
        option: opt.into(),
        value: v.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parse_serve_with_options() {
        let a = parse(
            &argv(&["serve", "-m", "qwen.gguf", "-p", "9090", "-t", "8"]),
            &HashMap::new(),
        )
        .unwrap();
        assert_eq!(a.command, Command::Serve);
        assert_eq!(a.model.as_deref(), Some("qwen.gguf"));
        assert_eq!(a.port, 9090);
        assert_eq!(a.threads, 8);
    }

    #[test]
    fn env_defaults_and_cli_override() {
        let mut env = HashMap::new();
        env.insert("MOX_LLM_PORT".into(), "7070".into());
        env.insert("MOX_LLM_MODEL".into(), "env.gguf".into());
        let a = parse(&argv(&["serve", "--port", "8080"]), &env).unwrap();
        assert_eq!(a.port, 8080); // CLI 覆盖 env
        assert_eq!(a.model.as_deref(), Some("env.gguf")); // env 默认
    }

    #[test]
    fn help_and_version_commands() {
        assert_eq!(
            parse(&argv(&["--help"]), &HashMap::new()).unwrap().command,
            Command::Help
        );
        assert_eq!(parse(&[], &HashMap::new()).unwrap().command, Command::Help);
        assert_eq!(
            parse(&argv(&["--version"]), &HashMap::new())
                .unwrap()
                .command,
            Command::Version
        );
    }

    #[test]
    fn unknown_command_and_option() {
        assert!(matches!(
            parse(&argv(&["bogus"]), &HashMap::new()),
            Err(ParseError::UnknownCommand(_))
        ));
        assert!(matches!(
            parse(&argv(&["serve", "--bogus"]), &HashMap::new()),
            Err(ParseError::UnknownOption(_))
        ));
    }

    #[test]
    fn missing_value() {
        assert!(matches!(
            parse(&argv(&["serve", "-m"]), &HashMap::new()),
            Err(ParseError::MissingValue(_))
        ));
    }

    #[test]
    fn invalid_value() {
        assert!(matches!(
            parse(&argv(&["serve", "-p", "abc"]), &HashMap::new()),
            Err(ParseError::InvalidValue { .. })
        ));
    }

    #[test]
    fn tuning_from_speculative() {
        let a = parse(
            &argv(&[
                "serve",
                "-m",
                "m.gguf",
                "--speculative",
                "eagle3",
                "-md",
                "d.gguf",
            ]),
            &HashMap::new(),
        )
        .unwrap();
        let t = tuning_from(&a).unwrap();
        assert!(matches!(t.speculative, SpeculativeMode::Eagle3 { .. }));
    }

    #[test]
    fn eagle3_requires_draft() {
        let a = parse(
            &argv(&["serve", "-m", "m.gguf", "--speculative", "eagle3"]),
            &HashMap::new(),
        )
        .unwrap();
        assert!(tuning_from(&a).is_err());
    }

    #[test]
    fn plan_text_matches_terminal() {
        let a = parse(&argv(&["serve", "-m", "qwen.gguf"]), &HashMap::new()).unwrap();
        let txt = plan_text(&a, &BackendRegistry::with_builtins()).unwrap();
        assert!(txt.contains("http://127.0.0.1:8080/v1"));
        assert!(txt.contains("llama-server"));
        assert!(txt.contains("推理后端: llama.cpp"));
    }

    #[test]
    fn text_outputs_nonempty() {
        assert!(help_text().contains("moxllm"));
        assert!(help_text().contains("moxllm backends"));
        assert!(help_text().contains("--backend"));
        assert!(engines_text().contains("llama.cpp"));
        assert!(tune_list_text().contains("推测解码"));
        assert!(backends_text(&BackendRegistry::with_builtins()).contains("[llama.cpp]"));
        assert_eq!(
            command_text("llama-cli", &["-p".into(), "Reply with OK".into()]),
            "llama-cli -p \"Reply with OK\""
        );
    }

    #[test]
    fn new_subcommands_parse() {
        for (input, expected) in [
            ("backends", Command::Backends),
            ("plan", Command::Plan),
            ("smoke", Command::Smoke),
            ("mfp", Command::Mfp),
        ] {
            assert_eq!(
                parse(&argv(&[input]), &HashMap::new()).unwrap().command,
                expected
            );
        }
        let a = parse(&argv(&["use", "llama.cpp"]), &HashMap::new()).unwrap();
        assert_eq!(a.command, Command::Use);
        assert_eq!(a.use_target.as_deref(), Some("llama.cpp"));
        assert!(parse(&argv(&["use"]), &HashMap::new()).is_err());
    }

    #[test]
    fn backend_selection_default_and_override() {
        let default = parse(&argv(&["plan", "-m", "m.gguf"]), &HashMap::new()).unwrap();
        assert_eq!(default.backend, "llama.cpp");
        let mut env = HashMap::new();
        env.insert("MOX_LLM_BACKEND".into(), "llama.cpp".into());
        let from_env = parse(&argv(&["plan", "-m", "m.gguf"]), &env).unwrap();
        assert_eq!(from_env.backend, "llama.cpp");
        let overridden = parse(
            &argv(&["plan", "-m", "m.gguf", "--backend", "llama.cpp"]),
            &env,
        )
        .unwrap();
        assert_eq!(overridden.backend, "llama.cpp");
        let unknown = parse(
            &argv(&["plan", "-m", "m.gguf", "--backend", "missing"]),
            &HashMap::new(),
        )
        .unwrap();
        assert!(plan_text(&unknown, &BackendRegistry::with_builtins())
            .unwrap_err()
            .contains("未知推理后端"));
    }

    #[test]
    fn plan_output_uses_only_legal_spec_types() {
        let cases = [
            (
                vec!["--speculative", "draft", "-md", "d.gguf"],
                "draft-simple",
            ),
            (
                vec!["--speculative", "eagle3", "-md", "e.gguf"],
                "draft-eagle3",
            ),
            (vec!["--speculative", "ngram"], "ngram-simple"),
        ];
        for (extra, expected) in cases {
            let mut cmd = vec!["plan", "-m", "m.gguf"];
            cmd.extend(extra);
            let args = parse(&argv(&cmd), &HashMap::new()).unwrap();
            let text = plan_text(&args, &BackendRegistry::with_builtins()).unwrap();
            let value = text
                .split_whitespace()
                .skip_while(|w| *w != "--spec-type")
                .nth(1)
                .expect("计划必须含 --spec-type");
            assert_eq!(value, expected);
            assert!(legal_spec_types().contains(&value), "{}", value);
            assert!(!text.contains("--draft-n"), "不允许生成非法参数 --draft-n");
        }
    }

    #[test]
    fn smoke_without_model_reports_download_guidance() {
        let registry = BackendRegistry::with_builtins();
        let missing = parse(&argv(&["smoke"]), &HashMap::new()).unwrap();
        let err = smoke_plan(&missing, &registry).unwrap_err();
        assert!(err.contains("需要 -m/--model"), "{}", err);
        assert!(err.contains("下载指引"), "{}", err);
        assert!(err.contains("ggml-org/Qwen3.5-0.8B-GGUF"), "{}", err);

        let nonexistent = parse(
            &argv(&[
                "smoke",
                "-m",
                "/nonexistent/moxllm-smoke-no-such-model.gguf",
            ]),
            &HashMap::new(),
        )
        .unwrap();
        let err = smoke_plan(&nonexistent, &registry).unwrap_err();
        assert!(err.contains("模型文件不存在"), "{}", err);
        assert!(err.contains("下载指引"), "{}", err);
    }

    #[test]
    fn smoke_with_existing_model_builds_real_command() {
        let path = std::env::temp_dir().join(format!("moxllm-smoke-{}.gguf", std::process::id()));
        std::fs::write(&path, b"").unwrap();
        let args = parse(
            &argv(&["smoke", "-m", path.to_str().unwrap(), "-t", "2"]),
            &HashMap::new(),
        )
        .unwrap();
        let plan = smoke_plan(&args, &BackendRegistry::with_builtins()).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(plan.executable, "llama-cli");
        assert!(plan.args.contains(&"-st".to_string()));
        assert!(plan.args.contains(&"8".to_string()));
        assert!(plan.args.contains(&"2".to_string()));
        assert!(plan.args.contains(&path.to_string_lossy().to_string()));
    }
}
