//! CLI 参数解析（零三方依赖，参考 llama.cpp 的声明式参数表 + 环境变量覆盖）。
//!
//! 参考 llama.cpp `tools/cli` 的设计：
//!  - 每个参数有短名/长名/默认值/环境变量名；
//!  - 环境变量形如 `MOX_LLM_<NAME>`，命令行优先；
//!  - 解析逻辑纯函数，可单测，main 只做 IO。

use std::collections::HashMap;

use crate::engine;
use crate::server;
use crate::tuning::{InferenceTuning, SamplingConfig, SpeculativeMode, TuningError};

/// 解析后的全局参数。
#[derive(Debug, Clone, PartialEq)]
pub struct CliArgs {
    pub command: Command,
    pub model: Option<String>,
    pub engine: String,
    pub host: String,
    pub port: u16,
    pub ctx_size: u32,
    pub threads: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub speculative: Option<String>,
    pub draft: Option<String>,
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
    /// 列出推理时特调预设。
    TuneList,
    /// 显示帮助。
    Help,
    /// 显示版本。
    Version,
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
        Some("tune-list") => Command::TuneList,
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
    };

    // 命令行覆盖环境变量。
    let mut i = 1usize;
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
            "--host" => args.host = take(key)?,
            "-p" | "--port" => args.port = parse_u16(&take(key)?, key)?,
            "-c" | "--ctx-size" => args.ctx_size = parse_u32(&take(key)?, key)?,
            "-t" | "--threads" => args.threads = parse_u32(&take(key)?, key)?,
            "--temp" | "--temperature" => args.temperature = parse_f32(&take(key)?, key)?,
            "--top-p" => args.top_p = parse_f32(&take(key)?, key)?,
            "--speculative" => args.speculative = Some(take(key)?),
            "-md" | "--draft" => args.draft = Some(take(key)?),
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
        "moxllm — MoX 本地大模型工作台 CLI\n\n\
         用法:\n\
         \x20 moxllm serve   -m <model.gguf> [选项]   启动 OpenAI 兼容服务\n\
         \x20 moxllm run     -m <model.gguf> [选项]   一次性推理（生成启动计划）\n\
         \x20 moxllm engines                          列出引擎与能力\n\
         \x20 moxllm tune-list                        列出推理时特调预设\n\
         \x20 moxllm help / --help                    显示本帮助\n\
         \x20 moxllm --version                        显示版本\n\n\
         选项（均可用 MOX_LLM_* 环境变量作默认值，命令行优先）:\n\
         \x20 -m, --model <路径>       模型文件（GGUF/ONNX/MLC）\n\
         \x20 -e, --engine <id>        引擎：llama-cpp / mlc-llm / onnx-genai\n\
         \x20 --host <地址>            监听地址（默认 127.0.0.1）\n\
         \x20 -p, --port <端口>        监听端口（默认 8080）\n\
         \x20 -c, --ctx-size <N>       上下文长度（默认 4096）\n\
         \x20 -t, --threads <N>        CPU 线程数（0=自动）\n\
         \x20 --temp <N>              采样温度 0-2（默认 0.7）\n\
         \x20 --top-p <N>             核采样 0-1（默认 0.95）\n\
         \x20 --speculative <模式>    off/draft/eagle3/ngram（推理时特调，不改权重）\n\
         \x20 -md, --draft <路径>     草稿模型路径（draft/eagle3 用）\n\n",
    );
    s.push_str("内置引擎:\n");
    for e in engine::ALL_ENGINES {
        s.push_str(&format!(
            "  - {} ({})  格式: {}  后端: {}\n",
            e.id,
            e.display_name,
            e.formats
                .iter()
                .map(|f| f.to_string())
                .collect::<Vec<_>>()
                .join("/"),
            e.backends
                .iter()
                .map(|b| b.to_string())
                .collect::<Vec<_>>()
                .join("/")
        ));
    }
    s
}

/// 引擎列表文本。
pub fn engines_text() -> String {
    let mut s = String::from("内置引擎（各用其长，可按需选择）:\n");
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

/// 为 serve/run 生成启动计划（返回人类可读文本）。
pub fn plan_text(args: &CliArgs) -> Result<String, String> {
    let model = args
        .model
        .as_deref()
        .ok_or_else(|| "缺少 -m/--model 模型路径".to_string())?;
    let eng = engine::by_id(&args.engine)
        .ok_or_else(|| format!("未知引擎 {}，可用: engines 查看", args.engine))?;
    let tuning = tuning_from(args).map_err(|e| e.to_string())?;
    let plan = server::plan_for_engine(eng, model, &tuning, &args.host, args.port)
        .map_err(|e| e.to_string())?;
    Ok(format!(
        "引擎: {}\n命令: {} {}\n本地端点: {}\n\n{}",
        plan.engine_id,
        plan.executable,
        plan.args.join(" "),
        plan.endpoint,
        server::terminal_local_hint(&plan)
    ))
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
        let txt = plan_text(&a).unwrap();
        assert!(txt.contains("http://127.0.0.1:8080/v1"));
        assert!(txt.contains("llama-server"));
    }

    #[test]
    fn text_outputs_nonempty() {
        assert!(help_text().contains("moxllm"));
        assert!(engines_text().contains("llama.cpp"));
        assert!(tune_list_text().contains("推测解码"));
    }
}
