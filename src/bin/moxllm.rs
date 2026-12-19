//! moxllm CLI 入口：只做 IO（读 argv/环境变量、调用 core、打印结果/执行冒烟）。
//! 所有解析/校验/计划生成逻辑在 mox_llm_studio（纯函数、可单测）。

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use mox_llm_studio::backend::BackendRegistry;
use mox_llm_studio::cli::{self, Command};
use mox_llm_studio::engine_core::NativeEngine;
use mox_llm_studio::http_server::{self, ServerOptions};
use mox_llm_studio::mfp;

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let registry = BackendRegistry::with_builtins();

    // `use <name>`：校验并按 MFP 可替换语义保存默认后端（写配置，纯 IO 留在此层）。
    if argv.first().map(String::as_str) == Some("use") {
        return select_backend(&argv, &registry);
    }

    let mut env: HashMap<String, String> = std::env::vars()
        .filter(|(k, _)| k.starts_with("MOX_LLM_"))
        .collect();
    if !env.contains_key("MOX_LLM_BACKEND") {
        if let Some(saved) = load_backend() {
            if registry.get(&saved).is_some() {
                env.insert("MOX_LLM_BACKEND".into(), saved);
            }
        }
    }

    let args = match cli::parse(&argv, &env) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("参数错误：{}", e);
            return ExitCode::from(2);
        }
    };

    match args.command {
        Command::Help => {
            print!("{}", cli::help_text());
            ExitCode::SUCCESS
        }
        Command::Version => {
            println!("moxllm {}", mox_llm_studio::VERSION);
            ExitCode::SUCCESS
        }
        Command::Engines => {
            print!("{}", cli::engines_text());
            ExitCode::SUCCESS
        }
        Command::Backends => {
            print!("{}", cli::backends_text(&registry));
            ExitCode::SUCCESS
        }
        Command::TuneList => {
            print!("{}", cli::tune_list_text());
            ExitCode::SUCCESS
        }
        Command::Use => unreachable!("use 已在入口处处理"),
        Command::Mfp => {
            match mfp::run(std::io::stdin().lock(), std::io::stdout().lock(), &registry) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("MFP 循环失败：{}", e);
                    ExitCode::from(1)
                }
            }
        }
        Command::Plan => match cli::plan_text(&args, &registry) {
            Ok(txt) => {
                println!("=== 启动计划（仅打印，不执行）===\n{}", txt);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("配置错误：{}", e);
                ExitCode::from(1)
            }
        },
        Command::Smoke => {
            // 自研引擎进程内真实推理：加载内置微模型 → 前向 → 采样 → 输出 token。
            println!("自研引擎冒烟：加载内置微模型，真实前向推理（非 mock）…");
            let engine = match build_engine(&args) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("{}", e);
                    return ExitCode::from(1);
                }
            };
            println!("引擎：{} {}（模型 {}）", engine.info().name, engine.info().version, engine.info().model_name);
            match engine.generate("hello", 8, args.seed) {
                Ok(gen) => {
                    println!("生成 token：{:?}", gen.token_ids);
                    println!("输出文本：{}", gen.text);
                    println!("冒烟通过：自研引擎完成一次真实生成（处理 {} token）。", gen.tokens_processed);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("冒烟失败：{}", e);
                    ExitCode::from(1)
                }
            }
        }
        Command::Run => {
            // 进程内一次性生成：不再 fork 任何第三方引擎。
            let mut engine = match build_engine(&args) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("{}", e);
                    return ExitCode::from(1);
                }
            };
            if let Ok(tuning) = cli::tuning_from(&args) {
                engine.set_tuning(tuning);
            }
            let prompt = args.prompt.as_deref().unwrap_or("hello");
            match engine.generate(prompt, 64, args.seed) {
                Ok(gen) => {
                    println!("{}", gen.text);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("生成失败：{}", e);
                    ExitCode::from(1)
                }
            }
        }
        Command::Serve => {
            // 进程内自研引擎 + 纯 std HTTP 服务，零外部进程、零第三方框架。
            let mut engine = match build_engine(&args) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("{}", e);
                    return ExitCode::from(1);
                }
            };
            if let Ok(tuning) = cli::tuning_from(&args) {
                engine.set_tuning(tuning);
            }
            println!(
                "MoX 自研推理引擎：{} {}（模型 {}）",
                engine.info().name, engine.info().version, engine.info().model_name
            );
            println!(
                "moxsh-terminal → AI 设置 → 本地模型：Base URL http://{}:{}/v1，无需 Key。",
                args.host, args.port
            );
            let opts = ServerOptions {
                host: args.host.clone(),
                port: args.port,
            };
            match http_server::serve(Arc::new(engine), &opts) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("服务失败：{}", e);
                    ExitCode::from(1)
                }
            }
        },
    }
}

/// 按 CLI 参数构造自研引擎：给了 --model 就从 .mox 权重加载，否则用内置微模型。
fn build_engine(args: &cli::CliArgs) -> Result<NativeEngine, String> {
    match args.model.as_deref() {
        Some(model) if !model.is_empty() => {
            let vocab = args.vocab.as_deref().ok_or_else(|| {
                "加载 .mox 模型需同时指定 --vocab <词表文件>（内置微模型无需此参数）".to_string()
            })?;
            let merges = args.merges.as_deref().ok_or_else(|| {
                "加载 .mox 模型需同时指定 --merges <合并规则文件>".to_string()
            })?;
            NativeEngine::from_files(model, vocab, merges).map_err(|e| e.to_string())
        }
        _ => NativeEngine::builtin().map_err(|e| e.to_string()),
    }
}

/// 校验并保存默认后端选择。
fn select_backend(argv: &[String], registry: &BackendRegistry) -> ExitCode {
    let args = match cli::parse(argv, &HashMap::new()) {
        Ok(args) => args,
        Err(e) => {
            eprintln!("参数错误：{}", e);
            return ExitCode::from(2);
        }
    };
    let name = args.use_target.expect("parse 保证 use 带目标");
    if registry.get(&name).is_none() {
        eprintln!(
            "未知推理后端 {}，可用：{}",
            name,
            registry.names().join(", ")
        );
        return ExitCode::from(1);
    }
    match save_backend(&name) {
        Ok(()) => {
            println!(
                "已选择推理后端 {}；后续 moxllm 命令默认使用它（可用 --backend 临时覆盖）。",
                name
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("保存后端选择失败：{}", e);
            ExitCode::from(1)
        }
    }
}

/// 配置目录：优先 MOX_LLM_CONFIG_DIR，其次 ~/.config/moxllm，最后 ./.moxllm。
fn config_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MOX_LLM_CONFIG_DIR") {
        return PathBuf::from(dir);
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".config/moxllm");
    }
    PathBuf::from(".moxllm")
}

fn config_path() -> PathBuf {
    config_dir().join("backend")
}

fn load_backend() -> Option<String> {
    fs::read_to_string(config_path())
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn save_backend(name: &str) -> io::Result<()> {
    let path = config_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, name)
}
