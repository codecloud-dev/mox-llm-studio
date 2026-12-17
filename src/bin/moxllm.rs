//! moxllm CLI 入口：只做 IO（读 argv/环境变量、调用 core、打印结果/执行冒烟）。
//! 所有解析/校验/计划生成逻辑在 mox_llm_studio（纯函数、可单测）。

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::process::{Command as ProcessCommand, ExitCode};
use std::time::Duration;

use mox_llm_studio::backend::BackendRegistry;
use mox_llm_studio::cli::{self, Command};
use mox_llm_studio::mfp;
use mox_llm_studio::runtime::EngineProcess;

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
        Command::Smoke => match cli::smoke_plan(&args, &registry) {
            Ok(plan) => {
                println!(
                    "冒烟推理（真实执行）: {}",
                    cli::command_text(&plan.executable, &plan.args)
                );
                match ProcessCommand::new(&plan.executable)
                    .args(&plan.args)
                    .output()
                {
                    Ok(output) if output.status.success() => {
                        print!("{}", String::from_utf8_lossy(&output.stdout));
                        println!("\n冒烟通过：模型已加载并完成一次生成。");
                        ExitCode::SUCCESS
                    }
                    Ok(output) => {
                        eprintln!("冒烟失败：{} 退出码 {}", plan.executable, output.status);
                        eprint!("{}", String::from_utf8_lossy(&output.stderr));
                        ExitCode::from(1)
                    }
                    Err(e) => {
                        eprintln!(
                            "无法执行 {}：{}。请先安装/构建 llama.cpp（见 docs/engines.md §2.5）；冒烟不会伪装成功。",
                            plan.executable, e
                        );
                        ExitCode::from(1)
                    }
                }
            }
            Err(e) => {
                eprintln!("无法冒烟：{}", e);
                ExitCode::from(1)
            }
        },
        Command::Serve | Command::Run => match cli::plan_text(&args, &registry) {
            Ok(txt) => {
                println!("{}", txt);
                if args.command == Command::Run {
                    // run 保留“只给计划”的语义，真正的一次性生成仍交给 Smoke/引擎 CLI。
                    return ExitCode::SUCCESS;
                }

                let model = args.model.as_deref().unwrap_or_default();
                let tuning = match cli::tuning_from(&args) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!("配置错误：{}", e);
                        return ExitCode::from(1);
                    }
                };
                let backend = match registry.get(&args.backend) {
                    Some(b) => b,
                    None => {
                        eprintln!("未知推理后端 {}", args.backend);
                        return ExitCode::from(1);
                    }
                };
                let plan = match backend.build_launch_plan(model, &tuning, &args.host, args.port) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("无法生成启动计划：{}", e);
                        return ExitCode::from(1);
                    }
                };
                let mut process = match EngineProcess::start(plan) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("{}", e);
                        return ExitCode::from(1);
                    }
                };
                println!(
                    "\n推理服务进程已启动：pid={} 端点={}",
                    process.pid(),
                    process.endpoint()
                );
                if let Err(e) = process.wait_ready(Duration::from_secs(30)) {
                    eprintln!("{}", e);
                    let _ = process.stop();
                    return ExitCode::from(1);
                }
                println!("本地端点已就绪，可在 moxsh-terminal → AI 设置 → 本地模型 中使用。");
                println!("Ctrl+C 会同时结束该进程组；也可从 GUI 服务管理器优雅停止。");
                match process.wait() {
                    Ok(status) if status.success() => ExitCode::SUCCESS,
                    Ok(status) => {
                        eprintln!("推理服务退出码 {}", status);
                        ExitCode::from(1)
                    }
                    Err(e) => {
                        eprintln!("{}", e);
                        ExitCode::from(1)
                    }
                }
            }
            Err(e) => {
                eprintln!("配置错误：{}", e);
                ExitCode::from(1)
            }
        },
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
