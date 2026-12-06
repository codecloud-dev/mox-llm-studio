//! moxllm CLI 入口：只做 IO（读 argv/环境变量、调用 core、打印结果）。
//! 所有解析/校验/计划生成逻辑在 mox_llm_studio::cli（纯函数、可单测）。

use std::collections::HashMap;
use std::process::ExitCode;

use mox_llm_studio::cli::{self, Command};

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let env: HashMap<String, String> = std::env::vars()
        .filter(|(k, _)| k.starts_with("MOX_LLM_"))
        .collect();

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
        Command::TuneList => {
            print!("{}", cli::tune_list_text());
            ExitCode::SUCCESS
        }
        Command::Serve | Command::Run => match cli::plan_text(&args) {
            Ok(txt) => {
                println!("{}", txt);
                if args.command == Command::Serve {
                    println!("\n提示：以上为启动计划。真正拉起进程由 GUI/服务管理器执行；");
                    println!("      把本地端点填进 moxsh-terminal 的 AiProvider.Local 即可用。");
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("配置错误：{}", e);
                ExitCode::from(1)
            }
        },
    }
}
