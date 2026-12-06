//! 服务启动配置：把 (引擎, 模型, 推理时特调) 转成实际启动参数 + 端点配置。
//!
//! 生成的是**参数列表**（Vec<String>），GUI/CLI 拿到后交给进程管理器执行，
//! 本模块不实际 fork 进程，因此纯逻辑可单测、可跨平台。
//!
//! 参数名对齐 llama.cpp 实测 CLI（docs/engines.md）：
//!   -m 模型 / -c 上下文 / -t 线程 / --port / --host
//!   -md + --spec-type draft-simple|draft-eagle3 推测解码
//!   --temp / --top-k / --top-p / --min-p / --repeat-penalty
//!   --cache-prompt / --flash-attn

use crate::engine::{EngineDescriptor, LLAMA_CPP};
use crate::tuning::{InferenceTuning, SpeculativeMode, TuningError};

/// 一个可执行的启动计划（GUI 与 CLI 共用）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchPlan {
    /// 引擎 id。
    pub engine_id: String,
    /// 可执行文件名（引擎自带 server）。
    pub executable: String,
    /// 命令行参数（不含 argv[0]）。
    pub args: Vec<String>,
    /// 本地监听地址（给终端 AiProvider.Local 填）。
    pub endpoint: String,
    /// 模型名（填进 /v1/models 与终端 model 字段）。
    pub model_alias: String,
}

/// 由配置生成 llama-server 的启动计划。
pub fn plan_llama_server(
    model_path: &str,
    tuning: &InferenceTuning,
    host: &str,
    port: u16,
) -> Result<LaunchPlan, TuningError> {
    tuning.validate(&LLAMA_CPP)?;

    let mut args: Vec<String> = vec![
        "-m".into(),
        model_path.to_string(),
        "-c".into(),
        tuning.ctx_size.to_string(),
    ];
    if tuning.threads > 0 {
        args.push("-t".into());
        args.push(tuning.threads.to_string());
    }
    args.push("--host".into());
    args.push(host.to_string());
    args.push("--port".into());
    args.push(port.to_string());

    // 采样参数来自自适应档位解析（推理时特调，不改权重）。
    let s = tuning.effective_sampling();
    args.push("--temp".into());
    args.push(fmt_f32(s.temperature));
    args.push("--top-k".into());
    args.push(s.top_k.to_string());
    args.push("--top-p".into());
    args.push(fmt_f32(s.top_p));
    args.push("--min-p".into());
    args.push(fmt_f32(s.min_p));
    if s.repeat_penalty != 1.0 {
        args.push("--repeat-penalty".into());
        args.push(fmt_f32(s.repeat_penalty));
    }

    // 推测解码（推理时特调核心项）。
    match &tuning.speculative {
        SpeculativeMode::Off => {}
        SpeculativeMode::DraftModel { draft_path } => {
            args.push("-md".into());
            args.push(draft_path.clone());
            args.push("--spec-type".into());
            args.push("draft-simple".into());
        }
        SpeculativeMode::Eagle3 { draft_path } => {
            args.push("-md".into());
            args.push(draft_path.clone());
            args.push("--spec-type".into());
            args.push("draft-eagle3".into());
        }
        SpeculativeMode::Ngram { n } => {
            // 免草稿模型：选 ngram-simple（docs/engines.md:73 的可复制示例），
            // 语义是从 prompt 里找 n-gram 猜词；草稿长度必须用 --spec-draft-n-max，
            // llama.cpp 没有 --draft-n 这个参数。
            args.push("--spec-type".into());
            args.push("ngram-simple".into());
            args.push("--spec-draft-n-max".into());
            args.push(n.to_string());
        }
    }

    if tuning.prompt_cache {
        args.push("--cache-prompt".into());
    }
    if tuning.flash_attn {
        args.push("--flash-attn".into());
    }

    let alias = model_alias_from_path(model_path);
    Ok(LaunchPlan {
        engine_id: LLAMA_CPP.id.to_string(),
        executable: "llama-server".into(),
        args,
        endpoint: format!("http://{}:{}/v1", host, port),
        model_alias: alias.clone(),
    })
}

/// 生成"写进终端 AiProvider.Local"的配置片段（human-readable，GUI 里展示给用户抄）。
pub fn terminal_local_hint(plan: &LaunchPlan) -> String {
    format!(
        "moxsh-terminal → AI 设置 → 服务商选「本地模型」：\n  Base URL: {}\n  模型名: {}\n（无需 API Key）",
        plan.endpoint, plan.model_alias
    )
}

/// 从路径提取模型别名（去掉目录与 .gguf 后缀）。
fn model_alias_from_path(path: &str) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    name.strip_suffix(".gguf").unwrap_or(name).to_string()
}

/// f32 转紧凑字符串（去掉尾部 0，如 0.70 -> "0.7"）。
fn fmt_f32(v: f32) -> String {
    let s = format!("{:.4}", v);
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() {
        "0".into()
    } else {
        s.to_string()
    }
}

/// 按引擎生成启动计划。非 llama.cpp 引擎先返回"未接入"错误（GUI 显示灰态），
/// 后续按 docs/engines.md 逐个接入。
pub fn plan_for_engine(
    engine: &EngineDescriptor,
    model_path: &str,
    tuning: &InferenceTuning,
    host: &str,
    port: u16,
) -> Result<LaunchPlan, TuningError> {
    if engine.id == LLAMA_CPP.id {
        return plan_llama_server(model_path, tuning, host, port);
    }
    // 其他引擎尚未接入启动器，配置层已就绪（能力描述/校验都通过）。
    Err(TuningError::Unsupported {
        capability: crate::engine::TuningCapability::AdaptiveSampling,
        engine: engine.id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tuning::{AdaptiveProfile, SamplingConfig};

    #[test]
    fn default_plan_contains_core_args() {
        let t = InferenceTuning::default();
        let plan =
            plan_llama_server("/models/qwen3-4b-q4_k_m.gguf", &t, "127.0.0.1", 8080).unwrap();
        assert_eq!(plan.engine_id, "llama-cpp");
        assert_eq!(plan.executable, "llama-server");
        assert_eq!(plan.endpoint, "http://127.0.0.1:8080/v1");
        assert_eq!(plan.model_alias, "qwen3-4b-q4_k_m");
        assert!(plan.args.contains(&"-m".to_string()));
        assert!(plan
            .args
            .contains(&"/models/qwen3-4b-q4_k_m.gguf".to_string()));
        assert!(plan.args.contains(&"--cache-prompt".to_string()));
        assert!(!plan.args.contains(&"--flash-attn".to_string()));
    }

    #[test]
    fn speculative_eagle3_plan() {
        let t = InferenceTuning {
            speculative: SpeculativeMode::Eagle3 {
                draft_path: "/models/qwen3-eagle3.gguf".into(),
            },
            flash_attn: true,
            ..Default::default()
        };
        let plan = plan_llama_server("/models/qwen3-4b.gguf", &t, "127.0.0.1", 8080).unwrap();
        assert!(plan.args.contains(&"--spec-type".to_string()));
        assert!(plan.args.contains(&"draft-eagle3".to_string()));
        assert!(plan.args.contains(&"-md".to_string()));
        assert!(plan.args.contains(&"--flash-attn".to_string()));
    }

    #[test]
    fn ngram_plan() {
        let t = InferenceTuning {
            speculative: SpeculativeMode::Ngram { n: 8 },
            ..Default::default()
        };
        let plan = plan_llama_server("/models/m.gguf", &t, "127.0.0.1", 8080).unwrap();
        assert_eq!(spec_type_value(&plan.args), Some("ngram-simple"));
        assert_eq!(flag_value(&plan.args, "--spec-draft-n-max"), Some("8"));
        assert!(!plan.args.iter().any(|a| a == "--draft-n"));
    }

    // docs/engines.md:58 列出的 --spec-type 合法值，防止回归到 draft/ngram 等非法值。
    const LEGAL_SPEC_TYPES: &[&str] = &[
        "none",
        "draft-simple",
        "draft-eagle3",
        "draft-dflash",
        "draft-dflash2",
        "draft-dspark",
        "draft-lilicorr",
        "draft-mtp",
        "ngram-cache",
        "ngram-simple",
        "ngram-map-k",
        "ngram-map-k4v",
        "ngram-mod",
    ];

    /// 取 `--flag` 后紧跟的参数值。
    fn flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
        let i = args.iter().position(|a| a == flag)?;
        args.get(i + 1).map(String::as_str)
    }

    fn spec_type_value(args: &[String]) -> Option<&str> {
        flag_value(args, "--spec-type")
    }

    #[test]
    fn speculative_flags_match_upstream_llama_cpp() {
        // 三种模式逐一验证：--spec-type 必须是合法值，草稿长度只走 --spec-draft-n-max。
        let cases = [
            (
                SpeculativeMode::DraftModel {
                    draft_path: "/models/d.gguf".into(),
                },
                "draft-simple",
            ),
            (
                SpeculativeMode::Eagle3 {
                    draft_path: "/models/e.gguf".into(),
                },
                "draft-eagle3",
            ),
            (SpeculativeMode::Ngram { n: 8 }, "ngram-simple"),
        ];

        for (speculative, expected) in cases {
            let is_ngram = matches!(&speculative, SpeculativeMode::Ngram { .. });
            let t = InferenceTuning {
                speculative,
                ..Default::default()
            };
            let plan = plan_llama_server("/models/m.gguf", &t, "127.0.0.1", 8080).unwrap();

            // --spec-type 后必须紧跟合法值（允许逗号组合，逐段校验）。
            let value = spec_type_value(&plan.args).expect("推测解码必须生成 --spec-type");
            for part in value.split(',') {
                assert!(
                    LEGAL_SPEC_TYPES.contains(&part),
                    "非法 --spec-type 值: {}（模式期望 {}）",
                    value,
                    expected
                );
            }
            assert_eq!(value, expected);

            // 旧参数 --draft-n 必须消失。
            assert!(
                !plan.args.iter().any(|a| a == "--draft-n"),
                "不应生成非法参数 --draft-n"
            );
            if is_ngram {
                assert_eq!(flag_value(&plan.args, "--spec-draft-n-max"), Some("8"));
            }
        }
    }

    #[test]
    fn adaptive_profile_reflected_in_args() {
        let t = InferenceTuning {
            sampling: SamplingConfig {
                temperature: 0.7,
                ..Default::default()
            },
            adaptive: AdaptiveProfile::Precision,
            ..Default::default()
        };
        let plan = plan_llama_server("/models/m.gguf", &t, "127.0.0.1", 8080).unwrap();
        let idx = plan.args.iter().position(|a| a == "--temp").unwrap();
        assert_eq!(plan.args[idx + 1], "0.3");
    }

    #[test]
    fn endpoint_matches_terminal_local_default() {
        let t = InferenceTuning::default();
        let plan = plan_llama_server("/models/m.gguf", &t, "127.0.0.1", 8080).unwrap();
        // 终端 AiProvider.Local 默认 baseUrl = http://127.0.0.1:8080/v1
        assert_eq!(plan.endpoint, "http://127.0.0.1:8080/v1");
        assert!(terminal_local_hint(&plan).contains("本地模型"));
    }

    #[test]
    fn model_alias_strips_path_and_suffix() {
        assert_eq!(model_alias_from_path("a/b/c.gguf"), "c");
        assert_eq!(model_alias_from_path("plainname"), "plainname");
    }
}
