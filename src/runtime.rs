//! 推理服务运行时：真正拉起引擎进程、等待本地端点就绪、优雅停止。
//!
//! `server` 只生成启动计划，`runtime` 才把计划变成受管进程。
//! 核心逻辑不依赖三方 crate：`std::process` 负责子进程，`std::net` 做端口就绪探测，
//! GUI / CLI / 终端侧 AI 共用同一个进程管理器。

use std::fmt;
use std::net::{TcpStream, ToSocketAddrs};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::server::LaunchPlan;

#[derive(Debug)]
pub enum RuntimeError {
    Spawn { executable: String, detail: String },
    InvalidEndpoint(String),
    NotReady { endpoint: String, detail: String },
    Wait(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn { executable, detail } => write!(f, "无法启动 {}：{}", executable, detail),
            Self::InvalidEndpoint(endpoint) => write!(f, "本地端点无效：{}", endpoint),
            Self::NotReady { endpoint, detail } => {
                write!(f, "本地端点 {} 未就绪：{}", endpoint, detail)
            }
            Self::Wait(detail) => write!(f, "等待推理进程失败：{}", detail),
        }
    }
}

impl std::error::Error for RuntimeError {}

/// 从 `http://127.0.0.1:8080/v1` 解析出可连接的 host:port。
pub fn endpoint_addr(endpoint: &str) -> Result<(String, u16), RuntimeError> {
    let rest = endpoint
        .strip_prefix("http://")
        .or_else(|| endpoint.strip_prefix("https://"))
        .ok_or_else(|| RuntimeError::InvalidEndpoint(endpoint.to_string()))?;
    let authority = rest.split('/').next().unwrap_or(rest);
    if authority.is_empty() {
        return Err(RuntimeError::InvalidEndpoint(endpoint.to_string()));
    }
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) => (h, p),
        None => (
            authority,
            if endpoint.starts_with("https://") {
                "443"
            } else {
                "80"
            },
        ),
    };
    let port: u16 = port
        .parse()
        .map_err(|_| RuntimeError::InvalidEndpoint(endpoint.to_string()))?;
    if host.is_empty() || port == 0 {
        return Err(RuntimeError::InvalidEndpoint(endpoint.to_string()));
    }
    Ok((host.to_string(), port))
}

/// 一个受管推理进程：启动、就绪、等待、停止闭环。
#[derive(Debug)]
pub struct EngineProcess {
    child: Child,
    plan: LaunchPlan,
}

impl EngineProcess {
    /// 按启动计划拉起引擎；stdout/stderr 继承，用户能看到引擎真实日志。
    pub fn start(plan: LaunchPlan) -> Result<Self, RuntimeError> {
        let child = Command::new(&plan.executable)
            .args(&plan.args)
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| RuntimeError::Spawn {
                executable: plan.executable.clone(),
                detail: e.to_string(),
            })?;
        Ok(Self { child, plan })
    }

    pub fn plan(&self) -> &LaunchPlan {
        &self.plan
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// 启动计划对应的本地端点。
    pub fn endpoint(&self) -> &str {
        &self.plan.endpoint
    }

    /// 等待本地端口可连接；不发送假 HTTP 请求，避免把“端口开了”误报成“推理成功”。
    pub fn wait_ready(&self, timeout: Duration) -> Result<(), RuntimeError> {
        let (host, port) = endpoint_addr(&self.plan.endpoint)?;
        let deadline = Instant::now() + timeout;
        let mut last = String::from("尚未尝试连接");
        loop {
            let addr = (host.as_str(), port);
            match addr.to_socket_addrs() {
                Ok(mut addrs) => {
                    if let Some(socket_addr) = addrs.next() {
                        match TcpStream::connect_timeout(&socket_addr, Duration::from_millis(200)) {
                            Ok(_) => return Ok(()),
                            Err(e) => last = e.to_string(),
                        }
                    }
                }
                Err(e) => last = e.to_string(),
            }
            if Instant::now() >= deadline {
                return Err(RuntimeError::NotReady {
                    endpoint: self.plan.endpoint.clone(),
                    detail: last,
                });
            }
            thread::sleep(Duration::from_millis(120));
        }
    }

    /// 阻塞等待引擎退出，返回真实退出状态。
    pub fn wait(&mut self) -> Result<ExitStatus, RuntimeError> {
        self.child
            .wait()
            .map_err(|e| RuntimeError::Wait(e.to_string()))
    }

    /// 停止引擎：先 kill 再回收，避免僵尸进程；重复调用安全。
    pub fn stop(&mut self) -> Result<(), RuntimeError> {
        match self.child.try_wait() {
            Ok(Some(_)) => return Ok(()),
            Ok(None) => {}
            Err(e) => return Err(RuntimeError::Wait(e.to_string())),
        }
        let _ = self.child.kill();
        self.child
            .wait()
            .map_err(|e| RuntimeError::Wait(e.to_string()))?;
        Ok(())
    }
}

impl Drop for EngineProcess {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn plan(endpoint: &str) -> LaunchPlan {
        LaunchPlan {
            engine_id: "test".into(),
            executable: "true".into(),
            args: vec![],
            endpoint: endpoint.into(),
            model_alias: "test".into(),
        }
    }

    fn with_sleeping_child(endpoint: &str) -> EngineProcess {
        EngineProcess {
            child: Command::new("sleep").arg("30").spawn().unwrap(),
            plan: plan(endpoint),
        }
    }

    #[test]
    fn endpoint_addr_parses_http_and_https() {
        assert_eq!(
            endpoint_addr("http://127.0.0.1:8080/v1").unwrap(),
            ("127.0.0.1".into(), 8080)
        );
        assert_eq!(
            endpoint_addr("https://localhost:8443/v1").unwrap(),
            ("localhost".into(), 8443)
        );
        assert!(endpoint_addr("tcp://127.0.0.1:8080").is_err());
        assert!(endpoint_addr("http://127.0.0.1:0/v1").is_err());
    }

    #[test]
    fn wait_ready_detects_open_port_without_http() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let process = with_sleeping_child(&format!("http://127.0.0.1:{}/v1", port));
        assert!(process.wait_ready(Duration::from_millis(500)).is_ok());
    }

    #[test]
    fn wait_ready_timeout_is_explicit() {
        // TEST-NET 保留地址，确保连接失败；不依赖随机端口是否被其他测试占用。
        let process = with_sleeping_child("http://192.0.2.1:9/v1");
        let err = process.wait_ready(Duration::from_millis(60)).unwrap_err();
        assert!(err.to_string().contains("未就绪"));
    }

    #[test]
    fn spawn_failure_names_executable() {
        let mut bad_plan = plan("http://127.0.0.1:1/v1");
        bad_plan.executable = "moxllm-no-such-engine-binary".into();
        let err = EngineProcess::start(bad_plan).unwrap_err();
        assert!(err.to_string().contains("moxllm-no-such-engine-binary"));
    }

    #[test]
    fn wait_returns_real_status() {
        let mut process = EngineProcess::start(plan("http://127.0.0.1:1/v1")).unwrap();
        assert!(process.wait().unwrap().success());
    }
}
