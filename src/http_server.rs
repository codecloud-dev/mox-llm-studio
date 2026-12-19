//! 纯 std OpenAI 兼容 HTTP 服务 —— 零三方依赖、进程内运行。
//!
//! 手写 TCP 监听 + HTTP/1.1 请求解析 + JSON 编解码，不引入 axum/actix/serde。
//! 暴露最小但真实的 OpenAI 兼容端点，moxsh-terminal 把 base_url 指到
//! `http://127.0.0.1:<port>/v1` 即可使用：
//!   - GET  /health              → 存活探测
//!   - GET  /v1/models           → 模型列表
//!   - POST /v1/chat/completions → 生成（支持 stream=true 的 SSE 流式）
//!
//! JSON 用自写的最小解析器（只处理本端点需要的对象/数组/字符串/数字/布尔），
//! 够用即可，不假装是通用 JSON 库。

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;

use crate::engine_core::NativeEngine;

/// JSON 值的最小表示。
#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        if let Json::Str(s) = self { Some(s) } else { None }
    }
    fn as_bool(&self) -> Option<bool> {
        if let Json::Bool(b) = self { Some(*b) } else { None }
    }
    fn as_f64(&self) -> Option<f64> {
        if let Json::Num(n) = self { Some(*n) } else { None }
    }
    fn as_usize(&self) -> Option<usize> {
        self.as_f64().map(|n| n as usize)
    }
}

/// 最小 JSON 解析器（递归下降）。
struct JsonParser<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { b: s.as_bytes(), p: 0 }
    }
    fn ws(&mut self) {
        while self.p < self.b.len() && self.b[self.p].is_ascii_whitespace() {
            self.p += 1;
        }
    }
    fn parse(&mut self) -> Result<Json, String> {
        self.ws();
        if self.p >= self.b.len() {
            return Err("JSON 为空".into());
        }
        match self.b[self.p] {
            b'{' => self.obj(),
            b'[' => self.arr(),
            b'"' => Ok(Json::Str(self.string()?)),
            b't' => {
                self.lit(b"true")?;
                Ok(Json::Bool(true))
            }
            b'f' => {
                self.lit(b"false")?;
                Ok(Json::Bool(false))
            }
            b'n' => {
                self.lit(b"null")?;
                Ok(Json::Null)
            }
            b'-' | b'0'..=b'9' => self.num(),
            other => Err(format!("意外的 JSON 字符 {}", other as char)),
        }
    }
    fn lit(&mut self, s: &[u8]) -> Result<(), String> {
        if self.b.get(self.p..self.p + s.len()) == Some(s) {
            self.p += s.len();
            Ok(())
        } else {
            Err("字面量不匹配".into())
        }
    }
    fn obj(&mut self) -> Result<Json, String> {
        self.p += 1; // {
        let mut pairs = Vec::new();
        self.ws();
        if self.b.get(self.p) == Some(&b'}') {
            self.p += 1;
            return Ok(Json::Obj(pairs));
        }
        loop {
            self.ws();
            if self.b.get(self.p) != Some(&b'"') {
                return Err("对象键必须是字符串".into());
            }
            let key = self.string()?;
            self.ws();
            if self.b.get(self.p) != Some(&b':') {
                return Err("对象键值间缺少冒号".into());
            }
            self.p += 1;
            let val = self.parse()?;
            pairs.push((key, val));
            self.ws();
            match self.b.get(self.p) {
                Some(b',') => self.p += 1,
                Some(b'}') => {
                    self.p += 1;
                    break;
                }
                _ => return Err("对象缺少 , 或 }".into()),
            }
        }
        Ok(Json::Obj(pairs))
    }
    fn arr(&mut self) -> Result<Json, String> {
        self.p += 1; // [
        let mut items = Vec::new();
        self.ws();
        if self.b.get(self.p) == Some(&b']') {
            self.p += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.parse()?);
            self.ws();
            match self.b.get(self.p) {
                Some(b',') => self.p += 1,
                Some(b']') => {
                    self.p += 1;
                    break;
                }
                _ => return Err("数组缺少 , 或 ]".into()),
            }
        }
        Ok(Json::Arr(items))
    }
    fn string(&mut self) -> Result<String, String> {
        self.p += 1; // "
        let mut out = String::new();
        while self.p < self.b.len() {
            let c = self.b[self.p];
            match c {
                b'"' => {
                    self.p += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.p += 1;
                    let e = *self.b.get(self.p).ok_or("转义未完成")?;
                    match e {
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        _ => out.push(e as char),
                    }
                    self.p += 1;
                }
                _ => {
                    // 逐字节收集 UTF-8：先取完整字节序列再解码。
                    let start = self.p;
                    while self.p < self.b.len() && self.b[self.p] != b'"' && self.b[self.p] != b'\\' {
                        self.p += 1;
                    }
                    out.push_str(
                        std::str::from_utf8(&self.b[start..self.p])
                            .map_err(|_| "非法 UTF-8")?,
                    );
                }
            }
        }
        Err("字符串未闭合".into())
    }
    fn num(&mut self) -> Result<Json, String> {
        let start = self.p;
        while self.p < self.b.len()
            && matches!(self.b[self.p], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        {
            self.p += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.p]).map_err(|_| "非法数字")?;
        s.parse::<f64>().map(Json::Num).map_err(|_| "非法数字".into())
    }
}

/// JSON 字符串转义（输出用）。
fn json_escape(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// 从 chat/completions 请求体里提取最后一条 user 消息文本。
fn extract_prompt(body: &Json) -> Result<String, String> {
    let messages = body
        .get("messages")
        .and_then(|m| if let Json::Arr(a) = m { Some(a) } else { None })
        .ok_or("缺少 messages 数组")?;
    let mut last_user = String::new();
    for msg in messages {
        let role = msg.get("role").and_then(Json::as_str).unwrap_or("");
        let content = msg
            .get("content")
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_string();
        if role == "user" {
            last_user = content;
        }
    }
    if last_user.is_empty() {
        Err("没有 user 消息".into())
    } else {
        Ok(last_user)
    }
}

/// 服务配置。
pub struct ServerOptions {
    pub host: String,
    pub port: u16,
}

/// 启动阻塞式 HTTP 服务（单线程 accept，逐连接处理；推理本身同步）。
/// 每个请求独立线程，避免一个慢生成阻塞其它连接。
pub fn serve(engine: Arc<NativeEngine>, opts: &ServerOptions) -> Result<(), String> {
    let addr = format!("{}:{}", opts.host, opts.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("监听 {} 失败：{}", addr, e))?;
    eprintln!("MoX 自研推理引擎 HTTP 服务已就绪：http://{}/v1", addr);
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let eng = Arc::clone(&engine);
                std::thread::spawn(move || {
                    let _ = handle_connection(s, eng);
                });
            }
            Err(e) => eprintln!("接受连接失败：{}", e),
        }
    }
    Ok(())
}

fn handle_connection(stream: TcpStream, engine: Arc<NativeEngine>) -> Result<(), String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut request_line = String::new();
    reader
        .read_line(&mut request_line)
        .map_err(|e| e.to_string())?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();

    // 读请求头，取 Content-Length。
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if line == "\r\n" || line == "\n" || line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }
    let body_str = String::from_utf8_lossy(&body);

    let route = path.split('?').next().unwrap_or(&path);
    match (method.as_str(), route) {
        ("GET", "/health") => write_json(&stream, 200, "{\"status\":\"ok\",\"engine\":\"mox-native\"}"),
        ("GET", "/v1/models") => models_response(&stream, &engine),
        ("POST", "/v1/chat/completions") => chat_response(&stream, &engine, &body_str),
        _ => write_json(&stream, 404, "{\"error\":\"not found\"}"),
    }
}

fn models_response(stream: &TcpStream, engine: &NativeEngine) -> Result<(), String> {
    let info = engine.info();
    let body = format!(
        "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"mox\"}}]}}",
        json_escape(&info.model_name)
    );
    write_json(stream, 200, &body)
}

fn chat_response(stream: &TcpStream, engine: &NativeEngine, body: &str) -> Result<(), String> {
    let req = JsonParser::new(body)
        .parse()
        .map_err(|e| format!("请求 JSON 非法：{}", e))?;
    let prompt = match extract_prompt(&req) {
        Ok(p) => p,
        Err(e) => return write_json(stream, 400, &format!("{{\"error\":{}}}", json_escape(&e))),
    };
    let max_new = req
        .get("max_tokens")
        .and_then(Json::as_usize)
        .unwrap_or(64)
        .min(512);
    let seed = req
        .get("seed")
        .and_then(Json::as_f64)
        .map(|n| n as u64)
        .unwrap_or(0);
    let stream_mode = req.get("stream").and_then(Json::as_bool).unwrap_or(false);

    let gen = match engine.generate(&prompt, max_new, seed) {
        Ok(g) => g,
        Err(e) => return write_json(stream, 500, &format!("{{\"error\":{}}}", json_escape(&e.to_string()))),
    };

    if stream_mode {
        // SSE 流式：逐 token 发 delta，最后 [DONE]。
        let mut head = String::from(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
        );
        let ids = &gen.token_ids;
        let guard = engine.model_tokenizer();
        let tok = guard.tokenizer();
        for &id in ids {
            let delta = tok.decode(&[id]);
            let chunk = format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                json_escape(&delta)
            );
            head.push_str(&chunk);
        }
        head.push_str("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n");
        head.push_str("data: [DONE]\n\n");
        write_raw(stream, head.as_bytes())
    } else {
        let body = format!(
            "{{\"id\":\"chatcmpl-mox\",\"object\":\"chat.completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
            json_escape(&engine.info().model_name),
            json_escape(&gen.text),
            gen.tokens_processed.saturating_sub(gen.token_ids.len()),
            gen.token_ids.len(),
            gen.tokens_processed,
        );
        write_json(stream, 200, &body)
    }
}

fn write_json(stream: &TcpStream, status: u16, body: &str) -> Result<(), String> {
    let reason = if status == 200 { "OK" } else if status == 400 { "Bad Request" } else if status == 404 { "Not Found" } else { "Internal Server Error" };
    let resp = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status,
        reason,
        body.as_bytes().len(),
        body
    );
    write_raw(stream, resp.as_bytes())
}

fn write_raw(stream: &TcpStream, bytes: &[u8]) -> Result<(), String> {
    let mut s = stream.try_clone().map_err(|e| e.to_string())?;
    s.write_all(bytes).map_err(|e| e.to_string())?;
    s.flush().map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_chat_request() {
        let raw = r#"{"model":"mox","messages":[{"role":"system","content":"sys"},{"role":"user","content":"你好"}],"max_tokens":32,"stream":false}"#;
        let j = JsonParser::new(raw).parse().unwrap();
        assert_eq!(extract_prompt(&j).unwrap(), "你好");
        assert_eq!(j.get("max_tokens").and_then(Json::as_usize), Some(32));
        assert_eq!(j.get("stream").and_then(Json::as_bool), Some(false));
    }

    #[test]
    fn parse_unicode_and_escapes() {
        let raw = r#"{"content":"line1\n中文 \"quoted\""}"#;
        let j = JsonParser::new(raw).parse().unwrap();
        assert_eq!(
            j.get("content").and_then(Json::as_str),
            Some("line1\n中文 \"quoted\"")
        );
    }

    #[test]
    fn json_escape_roundtrip() {
        let s = "a\"b\\c\n\t控制\u{1}";
        assert_eq!(json_escape(s), "a\\\"b\\\\c\\n\\t控制\\u0001");
    }

    #[test]
    fn rejects_garbage() {
        assert!(JsonParser::new("{bad").parse().is_err());
    }
}
