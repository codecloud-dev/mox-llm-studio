//! MFP v1 最小插件进程入口（协议见 moxsh-terminal/docs/plugin-fabric-protocol.md）。
//!
//! 传输层：stdin/stdout 逐行 NDJSON（JSON-RPC 2.0 子集），stderr 只做日志。
//! 实现 `initialize`（握手 + `inference-backend` contribution）、`ping`、
//! `shutdown` 与 `enabled`/`disabled` 通知（无需回复）。
//! 零三方依赖：只实现协议所需的最小 JSON 读写子集。

use std::io::{BufRead, Write};

use crate::backend::BackendRegistry;
use crate::VERSION;

/// JSON 解析失败（协议层统一映射为 `ERR_FAULTED`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsonError;

impl std::fmt::Display for JsonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("非法 JSON")
    }
}

/// 协议所需的最小 JSON 值。
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    /// 解析一行 JSON；失败返回 Err(JsonError)。
    pub fn parse(input: &str) -> Result<Self, JsonError> {
        Parser::new(input).parse()
    }

    /// 取对象字段。
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Self::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// 取字符串值。
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// 取数组值。
    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    /// 序列化为紧凑 JSON（无空白，可直接作为一行 NDJSON）。
    pub fn serialize(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    fn write_to(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Number(n) => out.push_str(n),
            Self::String(s) => write_string(s, out),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (i, (key, value)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_string(key, out);
                    out.push(':');
                    value.write_to(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str("\\u");
                out.push_str(&format!("{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// 极简 JSON 解析器（只覆盖协议会用到的类型）。
struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn parse(mut self) -> Result<Json, JsonError> {
        let value = self.value()?;
        self.skip_ws();
        if self.pos == self.bytes.len() {
            Ok(value)
        } else {
            Err(JsonError)
        }
    }

    fn skip_ws(&mut self) {
        while matches!(self.bytes.get(self.pos), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn value(&mut self) -> Result<Json, JsonError> {
        self.skip_ws();
        match self.bytes.get(self.pos).copied() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b't') => {
                self.literal(b"true")?;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.literal(b"false")?;
                Ok(Json::Bool(false))
            }
            Some(b'n') => {
                self.literal(b"null")?;
                Ok(Json::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(JsonError),
        }
    }

    fn literal(&mut self, word: &[u8]) -> Result<(), JsonError> {
        if self.bytes.get(self.pos..self.pos + word.len()) == Some(word) {
            self.pos += word.len();
            Ok(())
        } else {
            Err(JsonError)
        }
    }

    fn number(&mut self) -> Result<Json, JsonError> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if self.pos == start {
            return Err(JsonError);
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| JsonError)?;
        Ok(Json::Number(raw.to_string()))
    }

    fn string(&mut self) -> Result<String, JsonError> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(JsonError);
        }
        self.pos += 1;
        let mut out = String::new();
        loop {
            let byte = *self.bytes.get(self.pos).ok_or(JsonError)?;
            self.pos += 1;
            match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let escape = *self.bytes.get(self.pos).ok_or(JsonError)?;
                    self.pos += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let high = self.hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&high) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(JsonError);
                                }
                                self.pos += 2;
                                let low = self.hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(JsonError);
                                }
                                let codepoint = 0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00);
                                char::from_u32(codepoint).ok_or(JsonError)?
                            } else {
                                char::from_u32(high).ok_or(JsonError)?
                            };
                            out.push(ch);
                        }
                        _ => return Err(JsonError),
                    }
                }
                0..=0x1f => return Err(JsonError),
                _ => {
                    let start = self.pos - 1;
                    let width = if byte < 0x80 {
                        1
                    } else if byte < 0xE0 {
                        2
                    } else if byte < 0xF0 {
                        3
                    } else {
                        4
                    };
                    let end = start + width;
                    if end > self.bytes.len() {
                        return Err(JsonError);
                    }
                    let piece =
                        std::str::from_utf8(&self.bytes[start..end]).map_err(|_| JsonError)?;
                    out.push_str(piece);
                    self.pos = end;
                }
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, JsonError> {
        let raw = self.bytes.get(self.pos..self.pos + 4).ok_or(JsonError)?;
        self.pos += 4;
        let text = std::str::from_utf8(raw).map_err(|_| JsonError)?;
        u32::from_str_radix(text, 16).map_err(|_| JsonError)
    }

    fn array(&mut self) -> Result<Json, JsonError> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value()?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Json::Array(items));
                }
                _ => return Err(JsonError),
            }
        }
    }

    fn object(&mut self) -> Result<Json, JsonError> {
        self.pos += 1;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(Json::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(JsonError);
            }
            self.pos += 1;
            let value = self.value()?;
            entries.push((key, value));
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Json::Object(entries));
                }
                _ => return Err(JsonError),
            }
        }
    }
}

/// 一行输入的处理结果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MfpReply {
    /// 需要写回 stdout 的 NDJSON 响应。
    Response(String),
    /// 收到 shutdown，插件应退出。
    Shutdown,
    /// 通知或空行，无需回复。
    Notification,
}

/// `initialize` 结果：声明 `inference-backend` contribution（按注册表实际内容）。
pub fn initialize_result(registry: &BackendRegistry) -> Json {
    let contributes: Vec<Json> = registry
        .iter()
        .map(|backend| {
            Json::Object(vec![
                ("type".into(), Json::String("inference-backend".into())),
                ("name".into(), Json::String(backend.name().into())),
            ])
        })
        .collect();
    Json::Object(vec![
        ("name".into(), Json::String("mox-llm-studio".into())),
        ("version".into(), Json::String(VERSION.into())),
        ("contributes".into(), Json::Array(contributes)),
    ])
}

fn error_response(id: Json, code: &str, message: &str) -> String {
    Json::Object(vec![
        ("jsonrpc".into(), Json::String("2.0".into())),
        ("id".into(), id),
        (
            "error".into(),
            Json::Object(vec![
                ("code".into(), Json::String(code.into())),
                ("message".into(), Json::String(message.into())),
            ]),
        ),
    ])
    .serialize()
}

/// 处理单行 NDJSON（纯函数，便于往返测试）。
pub fn handle_line(line: &str, registry: &BackendRegistry) -> MfpReply {
    let request = match Json::parse(line) {
        Ok(value) => value,
        Err(JsonError) => {
            return MfpReply::Response(error_response(Json::Null, "ERR_FAULTED", "非法 NDJSON"))
        }
    };
    let method = match request.get("method").and_then(Json::as_str) {
        Some(method) => method,
        None => return MfpReply::Notification,
    };
    if method == "shutdown" {
        return MfpReply::Shutdown;
    }
    let id = request.get("id").cloned().unwrap_or(Json::Null);
    let result = match method {
        "initialize" => initialize_result(registry),
        "ping" => Json::String("pong".into()),
        "enabled" | "disabled" => return MfpReply::Notification,
        _ => return MfpReply::Response(error_response(id, "ERR_FAULTED", "未知方法")),
    };
    MfpReply::Response(
        Json::Object(vec![
            ("jsonrpc".into(), Json::String("2.0".into())),
            ("id".into(), id),
            ("result".into(), result),
        ])
        .serialize(),
    )
}

/// NDJSON 事件循环：由 `moxllm mfp` 调用，宿主以子进程方式拉起。
pub fn run<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
    registry: &BackendRegistry,
) -> std::io::Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\n', '\r']);
        if trimmed.len() > 1024 * 1024 {
            writeln!(
                writer,
                "{}",
                error_response(Json::Null, "ERR_FAULTED", "NDJSON 超过 1 MiB")
            )?;
            writer.flush()?;
            continue;
        }
        match handle_line(trimmed, registry) {
            MfpReply::Response(response) => {
                writeln!(writer, "{}", response)?;
                writer.flush()?;
            }
            MfpReply::Shutdown => break,
            MfpReply::Notification => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(id: &str, method: &str) -> String {
        format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{},\"method\":\"{}\",\"params\":{{}}}}",
            id, method
        )
    }

    #[test]
    fn json_roundtrip_handles_escapes_and_unicode() {
        let value = Json::parse(
            r#"{"jsonrpc":"2.0","id":"a\n\"","params":{"中文":"😀","n":-1.5e2,"ok":true}}"#,
        )
        .unwrap();
        assert_eq!(value.get("id").unwrap().as_str(), Some("a\n\""));
        let params = value.get("params").unwrap();
        assert_eq!(params.get("中文").unwrap().as_str(), Some("😀"));
        assert_eq!(params.get("n").unwrap(), &Json::Number("-1.5e2".into()));
        let serialized = value.serialize();
        assert_eq!(Json::parse(&serialized).unwrap(), value);
    }

    #[test]
    fn malformed_line_returns_faulted() {
        let reply = handle_line("{not json", &BackendRegistry::with_builtins());
        let MfpReply::Response(text) = reply else {
            panic!("应返回错误响应");
        };
        let json = Json::parse(&text).unwrap();
        assert_eq!(
            json.get("error").unwrap().get("code").unwrap().as_str(),
            Some("ERR_FAULTED")
        );
    }

    #[test]
    fn initialize_ping_ndjson_roundtrip() {
        let registry = BackendRegistry::with_builtins();

        let MfpReply::Response(init_text) = handle_line(&request("1", "initialize"), &registry)
        else {
            panic!("initialize 必须回复");
        };
        let init = Json::parse(&init_text).unwrap();
        assert_eq!(init.get("jsonrpc").unwrap().as_str(), Some("2.0"));
        assert_eq!(init.get("id").unwrap(), &Json::Number("1".into()));
        let result = init.get("result").unwrap();
        assert_eq!(result.get("name").unwrap().as_str(), Some("mox-llm-studio"));
        assert_eq!(result.get("version").unwrap().as_str(), Some(VERSION));

        let contributes = result.get("contributes").unwrap().as_array().unwrap();
        assert_eq!(contributes.len(), 1);
        assert_eq!(
            contributes[0].get("type").unwrap().as_str(),
            Some("inference-backend")
        );
        assert_eq!(
            contributes[0].get("name").unwrap().as_str(),
            Some("llama.cpp")
        );

        let MfpReply::Response(ping_text) = handle_line(&request("2", "ping"), &registry) else {
            panic!("ping 必须回复");
        };
        let ping = Json::parse(&ping_text).unwrap();
        assert_eq!(ping.get("id").unwrap(), &Json::Number("2".into()));
        assert_eq!(ping.get("result").unwrap().as_str(), Some("pong"));

        assert_eq!(
            handle_line(r#"{"method":"enabled"}"#, &registry),
            MfpReply::Notification
        );
        assert_eq!(
            handle_line(&request("3", "shutdown"), &registry),
            MfpReply::Shutdown
        );
    }

    #[test]
    fn ndjson_event_loop_roundtrips_and_stops_on_shutdown() {
        let input = format!(
            "{}\n{}\n{}\n{}\n",
            request("10", "initialize"),
            request("11", "ping"),
            request("12", "shutdown"),
            request("13", "ping")
        );
        let mut output = Vec::new();
        run(
            std::io::Cursor::new(input.as_bytes()),
            &mut output,
            &BackendRegistry::with_builtins(),
        )
        .unwrap();

        let lines: Vec<String> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(lines.len(), 2, "shutdown 之后不应再有响应");
        let first = Json::parse(&lines[0]).unwrap();
        assert_eq!(first.get("id").unwrap(), &Json::Number("10".into()));
        assert!(first.get("result").unwrap().get("contributes").is_some());
        let second = Json::parse(&lines[1]).unwrap();
        assert_eq!(second.get("id").unwrap(), &Json::Number("11".into()));
        assert_eq!(second.get("result").unwrap().as_str(), Some("pong"));
    }
}
