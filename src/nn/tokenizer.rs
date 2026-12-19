//! 自研 BPE 分词器 —— 零三方依赖。
//!
//! 支持两件事：
//!   1. 加载词表（每行一个 token，可含转义字节）与 BPE 合并规则；
//!   2. 对输入 UTF-8 文本做 byte-level BPE 编码，输出 token id 序列；
//!      反向 decode 把 id 序列还原为文本。
//!
//! byte-level BPE 是 GPT-2 / Llama 系分词器的共同底座：先把字节映射到
//! 可见 token，再按 merges 规则迭代合并相邻对。这样任何 UTF-8 文本都能
//! 无损编码（不会有 UNK），适合端侧离线运行。
//!
//! 内置微模型用一份最小词表（单字节 + 少量常见合并），保证无外部文件也能
//! 真跑；加载真实模型时可用 [`Tokenizer::from_files`] 读 vocab/merges。

use std::collections::HashMap;
use std::fs;

/// 一个 BPE 分词器。
#[derive(Debug, Clone)]
pub struct Tokenizer {
    /// token 字节串 → id。
    vocab: HashMap<Vec<u8>, u32>,
    /// id → token 字节串。
    id_to_token: Vec<Vec<u8>>,
    /// 合并优先级：(左 token, 右 token) → rank，rank 越小越先合并。
    merges: HashMap<(u32, u32), u32>,
}

impl Tokenizer {
    /// 从内存构造（用于内置微模型与单测）。
    pub fn new(tokens: Vec<Vec<u8>>, merges: Vec<(u32, u32)>) -> Self {
        let mut vocab = HashMap::new();
        for (id, tok) in tokens.iter().enumerate() {
            vocab.insert(tok.clone(), id as u32);
        }
        let mut merge_map = HashMap::new();
        for (rank, (a, b)) in merges.into_iter().enumerate() {
            merge_map.insert((a, b), rank as u32);
        }
        Self {
            vocab,
            id_to_token: tokens,
            merges: merge_map,
        }
    }

    /// 从文件加载：`vocab.txt` 每行一个 token（支持 `\n` `\r` `\t` 与
    /// `\xNN` 十六进制转义），`merges.txt` 每行 `A B`（两个 token）。
    pub fn from_files(vocab_path: &str, merges_path: &str) -> Result<Self, String> {
        let vocab_txt = fs::read_to_string(vocab_path)
            .map_err(|e| format!("读取词表 {} 失败：{}", vocab_path, e))?;
        let merges_txt = fs::read_to_string(merges_path)
            .map_err(|e| format!("读取合并规则 {} 失败：{}", merges_path, e))?;

        let mut tokens = Vec::new();
        for line in vocab_txt.lines() {
            if line.is_empty() {
                continue;
            }
            tokens.push(unescape(line));
        }
        let vocab: HashMap<Vec<u8>, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();

        let mut merges = Vec::new();
        for line in merges_txt.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with("#") {
                continue;
            }
            let mut parts = line.split_whitespace();
            let a = parts.next().and_then(|s| vocab.get(&unescape(s)));
            let b = parts.next().and_then(|s| vocab.get(&unescape(s)));
            if let (Some(&a), Some(&b)) = (a, b) {
                merges.push((a, b));
            }
        }
        Ok(Self::new(tokens, merges))
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// 取某 id 的 token 字节串。
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.id_to_token.get(id as usize).map(Vec::as_slice)
    }

    /// 单字节 token 的 id（byte-level BPE 的起始单元）。
    fn byte_token(&self, byte: u8) -> Option<u32> {
        self.vocab.get(&vec![byte]).copied()
    }

    /// 编码：字节序列 → token id 序列。
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut ids: Vec<u32> = Vec::new();
        for &byte in text.as_bytes() {
            let id = self
                .byte_token(byte)
                .ok_or_else(|| format!("词表缺少字节 token 0x{:02X}", byte))?;
            ids.push(id);
        }
        // 迭代合并：每轮找 rank 最小（最优）的相邻对合并，直到没有可合并项。
        loop {
            let mut best: Option<(u32, usize, u32)> = None; // (rank, pos, new_id)
            for i in 0..ids.len().saturating_sub(1) {
                if let Some(&rank) = self.merges.get(&(ids[i], ids[i + 1])) {
                    if best.map_or(true, |(br, _, _)| rank < br) {
                        // 合并后的 token 必须存在于词表。
                        let mut merged = self.id_to_token[ids[i] as usize].clone();
                        merged.extend_from_slice(&self.id_to_token[ids[i + 1] as usize]);
                        if let Some(&new_id) = self.vocab.get(&merged) {
                            best = Some((rank, i, new_id));
                        }
                    }
                }
            }
            match best {
                Some((_, pos, new_id)) => {
                    ids[pos] = new_id;
                    ids.remove(pos + 1);
                }
                None => break,
            }
        }
        Ok(ids)
    }

    /// 解码：token id 序列 → UTF-8 文本（无效字节用替换字符）。
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(tok) = self.id_to_token.get(id as usize) {
                bytes.extend_from_slice(tok);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// 内置最小词表：0..255 为单字节，随后若干常见双字节合并。
    /// 用于无外部权重时的引擎自测（真实生成，不是 mock）。
    pub fn builtin() -> Self {
        let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        let mut merges = Vec::new();
        // 预置几个 ASCII 双字节合并，让 BPE 逻辑在自测里真正生效。
        for pair in [b"th", b"he", b"lo", b"in", b" a", b"is"] {
            tokens.push(vec![pair[0], pair[1]]);
            merges.push((pair[0] as u32, pair[1] as u32));
        }
        Self::new(tokens, merges)
    }
}

/// 反转义 `\n` `\r` `\t` `\\` `\xNN`。
fn unescape(s: &str) -> Vec<u8> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'n' => {
                    out.push(b'\n');
                    i += 2;
                }
                b'r' => {
                    out.push(b'\r');
                    i += 2;
                }
                b't' => {
                    out.push(b'\t');
                    i += 2;
                }
                b'\\' => {
                    out.push(b'\\');
                    i += 2;
                }
                b'x' if i + 3 < bytes.len() => {
                    let hex = &s[i + 2..i + 4];
                    if let Ok(v) = u8::from_str_radix(hex, 16) {
                        out.push(v);
                    }
                    i += 4;
                }
                other => {
                    out.push(other);
                    i += 2;
                }
            }
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_roundtrip_ascii() {
        let tk = Tokenizer::builtin();
        let ids = tk.encode("hello").unwrap();
        let text = tk.decode(&ids);
        assert_eq!(text, "hello");
    }

    #[test]
    fn builtin_roundtrip_utf8() {
        let tk = Tokenizer::builtin();
        let ids = tk.encode("中文 abc").unwrap();
        assert_eq!(tk.decode(&ids), "中文 abc");
    }

    #[test]
    fn builtin_bpe_merges_common_pairs() {
        let tk = Tokenizer::builtin();
        // "the" 含 th + he 合并，token 数应少于 3 个字节。
        let ids = tk.encode("the").unwrap();
        assert!(ids.len() < 3, "BPE 应合并 th/he，实际 {} 个 token", ids.len());
    }

    #[test]
    fn unescape_handles_hex() {
        assert_eq!(unescape("\\x41\\n"), vec![b'A', b'\n']);
    }

    #[test]
    fn vocab_size_is_256_plus_merges() {
        assert_eq!(Tokenizer::builtin().vocab_size(), 256 + 6);
    }
}
