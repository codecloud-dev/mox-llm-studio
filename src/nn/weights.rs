//! 自研模型权重格式（`.mox`）与内置微模型 —— 零三方依赖。
//!
//! `.mox` 是本引擎自有的权重容器：一个魔数头 + 超参 + 具名张量表。
//! 不读 GGUF、不依赖任何第三方格式，完全由本仓库定义与解析，便于
//! 端侧（Android / WASM）用同一份 Rust 代码加载。
//!
//! 二进制布局（小端）：
//!   magic[8] = "MOXWGT\0\1"
//!   u32 version
//!   u32 n_layers, u32 dim, u32 n_heads, u32 hidden_dim, u32 vocab_size, u32 max_seq
//!   f32 rope_theta, f32 rms_eps
//!   重复 n_tensors 次：u32 name_len + name bytes + u32 rows + u32 cols + rows*cols*f32
//!
//! 内置微模型（`builtin_tiny()`）用确定性 LCG 初始化，让引擎在没有任何
//! 外部模型文件时也能完成一次真实前向与采样（不是 mock、不是造假）。

use super::tensor::{Lcg, Tensor};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;

const MAGIC: &[u8; 8] = b"MOXWGT\0\x01";
const FORMAT_VERSION: u32 = 1;

/// 模型超参（对齐 Llama/Qwen decoder-only 结构）。
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub n_layers: usize,
    pub dim: usize,
    pub n_heads: usize,
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub max_seq: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
}

impl ModelConfig {
    pub fn head_dim(&self) -> usize {
        debug_assert_eq!(self.dim % self.n_heads, 0);
        self.dim / self.n_heads
    }
}

/// 一组具名权重张量。
#[derive(Debug, Clone)]
pub struct Weights {
    pub config: ModelConfig,
    pub tensors: BTreeMap<String, Tensor>,
}

impl Weights {
    /// 取张量，缺失时给出明确错误。
    pub fn get(&self, name: &str) -> Result<&Tensor, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("模型缺少权重张量：{}", name))
    }

    /// 序列化为 `.mox` 字节。
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(MAGIC);
        let c = &self.config;
        put_u32(&mut buf, FORMAT_VERSION);
        put_u32(&mut buf, c.n_layers as u32);
        put_u32(&mut buf, c.dim as u32);
        put_u32(&mut buf, c.n_heads as u32);
        put_u32(&mut buf, c.hidden_dim as u32);
        put_u32(&mut buf, c.vocab_size as u32);
        put_u32(&mut buf, c.max_seq as u32);
        put_f32(&mut buf, c.rope_theta);
        put_f32(&mut buf, c.rms_eps);
        put_u32(&mut buf, self.tensors.len() as u32);
        for (name, t) in &self.tensors {
            let nb = name.as_bytes();
            put_u32(&mut buf, nb.len() as u32);
            buf.extend_from_slice(nb);
            put_u32(&mut buf, t.rows as u32);
            put_u32(&mut buf, t.cols as u32);
            for &v in &t.data {
                put_f32(&mut buf, v);
            }
        }
        buf
    }

    /// 从 `.mox` 字节解析，完整性校验 fail-closed。
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(bytes);
        let magic = r.take(8)?;
        if magic != MAGIC {
            return Err("不是合法的 .mox 权重文件（魔数不符）".into());
        }
        let version = r.u32()?;
        if version != FORMAT_VERSION {
            return Err(format!(".mox 版本 {} 不受支持（当前支持 {}）", version, FORMAT_VERSION));
        }
        let config = ModelConfig {
            n_layers: r.u32()? as usize,
            dim: r.u32()? as usize,
            n_heads: r.u32()? as usize,
            hidden_dim: r.u32()? as usize,
            vocab_size: r.u32()? as usize,
            max_seq: r.u32()? as usize,
            rope_theta: r.f32()?,
            rms_eps: r.f32()?,
        };
        let n_tensors = r.u32()? as usize;
        let mut tensors = BTreeMap::new();
        for _ in 0..n_tensors {
            let name_len = r.u32()? as usize;
            let name = String::from_utf8(r.take(name_len)?.to_vec())
                .map_err(|_| "权重名不是合法 UTF-8".to_string())?;
            let rows = r.u32()? as usize;
            let cols = r.u32()? as usize;
            let count = rows
                .checked_mul(cols)
                .ok_or_else(|| "张量尺寸溢出".to_string())?;
            let mut data = Vec::with_capacity(count);
            for _ in 0..count {
                data.push(r.f32()?);
            }
            tensors.insert(name, Tensor::from_vec(rows, cols, data).unwrap());
        }
        Ok(Self { config, tensors })
    }

    pub fn save(&self, path: &str) -> Result<(), String> {
        let mut f = fs::File::create(path).map_err(|e| format!("创建 {} 失败：{}", path, e))?;
        f.write_all(&self.to_bytes())
            .map_err(|e| format!("写入 {} 失败：{}", path, e))
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("读取 {} 失败：{}", path, e))?;
        Self::from_bytes(&bytes)
    }

    /// 内置微模型：2 层、dim 32、4 头、hidden 64、词表 262。
    /// 权重确定性生成，保证任何平台加载结果一致、可复现。
    pub fn builtin_tiny() -> Self {
        let config = ModelConfig {
            n_layers: 2,
            dim: 32,
            n_heads: 4,
            hidden_dim: 64,
            vocab_size: 256 + 6, // 与 Tokenizer::builtin() 对齐
            max_seq: 128,
            rope_theta: 10000.0,
            rms_eps: 1e-5,
        };
        let mut rng = Lcg::new(20261219);
        let mut tensors = BTreeMap::new();
        tensors.insert("tok_emb".into(), rng.tensor(config.vocab_size, config.dim, 0.02));
        tensors.insert("lm_head".into(), rng.tensor(config.vocab_size, config.dim, 0.02));
        tensors.insert("final_norm".into(), rng.tensor(1, config.dim, 0.02));
        for layer in 0..config.n_layers {
            let p = format!("layer{}.", layer);
            tensors.insert(format!("{}attn_norm", p), rng.tensor(1, config.dim, 0.02));
            tensors.insert(format!("{}wq", p), rng.tensor(config.dim, config.dim, 0.02));
            tensors.insert(format!("{}wk", p), rng.tensor(config.dim, config.dim, 0.02));
            tensors.insert(format!("{}wv", p), rng.tensor(config.dim, config.dim, 0.02));
            tensors.insert(format!("{}wo", p), rng.tensor(config.dim, config.dim, 0.02));
            tensors.insert(format!("{}ffn_norm", p), rng.tensor(1, config.dim, 0.02));
            // gate/up: [hidden_dim, dim] 输入 xn2(dim) → 输出 hidden；
            // down:    [dim, hidden_dim] 输入 h(hidden) → 输出 dim。
            tensors.insert(format!("{}w_gate", p), rng.tensor(config.hidden_dim, config.dim, 0.02));
            tensors.insert(format!("{}w_up", p), rng.tensor(config.hidden_dim, config.dim, 0.02));
            tensors.insert(format!("{}w_down", p), rng.tensor(config.dim, config.hidden_dim, 0.02));
        }
        Self { config, tensors }
    }
}

// ── 小端读写助手 ──────────────────────────────────────────────────────────
fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn put_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "读取越界".to_string())?;
        if end > self.b.len() {
            return Err(format!("权重文件被截断：需要 {} 字节，仅剩 {}", n, self.b.len() - self.pos));
        }
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f32(&mut self) -> Result<f32, String> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_builtin_tiny() {
        let w = Weights::builtin_tiny();
        let bytes = w.to_bytes();
        let w2 = Weights::from_bytes(&bytes).unwrap();
        assert_eq!(w.config, w2.config);
        assert_eq!(w.tensors.len(), w2.tensors.len());
        assert_eq!(w.get("wq").ok(), None); // 层权重带前缀，此名不存在
        assert!(w2.get("layer0.wq").is_ok());
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        assert!(Weights::from_bytes(b"BADMAGICxxxx").is_err());
        let bytes = Weights::builtin_tiny().to_bytes();
        assert!(Weights::from_bytes(&bytes[..bytes.len() - 5]).is_err());
    }

    #[test]
    fn builtin_config_matches_tokenizer_vocab() {
        let w = Weights::builtin_tiny();
        assert_eq!(w.config.vocab_size, 256 + 6);
        assert_eq!(w.config.dim % w.config.n_heads, 0);
    }
}
