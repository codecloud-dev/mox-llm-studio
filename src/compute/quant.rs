//! 权重量化 —— 参考 llama.cpp ggml Q8_0 / Q4_0 与 GPTQ 的对称量化思路，完全自研实现。
//!
//! 支持的量化级别：
//!   - `f32`：原始精度，不量化；
//!   - `q8`：逐行对称 int8，`scale = max_abs / 127`，每权重 1 字节（权重内存 1/4）；
//!   - `q4`：逐行对称 4bit，两权重打包 1 字节，`scale = max_abs / 7`（权重内存 1/8）。
//!
//! 真实收益：推理在 batch=1 时通常是**内存带宽受限**，把权重从 f32 压到 int8/int4
//! 可成倍减少权重读取字节数，从而加速。计算仍是「量化权重 × f32 激活」的点积，
//! 本模块如实按此实现，不虚构"整数算力"收益。
//!
//! 零三方依赖、纯 Rust、可单测、可测精度误差。

use crate::nn::tensor::Tensor;

/// 量化级别。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantKind {
    #[default]
    F32,
    Q8,
    Q4,
}

impl QuantKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "none" | "fp32" => Ok(Self::F32),
            "q8" | "int8" | "q8_0" => Ok(Self::Q8),
            "q4" | "int4" | "q4_0" => Ok(Self::Q4),
            _ => Err(format!("未知量化级别 '{}'，可用：f32 / q8 / q4", s)),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
        }
    }

    /// 每权重字节数（f32 用 4 表示对比）。
    pub fn bytes_per_weight(&self) -> f32 {
        match self {
            Self::F32 => 4.0,
            Self::Q8 => 1.0,
            Self::Q4 => 0.5,
        }
    }

    /// 相对 f32 的压缩倍数。
    pub fn compression(&self) -> f32 {
        4.0 / self.bytes_per_weight()
    }
}

/// 量化后的二维张量（行主序）。
#[derive(Debug, Clone)]
pub struct QuantizedTensor {
    pub rows: usize,
    pub cols: usize,
    pub kind: QuantKind,
    /// 量化字节：Q8 每权重 1 字节（i8 的位模式）；Q4 每 2 权重 1 字节。
    pub data: Vec<u8>,
    /// 逐行 scale。
    pub scales: Vec<f32>,
}

impl QuantizedTensor {
    /// 把 f32 张量量化到目标级别。F32 级别仍返回 q8 容器外的原样数据由调用方处理；
    /// 这里对 F32 直接抛错，避免误用（调用方应先判断 kind）。
    pub fn quantize(t: &Tensor, kind: QuantKind) -> Result<Self, String> {
        match kind {
            QuantKind::F32 => Err("F32 无需量化，直接使用原 Tensor".into()),
            QuantKind::Q8 => Ok(Self::quantize_q8(t)),
            QuantKind::Q4 => Ok(Self::quantize_q4(t)),
        }
    }

    fn quantize_q8(t: &Tensor) -> Self {
        let mut data = Vec::with_capacity(t.rows * t.cols);
        let mut scales = Vec::with_capacity(t.rows);
        for r in 0..t.rows {
            let row = t.row(r);
            let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
            for &v in row {
                let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
                data.push(q as u8);
            }
            scales.push(scale);
        }
        Self {
            rows: t.rows,
            cols: t.cols,
            kind: QuantKind::Q8,
            data,
            scales,
        }
    }

    fn quantize_q4(t: &Tensor) -> Self {
        let bytes_per_row = t.cols.div_ceil(2);
        let mut data = Vec::with_capacity(t.rows * bytes_per_row);
        let mut scales = Vec::with_capacity(t.rows);
        for r in 0..t.rows {
            let row = t.row(r);
            let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 };
            // 逐字节打包两个 4bit（有符号 -7..7 存为 0..14 的低 4 位偏移）。
            let mut j = 0;
            while j < t.cols {
                let a = (row[j] / scale).round().clamp(-7.0, 7.0) as i8;
                let b = if j + 1 < t.cols {
                    (row[j + 1] / scale).round().clamp(-7.0, 7.0) as i8
                } else {
                    0
                };
                let packed = ((a & 0x0f) as u8) | (((b & 0x0f) as u8) << 4);
                data.push(packed);
                j += 2;
            }
            scales.push(scale);
        }
        Self {
            rows: t.rows,
            cols: t.cols,
            kind: QuantKind::Q4,
            data,
            scales,
        }
    }

    /// 把某行的量化值反量化到 `out`（长度 = cols）。
    #[inline]
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        let scale = self.scales[r];
        match self.kind {
            QuantKind::Q8 => {
                let base = r * self.cols;
                for (c, o) in out.iter_mut().enumerate() {
                    let q = self.data[base + c] as i8 as f32;
                    *o = q * scale;
                }
            }
            QuantKind::Q4 => {
                let bpr = self.cols.div_ceil(2);
                let base = r * bpr;
                for (c, o) in out.iter_mut().enumerate() {
                    let byte = self.data[base + c / 2];
                    let raw = if c % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                    let q = if raw > 7 { raw as i8 - 16 } else { raw as i8 };
                    *o = q as f32 * scale;
                }
            }
            QuantKind::F32 => unreachable!("F32 不进入量化容器"),
        }
    }

    /// 完整反量化为 f32 张量（用于精度校验与回退）。
    pub fn dequantize(&self) -> Tensor {
        let mut data = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.dequantize_row(r, &mut data[r * self.cols..(r + 1) * self.cols]);
        }
        Tensor::from_vec(self.rows, self.cols, data).expect("尺寸匹配")
    }

    /// 量化权重 × 向量：逐行反量化后点积（= 原 matvec 的量化近似）。
    pub fn matvec(&self, v: &[f32]) -> Result<Vec<f32>, String> {
        if self.cols != v.len() {
            return Err(format!(
                "量化张量×向量维度不匹配：{}x{} × vec[{}]",
                self.rows, self.cols, v.len()
            ));
        }
        let mut out = vec![0.0f32; self.rows];
        let mut row = vec![0.0f32; self.cols];
        for (r, o) in out.iter_mut().enumerate() {
            self.dequantize_row(r, &mut row);
            *o = row.iter().zip(v).map(|(a, b)| a * b).sum();
        }
        Ok(out)
    }

    /// 实际占用字节数。
    pub fn memory_bytes(&self) -> usize {
        self.data.len() + self.scales.len() * 4
    }

    /// 等价 f32 张量的字节数。
    pub fn f32_bytes(&self) -> usize {
        self.rows * self.cols * 4
    }
}

/// 计算量化相对 f32 的均值绝对误差（用于 bench/文档展示）。
pub fn mean_abs_error(a: &Tensor, b: &Tensor) -> f32 {
    if a.data.len() != b.data.len() || a.data.is_empty() {
        return 0.0;
    }
    let sum: f32 = a
        .data
        .iter()
        .zip(b.data.iter())
        .map(|(x, y)| (x - y).abs())
        .sum();
    sum / a.data.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tensor() -> Tensor {
        let data = (0..64).map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0).collect();
        Tensor::from_vec(8, 8, data).unwrap()
    }

    #[test]
    fn q8_roundtrip_precision() {
        let t = sample_tensor();
        let q = QuantizedTensor::quantize(&t, QuantKind::Q8).unwrap();
        let back = q.dequantize();
        assert!(mean_abs_error(&t, &back) < 0.01, "Q8 误差应在 1% 量级");
        assert_eq!(q.memory_bytes() as f32, q.f32_bytes() as f32 / 4.0 + 8.0 * 4.0);
    }

    #[test]
    fn q4_roundtrip_precision() {
        let t = sample_tensor();
        let q = QuantizedTensor::quantize(&t, QuantKind::Q4).unwrap();
        let back = q.dequantize();
        assert!(mean_abs_error(&t, &back) < 0.05, "Q4 误差应在 5% 量级");
    }

    #[test]
    fn quantized_matvec_close_to_f32() {
        let t = sample_tensor();
        let v: Vec<f32> = (0..8).map(|i| i as f32 / 10.0).collect();
        let expect = t.matvec(&v).unwrap();
        for kind in [QuantKind::Q8, QuantKind::Q4] {
            let q = QuantizedTensor::quantize(&t, kind).unwrap();
            let got = q.matvec(&v).unwrap();
            let tol = if kind == QuantKind::Q8 { 0.05 } else { 0.2 };
            for (a, b) in expect.iter().zip(got.iter()) {
                assert!((a - b).abs() < tol, "{:?} 点积偏差过大", kind);
            }
        }
    }

    #[test]
    fn compression_ratio() {
        assert_eq!(QuantKind::Q8.compression(), 4.0);
        assert_eq!(QuantKind::Q4.compression(), 8.0);
        assert!(QuantKind::parse("int8").unwrap() == QuantKind::Q8);
        assert!(QuantKind::parse("bad").is_err());
    }
}
