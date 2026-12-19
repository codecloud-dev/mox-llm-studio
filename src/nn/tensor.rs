//! 自研张量内核 —— 零三方依赖，纯 Rust 手写。
//!
//! 这是 mox-llm-studio 推理引擎的最底层：所有算子（矩阵乘、归一化、激活、
//! 位置编码、采样 logits 处理）都用 `Vec<f32>` 行主序实现，不调用任何
//! BLAS / llama.cpp / ONNX 等第三方库。既能在桌面 CPU 跑，也能编到
//! Android / WebAssembly（纯计算、无系统调用）。
//!
//! 设计取舍：
//!   - 只用二维矩阵（行主序 [rows, cols]）与一维向量，覆盖 decoder-only
//!     Transformer 的全部运算，避免引入通用 n 维张量的复杂度。
//!   - matmul 用缓存友好的 i-k-j 循环，单线程即可；多线程在 engine 层按
//!     行分片（本模块保持纯函数、可单测）。
//!   - 数值稳定：softmax 减最大值、RMSNorm 加 eps、RoPE 用 f32 三角函数。

use std::fmt;

/// 行主序二维张量。
#[derive(Clone, PartialEq)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor[{}x{}]", self.rows, self.cols)
    }
}

impl Tensor {
    /// 全零张量。
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            data: vec![0.0; rows * cols],
            rows,
            cols,
        }
    }

    /// 由行主序数据构造，尺寸不符返回 None。
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Option<Self> {
        if rows * cols != data.len() {
            return None;
        }
        Some(Self { data, rows, cols })
    }

    /// 取 (row, col) 元素。
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> f32 {
        self.data[row * self.cols + col]
    }

    /// 取第 row 行的切片。
    #[inline]
    pub fn row(&self, row: usize) -> &[f32] {
        &self.data[row * self.cols..(row + 1) * self.cols]
    }

    /// 取第 row 行的可变切片。
    #[inline]
    pub fn row_mut(&mut self, row: usize) -> &mut [f32] {
        let c = self.cols;
        &mut self.data[row * c..(row + 1) * c]
    }

    /// 矩阵乘：self [m,k] × rhs [k,n] → [m,n]。
    /// i-k-j 顺序保证 rhs 行连续访问，对缓存友好。
    pub fn matmul(&self, rhs: &Tensor) -> Result<Tensor, String> {
        if self.cols != rhs.rows {
            return Err(format!(
                "矩阵乘维度不匹配：{}x{} × {}x{}",
                self.rows, self.cols, rhs.rows, rhs.cols
            ));
        }
        let (m, k, n) = (self.rows, self.cols, rhs.cols);
        let mut out = Tensor::zeros(m, n);
        for i in 0..m {
            let a_row = &self.data[i * k..(i + 1) * k];
            let o_row = &mut out.data[i * n..(i + 1) * n];
            for p in 0..k {
                let a = a_row[p];
                if a == 0.0 {
                    continue;
                }
                let b_row = &rhs.data[p * n..(p + 1) * n];
                for j in 0..n {
                    o_row[j] += a * b_row[j];
                }
            }
        }
        Ok(out)
    }

    /// 矩阵×向量：self [m,k] × v [k] → [m]。
    pub fn matvec(&self, v: &[f32]) -> Result<Vec<f32>, String> {
        if self.cols != v.len() {
            return Err(format!(
                "矩阵×向量维度不匹配：{}x{} × vec[{}]",
                self.rows, self.cols, v.len()
            ));
        }
        let mut out = vec![0.0; self.rows];
        for i in 0..self.rows {
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            let mut sum = 0.0;
            for p in 0..self.cols {
                sum += row[p] * v[p];
            }
            out[i] = sum;
        }
        Ok(out)
    }
}

/// softmax（减最大值保证数值稳定），输出概率和为 1。
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut out = Vec::with_capacity(logits.len());
    let mut sum = 0.0;
    for &x in logits {
        let e = (x - max).exp();
        out.push(e);
        sum += e;
    }
    if sum > 0.0 {
        for p in &mut out {
            *p /= sum;
        }
    }
    out
}

/// RMSNorm：out = x / sqrt(mean(x²) + eps) * weight。
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut ss = 0.0;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter()
        .zip(weight.iter())
        .map(|(v, w)| v * scale * w)
        .collect()
}

/// SiLU (Swish) 激活：x * sigmoid(x)。
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// 旋转位置编码 RoPE：对 q/k 向量按 head 内相邻两维成对旋转。
/// `head_dim` 为一个注意力头的维度，`pos` 为 token 位置。
pub fn rope(x: &mut [f32], head_dim: usize, pos: usize) {
    for head in 0..(x.len() / head_dim) {
        let base = head * head_dim;
        for i in (0..head_dim).step_by(2) {
            // theta_i = pos * base^(-i/head_dim)，base=10000 为 RoPE 标准取值。
            let freq = 1.0 / 10000.0_f32.powf(i as f32 / head_dim as f32);
            let angle = pos as f32 * freq;
            let (cos, sin) = (angle.cos(), angle.sin());
            let a = x[base + i];
            let b = x[base + i + 1];
            x[base + i] = a * cos - b * sin;
            x[base + i + 1] = a * sin + b * cos;
        }
    }
}

/// 确定性伪随机数（LCG），用于内置微模型权重初始化，保证可复现、可单测。
pub struct Lcg {
    state: u64,
}

impl Lcg {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// 返回 [-1, 1] 区间的 f32。
    pub fn next_f32(&mut self) -> f32 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = ((self.state >> 33) as f32) / (u32::MAX as f32);
        v * 2.0 - 1.0
    }

    /// 生成正态分布近似（12 次均匀采样之和，中心极限定理）。
    pub fn next_normal(&mut self) -> f32 {
        let mut s = 0.0;
        for _ in 0..12 {
            s += self.next_f32();
        }
        s / 2.0
    }

    pub fn tensor(&mut self, rows: usize, cols: usize, scale: f32) -> Tensor {
        let data = (0..rows * cols)
            .map(|_| self.next_normal() * scale)
            .collect();
        Tensor::from_vec(rows, cols, data).expect("尺寸匹配")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_correct() {
        let a = Tensor::from_vec(2, 3, vec![1., 2., 3., 4., 5., 6.]).unwrap();
        let b = Tensor::from_vec(3, 2, vec![7., 8., 9., 10., 11., 12.]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.data, vec![58., 64., 139., 154.]);
    }

    #[test]
    fn matmul_dimension_guard() {
        let a = Tensor::zeros(2, 3);
        let b = Tensor::zeros(2, 3);
        assert!(a.matmul(&b).is_err());
    }

    #[test]
    fn matvec_correct() {
        let a = Tensor::from_vec(2, 2, vec![1., 2., 3., 4.]).unwrap();
        assert_eq!(a.matvec(&[5., 6.]).unwrap(), vec![17., 39.]);
    }

    #[test]
    fn softmax_sums_to_one_and_stable() {
        let p = softmax(&[1000.0, 1001.0, 1002.0]);
        let sum: f32 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(p[2] > p[1] && p[1] > p[0]);
    }

    #[test]
    fn rmsnorm_and_silu() {
        let y = rmsnorm(&[1.0, 2.0, 3.0, 4.0], &[1.0; 4], 1e-5);
        assert_eq!(y.len(), 4);
        assert!(silu(0.0).abs() < 1e-9);
        assert!(silu(2.0) > 1.0);
    }

    #[test]
    fn rope_is_reversible_at_zero_and_deterministic() {
        let mut x = vec![1.0, 0.0, 0.0, 1.0];
        rope(&mut x, 2, 0);
        // pos=0 → angle=0 → 恒等变换
        assert_eq!(x, vec![1.0, 0.0, 0.0, 1.0]);
        let mut y = vec![1.0, 0.0, 0.0, 1.0];
        rope(&mut y, 2, 1);
        assert_ne!(y, x);
    }

    #[test]
    fn lcg_deterministic() {
        let mut a = Lcg::new(42);
        let mut b = Lcg::new(42);
        for _ in 0..10 {
            assert_eq!(a.next_f32(), b.next_f32());
        }
    }
}
