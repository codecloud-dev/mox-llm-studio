# `.mox` 权重格式规范

> mox-llm-studio 自研权重格式。magic `MOXWGT\0\x01`，纯 Rust 标准库读写，零三方依赖。
> 对应实现：`src/nn/weights.rs`。

## 1. 设计目标

- **自有可控**：不依赖 GGUF / safetensors / ONNX 等外部格式，字段与版本由本项目定义；
- **自描述**：文件头携带全部超参，加载器读一个文件即可重建模型结构；
- **具名张量**：张量以字符串键索引（如 `0.w_q`、`2.ffn.w_down`），便于校验与调试；
- **可复现**：内置微模型由固定 seed 生成，测试零网络、零外部模型文件。

## 2. 文件布局

所有整数均为**小端序（little-endian）**，浮点数按 IEEE-754 `f32` 存储。

```
┌────────────────────────────────────────────┐
│ magic: 8 bytes = "MOXWGT\0\x01"            │
├────────────────────────────────────────────┤
│ version: u32                                │  = 1
├────────────────────────────────────────────┤
│ 超参（全部 u32，除 float 两项）             │
│   n_layers      : u32                       │
│   dim           : u32                       │
│   n_heads       : u32                       │
│   hidden_dim    : u32                       │
│   vocab_size    : u32                       │
│   max_seq       : u32                       │
│   rope_theta    : f32                       │
│   rms_eps       : f32                       │
├────────────────────────────────────────────┤
│ 张量数量: u32                               │
├────────────────────────────────────────────┤
│ 重复 N 次（每个张量）：                     │
│   name_len  : u32                           │
│   name      : name_len bytes (UTF-8)        │
│   rows      : u32                           │
│   cols      : u32                           │
│   data      : rows * cols * 4 bytes (f32)   │
└────────────────────────────────────────────┘
```

## 3. 张量命名约定

对第 `i` 层（`i` 从 0 开始）：

| 键 | 形状 | 用途 |
| --- | --- | --- |
| `{i}.w_q` | `[dim, dim]` | Query 投影 |
| `{i}.w_k` | `[n_kv_heads*head_dim, dim]` | Key 投影（GQA） |
| `{i}.w_v` | `[n_kv_heads*head_dim, dim]` | Value 投影（GQA） |
| `{i}.w_o` | `[dim, dim]` | 注意力输出投影 |
| `{i}.w_gate` | `[hidden_dim, dim]` | FFN gate |
| `{i}.w_up` | `[hidden_dim, dim]` | FFN up |
| `{i}.w_down` | `[dim, hidden_dim]` | FFN down |
| `tok_emb` | `[vocab_size, dim]` | 词嵌入 |
| `rms_att` / `rms_ffn` / `rms_final` | `[dim]`（存为 `[1, dim]`） | RMSNorm 缩放 |
| `lm_head` | `[vocab_size, dim]` | 输出投影（可与 `tok_emb` 共享） |

## 4. 前向数据流

```
token id
  → tok_emb[token]                    (Embedding)
  → for each layer i:
      rms_att → w_q → w_k → w_v      (RMSNorm + QKV)
      RoPE(q, k, pos)
      多头注意力(q, k, v, KV cache)
      w_o → 残差相加
      rms_ffn → w_gate/w_up → SiLU → w_down → 残差相加
  → rms_final → lm_head → logits[vocab]
  → Sampler(temperature/top-k/top-p/min-p/repeat-penalty, seed)
  → next token id
```

## 5. 内置微模型

`Weights::builtin_tiny()` 由 seed `20261219` 确定性生成，参数：

| 超参 | 值 |
| --- | --- |
| n_layers | 2 |
| dim | 32 |
| n_heads | 4 |
| hidden_dim | 64 |
| vocab_size | 262（256 字节 + 6 合并） |
| max_seq | 128 |

用途：冒烟测试、`moxllm run` 联调、HTTP 端点验证。它不产生有意义的自然语言，但会真实跑完整个前向与采样链路（非 mock）。

## 6. 读写示例（Rust）

```rust
use mox_llm_studio::nn::weights::Weights;

// 保存
let w = Weights::builtin_tiny();
w.save("tiny.mox")?;

// 加载
let w = Weights::load("tiny.mox")?;
assert_eq!(w.config.vocab_size, 262);
```

## 7. 版本兼容

- `version = 1`：当前版本。
- 加载器遇到未知 version 应明确报错，不静默读取（避免误判张量布局）。
- 超参变更需递增 version，并在本文件记录差异。
