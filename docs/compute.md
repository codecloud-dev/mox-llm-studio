# 多设备计算架构（0.4.0）

mox-llm-studio 的内核始终自研、零三方依赖，但"自研"不等于"闭门造车"。本文说明
0.4.0 的多设备计算架构：**参考了哪些成熟引擎的设计、我们如何自研实现、以及比它们
多了哪些选项与创新**。

## 1. 设计立场

- **内核自研**：张量算子、分词、前向、采样、权重格式、计算后端、HTTP 服务全部用
  Rust 标准库手写，Cargo 依赖表为空，不 fork 任何外部引擎进程。
- **博采众长**：坦然参考成熟引擎的架构思想与参数设计，但**不引入其代码、不挂其运行库**。
  参考的是"怎么做"，产出的是完全自主、可控可改的实现。
- **更多选项**：目标是提供比单一引擎更多的设备、量化、调度、参数与用法。

## 2. 参考来源（致意与对照）

| 参考对象 | 参考的设计点 | 我们的自研实现 | 差异/创新 |
| --- | --- | --- | --- |
| **candle** (HF) | `Device` 枚举抽象（CPU/Cuda/Metal） | `compute/device.rs` 的 `Device` + 探测 + 解析 | 增加 `Hybrid` 异构设备与 `software` 诚实标注；`auto` 带理由 |
| **ggml / llama.cpp** | backend 接口、Q8_0/Q4_0 块量化 | `backend.rs` 的 `ComputeBackend` trait、`quant.rs` 逐行对称 Q8/Q4 | 逐行 scale 简化实现、精度可测；量化权重与后端解耦，任意后端可消费 |
| **ONNX Runtime** | ExecutionProvider 可插拔执行 | `ComputeBackend` trait + `build_backend()` 工厂 | 用 trait object 实现零依赖可插拔，真实硬件后端实现同一 trait 即可接入 |
| **llama.cpp** | `--n-gpu-layers` 层切分 | `scheduler.rs` 的 `LayerPlan` + 四种策略 | 除 first 外新增 last/interleave/even 三种策略，可按需均衡负载 |
| **SIMD 通用实践** | 4 路循环展开、缓存友好遍历 | `backend.rs` 的 4 路展开点积 + `chunks_mut` 行分片 | 纯安全 Rust（无 unsafe），编译器自动向量化，可编到 WASM/Android |
| **vLLM / 主流推理栈** | 吞吐优先、KV cache 复用 | `nn/model.rs` 的 KV cache + 预填充/解码分离 | 保持零依赖的同时支持逐 token 复用 |

## 3. 架构分层

```
Model::forward_token（nn/model.rs）
        │  mv(name, v, layer) 统一分派
        ▼
ComputeContext（compute/context.rs）
  ├─ backend: Box<dyn ComputeBackend>   ← 可插拔执行
  ├─ qw: BTreeMap<String, QuantizedTensor>  ← 可选量化权重
  └─ stats: Mutex<ComputeStats>         ← 真实算子计数
        │
        ▼
ComputeBackend trait（compute/backend.rs）
  ├─ CpuBackend    : 多线程行分片 + 4 路展开点积
  ├─ GpuBackend    : 软件 SIMT（多线程 warp 模拟 GPU 并行语义）
  └─ HybridBackend : 按 LayerPlan 逐层分派到 GPU/CPU
```

- `Model` 可选持有 `ComputeContext`；无上下文时走原始单路径（向后兼容）。
- 所有矩阵乘都经 `mv()` 分派，因此设备/量化/异构对模型前向完全透明。
- `lm_head` 不属于任何 Transformer 层，用 `n_layers` 作哨兵，异构下落在 CPU。

## 4. 设备与诚实标注

`moxllm devices` 只报告**真实探测依据**：

- **CPU**：始终可用，逻辑核数来自 `std::thread::available_parallelism()`。
- **CUDA**：探测 `/dev/nvidia*` 或 `CUDA_VISIBLE_DEVICES`。
- **Vulkan**：探测 `/dev/dri/renderD*`。
- **WebGPU**：由 `MOX_LLM_WEBGPU=1` 显式声明。
- **Metal**：仅 macOS。
- **software-gpu**：软件 SIMT 路径，**明确标注为 `software`，不冒充硬件加速**。

探测不到 GPU 时，`auto` 建议 CPU 路径；用户可用 `--device` 强制覆盖。

> **当前沙箱无真实 GPU**：`--device cuda/vulkan/webgpu/metal` 实际走软件 SIMT 路径
> （统计归入 GPU 路径，但设备信息里如实标注）。接入真实硬件后端只需实现
> `ComputeBackend` trait 并启用对应 feature，**上层模型前向无需改动**。

## 5. 量化：收益与边界

- **Q8**：逐行对称 int8，每权重 1 字节（权重内存 1/4），`scale = max_abs/127`。
- **Q4**：逐行对称 4bit，两权重打包 1 字节（权重内存 1/8），`scale = max_abs/7`。
- 计算仍是"量化权重 × f32 激活"的点积，逐行反量化后累加；**不虚构整数算力收益**。

**真实收益来自内存带宽**：batch=1 推理通常内存带宽受限，压缩权重能成倍减少
读取字节数。但在内置微模型（dim=32）上，模型太小、反量化开销大于带宽节省，
`bench` 会显示量化略慢——这是正常现象，大模型上才会体现优势。

精度：Q8 平均绝对误差 < 1%，Q4 < 5%（见 `quant.rs` 单测）。

## 6. 异构协同

`--device hybrid:cuda:8` 把 8 层卸载到 GPU，其余留在 CPU，**两种设备同时参与**。
切分策略：

| 策略 | 含义 | 适用 |
| --- | --- | --- |
| `first` | 前 N 层 GPU | 显存受限、常规卸载 |
| `last` | 后 N 层 GPU | 末层 logits 计算重，放 GPU 收益高 |
| `interleave` | 奇偶交替 | 均衡 CPU/GPU 负载 |
| `even` | 均匀间隔 | 避免连续层集中在单设备 |

`bench` 输出的 `matvec[GPU133 CPU152]` 即真实的两条路径调用计数。

## 7. 参数与用法（比第三方更多）

| 参数 | 取值 | 环境变量 |
| --- | --- | --- |
| `--device` | cpu/cuda/vulkan/webgpu/metal/hybrid[:api[:N]]/auto | `MOX_LLM_DEVICE` |
| `--quant` | f32/q8/q4 | `MOX_LLM_QUANT` |
| `--gpu-layers` | N（异构卸载层数） | `MOX_LLM_GPU_LAYERS` |
| `--split` | first/last/interleave/even | `MOX_LLM_SPLIT` |
| `--threads` | N（0=自动） | `MOX_LLM_THREADS` |
| `--seed` | N（确定性复现） | `MOX_LLM_SEED` |

命令：`smoke` / `run` / `serve` / `devices` / `bench` / `help` / `--version`。

## 8. 接入真实 GPU 后端

实现 `ComputeBackend` trait 即可，无需改动 `nn/model.rs`：

```rust
impl ComputeBackend for MyCudaBackend {
    fn name(&self) -> String { "CUDA 真实后端".into() }
    fn kind(&self) -> BackendKind { BackendKind::Gpu }
    fn lanes(&self) -> usize { /* 设备 SM 数 */ }
    fn matvec(&self, w, v, layer, qw, stats) -> Result<Vec<f32>, String> {
        // 调用真实 CUDA kernel；统计写入 stats
    }
}
```

然后在 `compute/backend.rs::build_backend()` 里按 feature 分支构造即可。
接口与软件 SIMT 后端一致，上层完全透明。
