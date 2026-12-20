# 端侧部署形态（0.4.0.0100）

mox-llm-studio 是 MoX **自己研发的、内置的、零第三方依赖**推理引擎：张量算子、分词、前向、采样、权重格式、计算后端、HTTP 服务全部用 Rust 标准库手写。端侧部署指把它以静态库 / 进程内引擎的形式集成进 moxsh-terminal（Android）、桌面 Tauri 或 WebAssembly，**数据不出设备、零 Key、不 fork 任何外部引擎进程**。

"自研"不等于"闭门造车"：本文中的设备抽象、层切分、量化等设计坦然参考 candle / ggml / ONNX / llama.cpp 的成熟思路，但**每一行代码都是自己写的、不引入任何第三方 crate**。目标是在端侧提供比单一引擎**更多设备、更多量化档、更多异构策略、更多参数与用法**。

## 1. 部署拓扑

- 引擎以 `rlib` 静态链接进宿主，`moxllm serve` 起的是**本进程内**的自研引擎 + 纯 std HTTP/1.1 服务，没有 `Command::new("llama-server")`。
- moxsh-terminal 侧只需填 `http://127.0.0.1:8080/v1`，模型名 `mox-tiny-builtin`（或加载的 `.mox`），API Key 留空。
- 内核 / 分词 / 采样 / 权重 / 计算后端 / HTTP / CLI 解析全部标准库实现，`cargo test` 零网络，便于同一份内核多端复用。

## 2. Android ARM64 NEON 快速路径

- 热点算子（`src/nn/tensor.rs` 的 `matvec`、`src/compute/backend.rs` 的 **4 路循环展开点积 + `chunks_mut` 行分片**）全部是**纯安全 Rust**：无 `unsafe`、无手写 intrinsic、无 simde / ndk 三方 crate。
- 交叉编译 `cargo build --release --target aarch64-linux-android` 时，rustc/LLVM 会把 4 路展开自动向量化为 NEON 的乘加指令；**参考的是 ggml / llama.cpp 的 NEON kernel 思路，产出的是编译器自动向量化的安全实现**。
- 线程数来自 `std::thread::available_parallelism()`，大核调度交给 Android 调度器，内核只负责行分片，不持有常驻后台线程。
- 验证：`moxllm smoke --device cpu --threads 4`，在 arm64 真机上跑内置微模型，真实前向 + 采样（非 mock）。

## 3. CPU-only 快速路径（端侧默认落点）

- 端侧默认 `--device cpu`：多线程 `std::thread::scope` 行分片 + 4 路展开点积，batch=1 解码低延迟，无 GPU 也能跑满多核。
- `moxllm devices` 输出 CPU 为 `kind=cpu`、`available=true`，detail 给出**真实逻辑核数与分片方式**——只报告探测依据，不臆测。
- `resolve_auto()` 在无真实 GPU 时明确建议 CPU 并附理由，用户可随时用 `--device cpu` 固定；低配机 / 无 GPU 设备这是常态路径，保证"任何端都能真跑"。

## 4. CPU+GPU 异构层切分

- `--device hybrid:cuda:8` 把前 8 层卸载到 GPU、其余留在 CPU，两种设备**同时**参与推理；`--split` 支持 `first` / `last` / `interleave` / `even` 四种策略（`src/compute/scheduler.rs` 的 `LayerPlan`）。
- 显式给 `--gpu-layers N` 且 device 为 `auto` 时，`build_engine()` 自动切到 hybrid，不必手填设备串。
- `lm_head` 不属于任何 Transformer 层，用 `n_layers` 作哨兵落在 CPU，避免末层 logits 在 GPU 上造成显存尖峰。
- `moxllm bench` 的异构用例输出 `matvec[GPUx CPUy]` **两条路径的真实调用计数**——切分是否生效可验证，不是嘴上说。
- 端侧现实：Android 常见 CPU + Adreno/Mali（Vulkan），当前沙箱无真实 GPU 时走软件 SIMT；接入真实硬件后端只需实现 `ComputeBackend` trait 并启用对应 feature，**上层前向零改动**。

## 5. Q8/Q4 低比特（带宽受限救星）

- **Q8**：逐行对称 int8，每权重 1 字节（权重内存 1/4），`scale = max_abs / 127`。
- **Q4**：逐行对称 4bit，两权重打包 1 字节（1/8），`scale = max_abs / 7`。
- 计算仍是"量化权重 × f32 激活"逐行反量化后累加，**不虚构整数算力收益**；真实收益来自**内存带宽**——端侧 batch=1 解码通常带宽受限，压缩权重能成倍减少读取字节数。精度：Q8 平均绝对误差 < 1%，Q4 < 5%（`quant.rs` 单测可验）。
- 选型建议：中低端机 / 大模型优先 Q8，极致内存用 Q4；内置微模型（dim=32）上 `bench` 可能显示量化略慢，因为模型太小、反量化开销大于带宽节省，**大模型才体现优势**。
- `moxllm bench` 同题跑 CPU f32/q8/q4 与异构 q8，按真机数据选档，不靠猜。

## 6. WES 休眠释放（端侧生命周期）

WES = 端侧「**W**ake → **E**xecute → **S**leep」循环。引擎自身**不偷偷保活**：推理结束即释放 KV cache（`NativeEngine` 可重置/重新构造），后端线程池随 `std::thread::scope` 退出而回收，无常驻后台线程。集成层（moxsh-terminal / Android）的职责：

- 屏幕关闭、进入 Doze / App Standby 时主动停 `serve`、释放 wake lock，引擎回到休眠态，不持锁空转；
- 收到新请求再唤醒、重建 `NativeEngine`——内置微模型零文件 IO，冷启动很轻；外部 `.mox` 权重可走 mmap 进一步降低唤醒成本；
- 空闲超时后 drop engine 并 `reset_stats()`，避免 KV cache 长期占用；
- 这正是"可控可嵌"的直接收益：内核不替宿主做调度决策，宿主完全掌控生命周期。

## 7. 温控 / 电池治理

热与电是端侧硬约束。治理在**宿主侧**读 `PowerManager.getThermalHeadroom()` / 电池状态，映射到引擎参数（都是进程内 `EngineConfig` 重建，无需重启外部进程——这是自研引擎相对调度壳的优势）：

| 状态 | 引擎档位 | 目的 |
| --- | --- | --- |
| 常温 / 充电 | `--device hybrid:cuda:8 --quant q8 --threads 8` | 性能优先 |
| 温控中度以上 | `--threads` 减半、`--quant q8→q4`、降 `--gpu-layers` | 降功耗与发热 |
| 低电量 / 省电模式 | 强制 `--device cpu`、`--split first`、减 `max_new` | 兜底续航 |
| 恢复常温 / 充电 | 回到高性能档 | — |

用 `moxllm bench` 在真机上预先跑出"温控档位表"（不同 threads / quant 的 t/s 与耗时），治理时按表选档，而不是拍脑袋。

## 8. zero-silent-fallback（绝不静默回退）

原则：任何设备 / 量化 / 权重加载失败都**显式报错**，不偷偷退化到默认配置并假装成功。

- `moxllm devices` 只报告真实探测依据；探测不到 GPU 就标 `available=false`，软件路径明确 `kind=software`，**不冒充硬件加速**。
- 未知设备字符串（`Device::parse`，如 `tpu`）返回 Err，CLI 打印"参数错误"并 EXIT=2。
- 加载 `.mox` 未提供 `--vocab` / `--merges` 时明确报错，不静默用内置词表顶替。
- 权重 version 未知时按 `docs/model-format.md` 规定"明确报错，不静默读取"，避免误判张量布局。
- `serve` 端口占用 / 启动失败显式报错，不伪装成功。
- `auto` 只是**带理由的建议**，用户 `--device` 随时覆盖——建议 ≠ 静默决策。

## 9. 端侧真机验证清单（可复制）

```bash
# 版本：VERSION 常量四段（Cargo semver 不接受四段，构建文件仍为 0.4.0）
moxllm --version                                  # moxllm 0.4.0.0100

# 探测：确认 CPU 真实可用、软件路径标注、GPU 是否真的探测到
moxllm devices

# CPU-only 快速路径（arm64 真机，4 线程）
moxllm smoke --device cpu --threads 4

# Q8 低比特
moxllm smoke --device cpu --quant q8 --threads 4

# 异构层切分 + 奇偶交替
moxllm smoke --device hybrid:cuda:1 --split interleave

# 同题基准：6 配置对比，温控/电池档位表的来源
moxllm bench

# 服务：终端填 http://127.0.0.1:8080/v1，无需 Key
moxllm serve --port 8080 --device hybrid:cuda:1 --quant q8
```

## 10. 边界与诚实说明

- 当前沙箱无真实 GPU，`--device cuda/vulkan/webgpu/metal` 实际走软件 SIMT（统计归 GPU，设备信息标 `software`）；真机接入真实后端实现 `ComputeBackend` trait + feature 即可。
- 量化在内置微模型上收益不明显甚至略慢，端侧价值在大模型 / 内存带宽受限场景。
- 本仓零三方依赖；WES 生命周期、温控 / 电池治理属于**集成层**职责，本仓提供可嵌的引擎与参数接口，不替宿主做调度决策。
