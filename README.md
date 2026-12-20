> **🌐 主仓库在 GitHub** — [`codecloud-dev/mox-llm-studio`](https://github.com/codecloud-dev/mox-llm-studio) 是唯一主源：Issue、Pull Request、功能讨论请统一提交到 GitHub。[Gitee 镜像](https://gitee.com/codecloud-dev/mox-llm-studio) 仅供国内高速只读访问，每小时从 GitHub 自动同步。

<p align="center">
  <img src="assets/logo.svg" width="128" alt="mox-llm-studio 液态玻璃标志">
</p>

<h1 align="center">mox-llm-studio</h1>

<p align="center">
  <a href="https://github.com/codecloud-dev/mox-llm-studio"><img src="https://img.shields.io/badge/MoX_Series-%E8%87%AA%E7%A0%94%E5%86%85%E7%BD%AE%E6%8E%A8%E7%90%86%E5%BC%95%E6%93%8E-8a7bff?style=for-the-badge&logo=github&logoColor=white" alt="MoX Series: 自研内置推理引擎"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/blob/main/README.md"><img src="https://img.shields.io/badge/Rust-%E9%9B%B6%E4%B8%89%E6%96%B9%E4%BE%9D%E8%B5%96-14181A?style=for-the-badge&logo=rust&logoColor=CE412B" alt="Rust: 零三方依赖"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/blob/main/README.md"><img src="https://img.shields.io/badge/Engine-%E7%BA%AF%E8%87%AA%E7%A0%94-8a7bff?style=for-the-badge&logo=cpu&logoColor=white" alt="Engine: 纯自研"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/blob/main/README.md"><img src="https://img.shields.io/badge/API-OpenAI_Compatible-37d5d3?style=for-the-badge" alt="OpenAI 兼容 API"></a>
</p>

<p align="center">
  <a href="https://github.com/codecloud-dev/mox-llm-studio/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/codecloud-dev/mox-llm-studio/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/blob/main/LICENSE"><img src="https://img.shields.io/github/license/codecloud-dev/mox-llm-studio?style=flat-square&color=37d5d3" alt="License"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/stargazers"><img src="https://img.shields.io/github/stars/codecloud-dev/mox-llm-studio?style=flat-square&color=ff7ac3" alt="Stars"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/commits/main"><img src="https://img.shields.io/github/last-commit/codecloud-dev/mox-llm-studio?style=flat-square&color=8a7bff" alt="Last commit"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio"><img src="https://img.shields.io/badge/tests-82_unit-3DDC84?style=flat-square" alt="tests: 82 unit"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/pulls"><img src="https://img.shields.io/badge/PRs-welcome-8a7bff?style=flat-square&logo=github&logoColor=white" alt="PRs welcome"></a>
</p>

<p align="center">
  <b>中文</b> · <a href="README.en.md">English</a>
</p>

<p align="center"><b>⭐ 如果 mox-llm-studio 对你有用，欢迎点个 <a href="https://github.com/codecloud-dev/mox-llm-studio">Star</a> —— 它能让更多人在自己的机器上跑起大模型!</b></p>

> **一句话定位**：这是 MoX 团队**自己研发的、内置的、零第三方依赖**的本地推理引擎。张量算子、分词器、模型前向、采样器、权重格式、计算后端、HTTP 服务全部用 Rust 标准库手写——不 fork 任何外部引擎进程，也不把别家引擎包一层改名。进程内直接推理，对外提供 OpenAI 兼容端点，任何兼容客户端（含 moxsh-terminal）填个 base_url 就能用。
>
> **关于"自研"：不是闭门造车。** 我们**大量参考**成熟引擎的架构思想——candle 的 `Device` 抽象、ggml 的 backend 接口与 Q8/Q4 量化、ONNX 的 ExecutionProvider、llama.cpp 的 `--n-gpu-layers` 层切分——但每一行代码都是自己写的，不引入任何第三方 crate。参考的是**设计与思路**，产出的是**完全自主、可控可改**的内核。目标是比第三方引擎提供**更多设备选项、更多量化档位、更多异构调度策略、更多参数与用法**。

> **0.4.0 新增**：多设备计算架构 —— CPU 多线程+SIMD 快跑、GPU 软件 SIMT 路径、**CPU+GPU 异构协同**、Q8/Q4 权重量化，以及真实性能基准 `moxllm bench`。详见 [`docs/compute.md`](docs/compute.md)。

## 🐛 欢迎来"批斗"我

> 这是个刚起步的自研项目，**bug 肯定有，而且不少**。我不装完美——
> 你踩到的每一个坑、每一个槽点，都是帮我把它养好的机会。

- 💥 遇到崩溃 / 跑不起来 / 速度不对？→ [提个 Bug 报告](https://github.com/codecloud-dev/mox-llm-studio/issues)
- 💡 有想要的功能？→ [开个需求](https://github.com/codecloud-dev/mox-llm-studio/issues)
- 🗯️ 单纯想吐槽、挑刺？→ 也欢迎开 issue，标签随便打 😄

## 为什么做这个

moxsh-terminal 的 AI 插件已经接通 5 家云端服务商（DeepSeek / 智谱 / 通义 / Kimi / OpenAI 兼容）和 Agent 工具链，但 `AiProvider.Local`（本地端侧模型）一直是预留位——注释写着"M7 接入"。这个项目把那一格真正填上：**在本机跑一个 OpenAI 兼容的推理服务，终端填 `http://127.0.0.1:8080/v1` 即可用，无需 Key、数据不出设备**。

**关键决定：自己造引擎，不做第三方调度壳，但充分吸收别人的长处。** 我们不用"把 llama.cpp / MLC / ONNX 包一层改名"的捷径——那不是我们的东西，受制于别人的参数、格式和 bug。mox-llm-studio 的内核是从矩阵乘法开始一行行写出来的：自己的张量算子、byte-level BPE 分词、`.mox` 权重格式、decoder-only Transformer 前向与 KV cache、采样器、多设备计算后端、HTTP/1.1 服务。**零三方依赖、进程内推理、可控可改可嵌。** 与此同时，我们坦然参考 candle / ggml / ONNX / llama.cpp 的成熟设计——**站在别人的肩膀上，但腿是自己的**。

## 四个设计原则

### 1. 完全自研，内置推理（不引用第三方）

| 组件 | 自研实现 | 位置 |
| --- | --- | --- |
| 张量算子 | 手写 `matmul` / `matvec` / softmax / RMSNorm / SiLU / RoPE，行主序 `Vec<f32>` | `src/nn/tensor.rs` |
| 分词器 | byte-level BPE，内置词表 + 自定义词表/合并规则加载 | `src/nn/tokenizer.rs` |
| 权重格式 | 自有 `.mox` 二进制格式，具名张量表，内置微模型 | `src/nn/weights.rs` |
| 模型前向 | decoder-only Transformer：Embedding → GQA → KV cache → FFN → LM head | `src/nn/model.rs` |
| 采样器 | greedy / temperature / top-k / top-p / min-p / repeat penalty，确定性 PRNG | `src/nn/sampler.rs` |
| 引擎门面 | 进程内 `NativeEngine`，`kernel.inference` 作为 MFP 不可替换内置插槽 | `src/engine_core.rs` |
| HTTP 服务 | 纯 std 手写 HTTP/1.1 + JSON，OpenAI 兼容端点 + SSE 流式 | `src/http_server.rs` |
| 设备抽象（0.4.0） | CPU/GPU/CUDA/Vulkan/WebGPU/Metal/异构/自动 探测与解析 | `src/compute/device.rs` |
| 可插拔后端（0.4.0） | 多线程 CPU、SIMD 点积、GPU 软件 SIMT、异构分派 trait | `src/compute/backend.rs` |
| 异构调度（0.4.0） | first/last/interleave/even 层切分策略 | `src/compute/scheduler.rs` |
| 量化（0.4.0） | Q8/Q4 逐行对称量化，省权重内存带宽 | `src/compute/quant.rs` |
| 性能基准（0.4.0） | 多设备/量化真实对比，统计来自真实算子计数 | `src/bench.rs` |

没有 `#[dependencies]`（Cargo.toml 依赖表为空），没有 `Command::new("llama-server")`，没有子进程。`moxllm serve` 起的就是本进程里的自研引擎。

### 2. 推理时特调，不改权重

> 模型权重一个字节都不动。所有质量控制都在**推理阶段**由自研采样器完成。

- **自适应采样**：temperature / top-k / top-p / min-p / repeat penalty 全部可配，token 级生效；
- **确定性复现**：给定 `--seed`，同一 prompt 输出一致，便于调试与回归；
- **KV cache**：自回归生成逐 token 复用注意力缓存，避免重复计算；
- **RoPE / RMSNorm / SiLU**：现代 LLM 关键算子全部自研，结构对齐主流 decoder-only 架构。

调参通过 CLI（`--seed` 等）或 `engine_core::InferenceTuning` 在进程内设置，无外部配置文件依赖。

### 3. 核心零依赖、多端复用

内核 / 分词 / 采样 / 权重 / 计算后端 / HTTP / CLI 解析全部 Rust 标准库实现，`cargo test` 零网络、107 个单测全绿。桌面（Tauri）、Android、WebAssembly 可共用同一份自研内核。

### 4. 多设备、多量化、异构协同（0.4.0）

> 参考成熟引擎的架构思想，但提供比单一引擎更多的选项、参数与用法。

| 能力 | 说明 | 参数/命令 |
| --- | --- | --- |
| **纯 CPU 快跑** | 多线程行分片 + 4 路展开点积（SIMD 风格），无 GPU 也能跑满多核 | `--device cpu --threads N` |
| **GPU 路径** | GPU 软件 SIMT 后端（多线程 warp 模拟并行语义）；真实 CUDA/Vulkan/WebGPU 硬件后端实现同一 trait 即可接入 | `--device cuda\|vulkan\|webgpu\|metal` |
| **CPU+GPU 异构** | 把指定层卸载到 GPU、其余留在 CPU，两种设备**同时**参与推理 | `--device hybrid:cuda:8` |
| **异构切分策略** | 前 N 层 / 后 N 层 / 奇偶交替 / 均匀间隔，四种调度可选 | `--split first\|last\|interleave\|even` |
| **权重量化** | Q8（权重 1/4）、Q4（权重 1/8），逐行对称量化，省内存带宽 | `--quant q8\|q4` |
| **设备探测** | 只报告真实探测到的硬件，软件路径明确标注、不冒充硬件加速 | `moxllm devices` |
| **真实基准** | 6 种配置 CPU/GPU/异构/量化同题对比，统计来自真实算子计数 | `moxllm bench` |
| **自动选择** | `auto` 按探测结果给建议，用户可随时用 `--device` 覆盖 | `--device auto` |

**诚实说明**：当前沙箱无真实 GPU，`--device cuda` 等走的是**软件 SIMT 路径**（明确标注为 `software`，不冒充硬件加速）；真实硬件后端需启用对应 feature，接口与现有完全一致。量化在内置微模型（dim=32）上收益不明显甚至略慢，因为模型太小、反量化开销大于带宽节省；**在大模型上才会体现内存带宽优势**。详见 [`docs/compute.md`](docs/compute.md)；端侧部署（ARM64 NEON / 异构切分 / WES 休眠 / 温控电池 / zero-silent-fallback）见 [`docs/edge-deployment.md`](docs/edge-deployment.md)。

## 快速开始（CLI）

```bash
# 查看版本（0.4.0.0100）
moxllm --version

# 探测计算设备（真实硬件 + 软件路径，诚实标注）
moxllm devices

# 冒烟：加载内置微模型，真实前向推理（非 mock），输出 token 与文本
moxllm smoke

# 多设备 + 量化：CPU 多线程 4 线程、Q8 量化
moxllm smoke --device cpu --quant q8 --threads 4

# CPU+GPU 异构：前 1 层走 GPU，其余走 CPU，奇偶交替切分
moxllm smoke --device hybrid:cuda:1 --split interleave

# 真实性能基准：6 种设备/量化配置同题对比
moxllm bench

# 一次性生成：进程内自研引擎直接出文本
moxllm run --prompt "hello" --seed 42

# 启动 OpenAI 兼容服务（进程内引擎 + 纯 std HTTP），异构+量化
moxllm serve --port 8080 --device hybrid:cuda:1 --quant q8

# 加载自己的 .mox 权重（需同时提供词表与合并规则）
moxllm serve --model ./my.mox --vocab ./vocab.txt --merges ./merges.txt --port 8080
```

`serve` 启动后打印引擎信息与可直接填进终端的端点。启动失败、端口占用都会明确报错，不会伪装成成功。

## HTTP API（OpenAI 兼容）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查，返回 `{"status":"ok","engine":"mox-native"}` |
| GET | `/v1/models` | 模型列表，返回内置模型 `mox-tiny-builtin` |
| POST | `/v1/chat/completions` | 对话补全，`stream=true` 时返回 SSE delta + `[DONE]` |

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mox-tiny-builtin","messages":[{"role":"user","content":"hello"}]}'
```

## 与 moxsh-terminal 对接

启动推理服务后，在 moxsh-terminal：

```
AI 设置 → 服务商选「本地模型」
  Base URL: http://127.0.0.1:8080/v1
  模型名:   mox-tiny-builtin（或你加载的 .mox 模型名）
  API Key:  留空
```

零 Key、离线可用、数据不出设备。

## 模型格式

自研 `.mox` 权重格式：magic `MOXWGT\0\x01` + 版本号 + 超参（层数/dim/头数/hidden/vocab/max_seq/rope_theta/rms_eps）+ 具名张量表。详见 [`docs/model-format.md`](docs/model-format.md)。内置微模型（2 层 / dim 32 / 4 头 / vocab 262）用于冒烟与联调，无需任何外部模型文件。

## 目录结构

```
src/
  nn/
    tensor.rs     # 自研张量算子：matmul/matvec/softmax/RMSNorm/SiLU/RoPE
    tokenizer.rs  # 自研 byte-level BPE 分词器
    weights.rs    # 自研 .mox 权重格式 + 内置微模型
    sampler.rs    # 自研采样器：greedy/temp/top-k/top-p/min-p/repeat penalty
    model.rs      # 自研 decoder-only Transformer 前向 + KV cache
  compute/
    device.rs     # 设备抽象与探测（CPU/GPU/CUDA/Vulkan/WebGPU/Metal/异构/auto）
    backend.rs    # 可插拔计算后端：多线程 CPU / GPU 软件 SIMT / 异构分派
    context.rs    # 模型级计算上下文：后端+量化权重+统计
    scheduler.rs  # CPU+GPU 层切分策略（first/last/interleave/even）
    quant.rs      # Q8/Q4 逐行对称量化
  engine_core.rs  # 进程内引擎门面 NativeEngine（kernel.inference 内置插槽）
  http_server.rs  # 纯 std HTTP/1.1 + JSON + OpenAI 兼容端点 + SSE
  bench.rs        # 多设备/量化真实性能基准
  cli.rs          # CLI 参数解析（零三方依赖）
  bin/moxllm.rs   # CLI 入口（smoke/run/serve/bench/devices 全走自研引擎）
  mfp.rs          # MFP 插件协议入口（initialize/ping/contribution）
docs/
  model-format.md # .mox 权重格式规范
  compute.md      # 多设备计算架构（设备/后端/量化/异构，含参考来源）
  engines.md      # 历史调研底稿（第三方算子/参数参考，不代表当前依赖）
```

> 兼容说明：`engine.rs` / `backend.rs` / `runtime.rs` / `server.rs` / `tuning.rs` 为 0.1–0.2 时期的多引擎能力描述与配置层，保留用于 MFP 协议兼容与参数命名参考；**0.3.0 起它们不参与任何真实推理**，真实推理统一走 `nn/*` + `engine_core.rs`。

## 状态

| 项目 | 状态 |
| --- | --- |
| 自研张量算子 + 分词器 + 采样器 | ✅ |
| 自研 decoder-only Transformer 前向 + KV cache | ✅ |
| 自研 `.mox` 权重格式 + 内置微模型 | ✅ |
| 进程内引擎 `NativeEngine`（kernel.inference） | ✅ |
| 纯 std OpenAI 兼容 HTTP 服务 + SSE | ✅ |
| `moxllm smoke/run/serve` 真跑自研引擎 | ✅ |
| 多设备：CPU 多线程+SIMD / GPU 软件 SIMT / 异构协同 | ✅ |
| Q8/Q4 权重量化 + 四种异构切分策略 | ✅ |
| `moxllm devices` 设备探测 + `moxllm bench` 真实基准 | ✅ |
| 零三方依赖、107 单测全绿、clippy 干净 | ✅ |
| Gitee 单向镜像 + 自动同步 | ✅ |
| GUI（Tauri 桌面） | 🚧 规划中 |
| 图形界面 / 终端本地模型联调 | 🚧 规划中 |
| 更大通用模型适配（当前为内置微模型） | 🚧 规划中 |

## 许可证

MIT
