> **🌐 主仓库在 GitHub** — [`codecloud-dev/mox-llm-studio`](https://github.com/codecloud-dev/mox-llm-studio) 是唯一主源：Issue、Pull Request、功能讨论请统一提交到 GitHub。[Gitee 镜像](https://gitee.com/codecloud-dev/mox-llm-studio) 仅供国内高速只读访问，每小时从 GitHub 自动同步。

<p align="center">
  <img src="assets/logo.svg" width="128" alt="mox-llm-studio 液态玻璃标志">
</p>

<h1 align="center">mox-llm-studio</h1>

<p align="center">
  <a href="https://github.com/codecloud-dev/mox-llm-studio"><img src="https://img.shields.io/badge/MoX_Series-%E6%9C%AC%E5%9C%B0%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%B7%A5%E4%BD%9C%E5%8F%B0-8a7bff?style=for-the-badge&logo=github&logoColor=white" alt="MoX Series: 本地大模型工作台"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/blob/main/README.md"><img src="https://img.shields.io/badge/Rust-%E9%9B%B6%E4%BE%9D%E8%B5%96%E5%86%85%E6%A0%B8-14181A?style=for-the-badge&logo=rust&logoColor=CE412B" alt="Rust: 零依赖内核"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/blob/main/README.md"><img src="https://img.shields.io/badge/llama.cpp-%E5%A4%9A%E5%BC%95%E6%93%8E-14181A?style=for-the-badge&logo=c%2B%2B&logoColor=00599C" alt="引擎: llama.cpp"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/blob/main/README.md"><img src="https://img.shields.io/badge/WebGPU-MLC-14181A?style=for-the-badge&logo=webgpu&logoColor=3178C6" alt="WebGPU: MLC"></a>
</p>

<p align="center">
  <a href="https://github.com/codecloud-dev/mox-llm-studio/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/codecloud-dev/mox-llm-studio/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/blob/main/LICENSE"><img src="https://img.shields.io/github/license/codecloud-dev/mox-llm-studio?style=flat-square&color=37d5d3" alt="License"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/stargazers"><img src="https://img.shields.io/github/stars/codecloud-dev/mox-llm-studio?style=flat-square&color=ff7ac3" alt="Stars"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/commits/main"><img src="https://img.shields.io/github/last-commit/codecloud-dev/mox-llm-studio?style=flat-square&color=8a7bff" alt="Last commit"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio"><img src="https://img.shields.io/badge/tests-51_unit-3DDC84?style=flat-square" alt="tests: 28 unit"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/pulls"><img src="https://img.shields.io/badge/PRs-welcome-8a7bff?style=flat-square&logo=github&logoColor=white" alt="PRs welcome"></a>
</p>

<p align="center">
  <b>中文</b> · <a href="README.en.md">English</a>
</p>

<p align="center"><b>⭐ 如果 mox-llm-studio 对你有用，欢迎点个 <a href="https://github.com/codecloud-dev/mox-llm-studio">Star</a> —— 它能让更多人在自己的机器上跑起大模型!</b></p>

> 在本机跑大模型：多引擎各用其长，推理时特调不加一层权重，CPU 也能出活、有 GPU 就翻几倍。对外提供统一的 OpenAI 兼容端点，任何兼容客户端（含 moxsh-terminal）改个 base_url 就能用。

## 🐛 欢迎来"批斗"我

> 这是个刚起步的项目，**bug 肯定有，而且不少**。我不装完美——
> 你踩到的每一个坑、每一个槽点，都是帮我把它养好的机会。

- 💥 遇到崩溃 / 跑不起来 / 速度不对？→ [提个 Bug 报告](https://github.com/codecloud-dev/mox-llm-studio/issues)
- 💡 有想要的功能？→ [开个需求](https://github.com/codecloud-dev/mox-llm-studio/issues)
- 🗯️ 单纯想吐槽、挑刺？→ 也欢迎开 issue，标签随便打 😄

## 为什么做这个

moxsh-terminal 的 AI 插件已经接通 5 家云端服务商（DeepSeek / 智谱 / 通义 / Kimi / OpenAI 兼容）和 Agent 工具链，但 `AiProvider.Local`（本地端侧模型）一直是预留位——注释写着"M7 接入"。这个项目把那一格真正填上：**在本机跑一个 OpenAI 兼容的推理服务，终端填 `http://127.0.0.1:8080/v1` 即可用，无需 Key、数据不出设备**。

但它不只服务 moxsh 全家桶——**它是一个通用本地推理工作台**：任何 OpenAI 兼容客户端都能接。

## 三个设计原则

### 1. 多引擎，各用其长（不绑定单一引擎）

| 引擎 | 擅长 | 格式 | 后端 | OpenAI 服务 |
| --- | --- | --- | --- | --- |
| llama.cpp | 全平台 portable 底座，CPU 极致优化，推测解码最全 | GGUF | CPU/CUDA/Vulkan/Metal | ✅ 自带 |
| MLC LLM | 浏览器 / 移动端，复用 moxwebgpu 的 WebGPU 路线 | MLC 编译产物 | WebGPU/Vulkan/Metal | ✅ 自带 |
| ONNX Runtime GenAI | Windows NPU / DirectML / Intel OpenVINO | ONNX | CPU/DirectML/NPU/CUDA | 适配层 |

### 2. 推理时特调，不改模型权重

> 原模型文件一个字节都不动。所有加速与质量控制都在**推理阶段**完成。

- **推测解码**：草稿模型 / EAGLE-3 / DFlash / n-gram，目标模型一次前向验证，输出仍服从目标分布（参数名与写法见 [engines.md](docs/engines.md)）；
- **自适应采样**：token 级动态 temperature / top-k / top-p / min-p（Precision/Creative/Balanced 档位）；
- **Prompt 缓存**：Agent 技能提示词的 KV Cache 复用，降首 token 延迟；
- **Flash Attention**：降 KV Cache 占用，同显存换更长上下文。

哪些在运行时可调、哪些必须编译期决定，[engines.md 第 5 节](docs/engines.md#5-推理时特调能调什么什么要重编译)有明确分界表。

### 3. 核心零依赖、多端复用

引擎抽象 / 特调配置 / 启动计划生成 / 进程运行时 / CLI 解析都是 Rust 标准库实现，零三方依赖，`cargo test` 零网络、51 个单测全绿。桌面（Tauri）、Android、WebAssembly 可共用同一份核心。

## 快速开始（CLI）

```bash
# 列出引擎与能力
moxllm engines

# 列出推理时特调预设
moxllm tune-list

# 拉起并托管本地推理服务（EAGLE-3 特调，不改权重）
moxllm serve -m qwen3-4b.gguf --speculative eagle3 -md qwen3-eagle3.gguf -p 8080

# 环境变量可作默认值（命令行优先，参考 llama.cpp）
MOX_LLM_PORT=9090 MOX_LLM_THREADS=8 moxllm serve -m qwen3-4b.gguf
```

`serve` 现在会真正拉起引擎进程、等待本地端点就绪，并在退出时回收子进程；启动时打印计划与 pid，再打印可直接填进终端的端点。启动失败、端口未就绪、引擎异常退出都会明确报错，不会伪装成成功。

## 与 moxsh-terminal 对接

启动推理服务后，在 moxsh-terminal：

```
AI 设置 → 服务商选「本地模型」
  Base URL: http://127.0.0.1:8080/v1
  模型名:   <你的 GGUF 文件名去掉后缀>
  API Key:  留空
```

零 Key、离线可用、数据不出设备。

## 目录结构

```
src/
  engine.rs     # 引擎能力注册表（llama.cpp / MLC / ONNX）
  tuning.rs     # 推理时特调配置 + 校验 + 自适应档位
  server.rs     # 启动计划生成（引擎 CLI 参数 + 本地端点）
  runtime.rs    # 受管进程运行时（拉起 / 就绪探测 / 停止回收）
  cli.rs        # CLI 参数解析（声明式 + 环境变量覆盖）
  bin/moxllm.rs # CLI 入口（只做 IO 与进程托管接线）
docs/
  engines.md    # 各引擎实测参数与选型（基于 llama.cpp 源码研究）
```

## 状态

| 项目 | 状态 |
| --- | --- |
| 引擎能力抽象 + 注册表 | ✅ |
| 推理时特调配置 + 校验 | ✅ |
| llama-server 启动计划生成，端点对齐终端 Local | ✅ |
| 受管进程运行时（启动 / 就绪 / 停止回收） | ✅ |
| 通用 CLI（`moxllm`，参考 llama.cpp 参数体系） | ✅ |
| Gitee 单向镜像 + 自动同步 | ✅ |
| 51 个单测全绿、clippy 零警告 | ✅ |
| GUI（Tauri 桌面） | 🚧 设计中 |
| MLC LLM / ONNX GenAI 启动器接入 | 🚧 配置层就绪，启动器待接 |
| 真机实测（Windows/Linux 桌面 + 终端联动） | 🚧 待做 |

## 许可证

MIT
