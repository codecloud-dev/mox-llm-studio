# mox-llm-studio

MoX 本地大模型工作台：**多引擎推理 + 推理时特调（不改权重）+ 图形界面**，为 [moxsh-terminal](https://github.com/codecloud-dev/moxsh-terminal) 的端侧 AI 提供本地推理后端。

> GitHub 是唯一主源，Gitee 为只读镜像。

## 为什么做这个

moxsh-terminal 的 AI 插件已经接通 5 家云端服务商（DeepSeek / 智谱 / 通义 / Kimi / OpenAI 兼容）和 Agent 工具链，但 `AiProvider.Local`（本地端侧模型）一直是预留位——注释写着"M7 接入"。这个仓库就是把那一格真正填上：**在本机跑一个 OpenAI 兼容的推理服务，终端填 `http://127.0.0.1:8080/v1` 即可用，无需 Key、数据不出设备**。

## 三个设计原则

1. **多引擎，各用其长**（不绑定单一引擎）：

   | 引擎 | 擅长 | 格式 | 后端 | OpenAI 服务 |
   | --- | --- | --- | --- | --- |
   | llama.cpp | 全平台 portable 底座，CPU 极致优化，推测解码最全 | GGUF | CPU/CUDA/Vulkan/Metal | ✅ 自带 |
   | MLC LLM | 浏览器 / 移动端，复用 moxwebgpu 的 WebGPU 路线 | MLC 编译产物 | WebGPU/Vulkan/Metal | ✅ 自带 |
   | ONNX Runtime GenAI | Windows NPU / DirectML / Intel OpenVINO | ONNX | CPU/DirectML/NPU/CUDA | 适配层 |

2. **推理时特调，不改模型权重**（用户明确要求）：

   - **推测解码**：草稿模型 / EAGLE-3 / DFlash / n-gram，目标模型一次前向验证，无损加速 2–6x；
   - **自适应采样**：token 级动态 temperature / top-k / top-p / min-p（Precision/Creative/Balanced 档位）；
   - **Prompt 缓存**：Agent 技能提示词的 KV Cache 复用，降首 token 延迟；
   - **Flash Attention**：降 KV Cache 占用，同显存换更长上下文。

   以上全部是**推理策略**，原模型文件一个字节都不动。

3. **核心零依赖**：引擎抽象 / 特调配置 / 启动计划生成都是纯 Rust 逻辑，`cargo test` 零网络、多端复用（桌面 Tauri / Android / WebAssembly）。

## 目录结构

```
src/
  engine.rs   # 引擎能力注册表（llama.cpp / MLC / ONNX）
  tuning.rs   # 推理时特调配置 + 校验 + 自适应档位
  server.rs   # 启动计划生成（引擎 CLI 参数 + 本地端点）
docs/
  engines.md  # 各引擎实测参数与选型（基于 llama.cpp 源码研究）
```

## 与终端对接

启动 llama-server 后，在 moxsh-terminal：

```
AI 设置 → 服务商选「本地模型」
  Base URL: http://127.0.0.1:8080/v1
  模型名:   <你的 GGUF 文件名去掉后缀>
  API Key:  留空
```

零 Key、离线可用、数据不出设备。

## 状态

- [x] 引擎能力抽象 + 注册表
- [x] 推理时特调配置 + 校验（推测解码/自适应采样/prompt 缓存/Flash Attention）
- [x] llama-server 启动计划生成，端点对齐终端 Local
- [x] 18 个单测全绿
- [ ] GUI（Tauri 桌面，形态讨论中）
- [ ] MLC LLM / ONNX GenAI 启动器接入
- [ ] 真机实测（Windows/Linux 桌面 + 终端联动）

## 许可证

Apache-2.0
