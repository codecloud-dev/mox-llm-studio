> **🌐 Main repo is on GitHub** — [`codecloud-dev/mox-llm-studio`](https://github.com/codecloud-dev/mox-llm-studio) is the only source of truth: Issues, PRs, and discussions go to GitHub. The [Gitee mirror](https://gitee.com/codecloud-dev/mox-llm-studio) is read-only for faster access in China, synced hourly.

<p align="center">
  <img src="assets/logo.svg" width="128" alt="mox-llm-studio logo">
</p>

<h1 align="center">mox-llm-studio</h1>

<p align="center">
  <a href="https://github.com/codecloud-dev/mox-llm-studio"><img src="https://img.shields.io/badge/MoX_Series-Local_LLM_Studio-8a7bff?style=for-the-badge&logo=github&logoColor=white" alt="MoX Series"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/blob/main/README.md"><img src="https://img.shields.io/badge/Rust-zero_dependency-14181A?style=for-the-badge&logo=rust&logoColor=CE412B" alt="Rust"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/blob/main/README.md"><img src="https://img.shields.io/badge/llama.cpp-multi_engine-14181A?style=for-the-badge&logo=c%2B%2B&logoColor=00599C" alt="llama.cpp"></a>
</p>

<p align="center">
  <a href="https://github.com/codecloud-dev/mox-llm-studio/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/codecloud-dev/mox-llm-studio/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/blob/main/LICENSE"><img src="https://img.shields.io/github/license/codecloud-dev/mox-llm-studio?style=flat-square&color=37d5d3" alt="License"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio"><img src="https://img.shields.io/badge/tests-51_unit-3DDC84?style=flat-square" alt="tests"></a>
</p>

<p align="center">
  <a href="README.md">中文</a> · <b>English</b>
</p>

> Run large language models on your own machine: multiple engines each playing to their strengths, inference-time tuning without touching weights, CPU-friendly, several times faster with a GPU. A unified OpenAI-compatible endpoint — any compatible client (including moxsh-terminal) just changes `base_url`.

## Why

moxsh-terminal's AI plugin already supports 5 cloud providers and an Agent toolchain, but `AiProvider.Local` (on-device model) was a placeholder — the code literally said "M7". This project fills that slot: **run an OpenAI-compatible inference service locally; point the terminal at `http://127.0.0.1:8080/v1`, no API key, no data leaving the device.**

It is not limited to moxsh — it is a **general-purpose local inference workbench**.

## Three principles

### 1. Multiple engines, each to its strength

| Engine | Best at | Format | Backends | OpenAI server |
| --- | --- | --- | --- | --- |
| llama.cpp | Portable base, extreme CPU optimization, richest speculative decoding | GGUF | CPU/CUDA/Vulkan/Metal | ✅ built-in |
| MLC LLM | Browser/mobile, reuses the moxwebgpu WebGPU track | MLC compiled | WebGPU/Vulkan/Metal | ✅ built-in |
| ONNX Runtime GenAI | Windows NPU / DirectML / Intel OpenVINO | ONNX | CPU/DirectML/NPU/CUDA | adapter |

### 2. Inference-time tuning, no weight changes

> Not a single byte of the original model changes. All speed and quality control happens **at inference time**.

- **Speculative decoding**: draft model / EAGLE-3 / DFlash / n-gram, target verifies in one pass while keeping the target distribution (exact flags in [engines.md](docs/engines.md));
- **Adaptive sampling**: token-level dynamic temperature / top-k / top-p / min-p (Precision/Creative/Balanced);
- **Prompt cache**: reuse KV Cache of system/skill prompts, lower time-to-first-token for agents;
- **Flash Attention**: lower KV Cache footprint, longer context at the same memory.

### 3. Zero-dependency core, multi-platform

Engine abstraction, tuning config, launch planning, process runtime, and CLI parsing are pure Rust standard-library logic — `cargo test` needs no network, 51 unit tests pass. Desktop (Tauri), Android, and WebAssembly can share the same core.

## Quick start (CLI)

```bash
moxllm engines
moxllm tune-list
# actually spawns and supervises the engine process
moxllm serve -m qwen3-4b.gguf --speculative eagle3 -md qwen3-eagle3.gguf -p 8080
MOX_LLM_PORT=9090 MOX_LLM_THREADS=8 moxllm serve -m qwen3-4b.gguf
```

## Connect to moxsh-terminal

```
AI settings → provider "Local model"
  Base URL: http://127.0.0.1:8080/v1
  Model:    <your GGUF filename without suffix>
  API Key:  leave empty
```

## License

MIT
