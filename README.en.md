> **🌐 Main repo is on GitHub** — [`codecloud-dev/mox-llm-studio`](https://github.com/codecloud-dev/mox-llm-studio) is the only source of truth: Issues, PRs, and discussions go to GitHub. The [Gitee mirror](https://gitee.com/codecloud-dev/mox-llm-studio) is read-only for faster access in China, synced hourly.

<p align="center">
  <img src="assets/logo.svg" width="128" alt="mox-llm-studio logo">
</p>

<h1 align="center">mox-llm-studio</h1>

<p align="center">
  <a href="https://github.com/codecloud-dev/mox-llm-studio"><img src="https://img.shields.io/badge/MoX_Series-Self_Built_Inference_Engine-8a7bff?style=for-the-badge&logo=github&logoColor=white" alt="MoX Series"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/blob/main/README.md"><img src="https://img.shields.io/badge/Rust-zero_dependency-14181A?style=for-the-badge&logo=rust&logoColor=CE412B" alt="Rust"></a>
  <a href="https://img.shields.io/badge/Engine-pure_self_built-8a7bff?style=for-the-badge&logo=cpu&logoColor=white" alt="Engine: pure self-built"></a>
  <a href="https://img.shields.io/badge/API-OpenAI_Compatible-37d5d3?style=for-the-badge" alt="OpenAI compatible API"></a>
</p>

<p align="center">
  <a href="https://github.com/codecloud-dev/mox-llm-studio/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/codecloud-dev/mox-llm-studio/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio/blob/main/LICENSE"><img src="https://img.shields.io/github/license/codecloud-dev/mox-llm-studio?style=flat-square&color=37d5d3" alt="License"></a>
  <a href="https://github.com/codecloud-dev/mox-llm-studio"><img src="https://img.shields.io/badge/tests-107_unit-3DDC84?style=flat-square" alt="tests: 107 unit"></a>
</p>

<p align="center">
  <a href="README.md">中文</a> · <b>English</b>
</p>

> **In one line**: mox-llm-studio is a **self-built, embedded, zero-third-party-dependency** local inference engine. Tensor ops, tokenizer, model forward pass, sampler, weight format, compute backends, and HTTP server are all hand-written with the Rust standard library — no external engine process, no renamed wrapper around someone else's engine. It runs in-process and exposes an OpenAI-compatible endpoint: any compatible client (including moxsh-terminal) just changes `base_url`.
>
> **"Self-built" does not mean "built in isolation."** We deliberately study mature engines' designs — candle's `Device` abstraction, ggml's backend interface and Q8/Q4 quantization, ONNX ExecutionProvider, llama.cpp's `--n-gpu-layers` splitting — but write every line ourselves with zero third-party crates. We borrow the *design*, not the code. The goal is **more device options, more quantization levels, more heterogeneous strategies, and more parameters/usages than any single engine**.

> **New in 0.4.0**: Multi-device compute architecture — CPU multithreading + SIMD, GPU software SIMT path, **CPU+GPU heterogeneous co-execution**, Q8/Q4 weight quantization, and a real benchmark (`moxllm bench`). See [`docs/compute.md`](docs/compute.md).

## 🐛 Come roast me

> This is a young self-built project and **bugs are guaranteed**. I don't pretend to be perfect —
> every pitfall and every complaint you hit is a chance to make it better.

- 💥 Crash / won't run / wrong speed? → [file a bug](https://github.com/codecloud-dev/mox-llm-studio/issues)
- 💡 Want a feature? → [open a request](https://github.com/codecloud-dev/mox-llm-studio/issues)
- 🗯️ Just want to nitpick? → issues welcome too, label it whatever you like 😄

## Why

moxsh-terminal's AI plugin already supports 5 cloud providers and an Agent toolchain, but `AiProvider.Local` (on-device model) was a placeholder — the code literally said "M7". This project fills that slot: **run an OpenAI-compatible inference service locally; point the terminal at `http://127.0.0.1:8080/v1`, no API key, no data leaving the device.**

**The key decision: build our own engine, not a third-party dispatcher — but learn from the best.** We don't take the shortcut of "wrapping llama.cpp / MLC / ONNX and renaming it" — that isn't ours, and it chains us to someone else's flags, formats, and bugs. The kernel here is written from matrix multiplication up: our own tensor ops, byte-level BPE tokenizer, `.mox` weight format, decoder-only Transformer forward pass with KV cache, sampler, multi-device compute backends, and HTTP/1.1 server. **Zero third-party dependencies, in-process inference, fully controllable and embeddable.** At the same time we openly study candle / ggml / ONNX / llama.cpp designs — **standing on their shoulders, with our own legs**.

## Three principles

### 1. Fully self-built, in-process (no third parties)

| Component | Self-built implementation | Location |
| --- | --- | --- |
| Tensor ops | hand-written `matmul` / `matvec` / softmax / RMSNorm / SiLU / RoPE | `src/nn/tensor.rs` |
| Tokenizer | byte-level BPE, builtin + custom vocab/merge loading | `src/nn/tokenizer.rs` |
| Weight format | proprietary `.mox` binary, named tensor table, builtin tiny model | `src/nn/weights.rs` |
| Model forward | decoder-only Transformer: Embedding → GQA → KV cache → FFN → LM head | `src/nn/model.rs` |
| Sampler | greedy / temperature / top-k / top-p / min-p / repeat penalty, deterministic PRNG | `src/nn/sampler.rs` |
| Engine facade | in-process `NativeEngine`, `kernel.inference` as MFP non-replaceable builtin slot | `src/engine_core.rs` |
| HTTP server | pure-std HTTP/1.1 + JSON, OpenAI-compatible endpoints + SSE streaming | `src/http_server.rs` |

No `#[dependencies]` (Cargo.toml dependency table is empty), no `Command::new("llama-server")`, no subprocess. `moxllm serve` starts the self-built engine inside the same process.

### 2. Inference-time tuning, no weight changes

> Not a single byte of the weights changes. All quality control happens **at inference time** in our own sampler.

- **Adaptive sampling**: temperature / top-k / top-p / min-p / repeat penalty, all configurable, token-level;
- **Deterministic reproducibility**: given `--seed`, the same prompt yields the same output;
- **KV cache**: autoregressive generation reuses the attention cache token by token;
- **RoPE / RMSNorm / SiLU**: all key modern-LLM ops self-built, aligned with mainstream decoder-only architectures.

Tuning is set in-process via CLI (`--seed`) or `engine_core::InferenceTuning`, with no external config dependency.

### 3. Zero-dependency core, multi-platform

Kernel / tokenizer / sampler / weights / compute backends / HTTP / CLI parsing are pure Rust standard library — `cargo test` needs no network, 107 unit tests pass. Desktop (Tauri), Android, and WebAssembly can share the same self-built kernel.

### 4. Multi-device, multi-quantization, heterogeneous co-execution (0.4.0)

> Learning from mature engines, but offering more options and usages than any single one.

| Capability | Description | Flag/Command |
| --- | --- | --- |
| **Fast pure CPU** | Multithreaded row-split + 4-way unrolled dot product (SIMD style) | `--device cpu --threads N` |
| **GPU path** | GPU software SIMT backend; real CUDA/Vulkan/WebGPU backends implement the same trait | `--device cuda\|vulkan\|webgpu\|metal` |
| **CPU+GPU heterogeneous** | Offload chosen layers to GPU, keep the rest on CPU — both execute concurrently | `--device hybrid:cuda:8` |
| **Split strategies** | first / last / interleave / even layer placement | `--split first\|last\|interleave\|even` |
| **Weight quantization** | Q8 (1/4 weight size), Q4 (1/8), per-row symmetric | `--quant q8\|q4` |
| **Device detection** | Reports only real detected hardware; software paths clearly labeled | `moxllm devices` |
| **Real benchmark** | 6 configurations compared, stats from real operator counts | `moxllm bench` |
| **Auto selection** | `auto` suggests based on detection; override anytime with `--device` | `--device auto` |

**Honest note**: this sandbox has no real GPU, so `--device cuda` etc. run the **software SIMT path** (labeled `software`, never presented as hardware acceleration). Quantization shows little gain on the tiny builtin model (dim=32) — its benefit appears on large models. See [`docs/compute.md`](docs/compute.md); edge deployment (ARM64 NEON, heterogeneous split, WES sleep, thermal/battery, zero-silent-fallback) is in [`docs/edge-deployment.md`](docs/edge-deployment.md).

## Quick start (CLI)

```bash
moxllm --version                       # 0.4.0.0100
moxllm devices                         # detect compute devices (real + software, honestly labeled)
moxllm smoke                           # builtin tiny model, real forward pass (not mock)
moxllm smoke --device cpu --quant q8 --threads 4
moxllm smoke --device hybrid:cuda:1 --split interleave
moxllm bench                           # real benchmark across 6 device/quant configs
moxllm run --prompt "hello" --seed 42  # one-shot in-process generation
moxllm serve --port 8080 --device hybrid:cuda:1 --quant q8
moxllm serve --model ./my.mox --vocab ./vocab.txt --merges ./merges.txt --port 8080
```

## HTTP API (OpenAI compatible)

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | health check → `{"status":"ok","engine":"mox-native"}` |
| GET | `/v1/models` | model list → builtin `mox-tiny-builtin` |
| POST | `/v1/chat/completions` | chat completion, `stream=true` → SSE deltas + `[DONE]` |

## Connect to moxsh-terminal

```
AI settings → provider "Local model"
  Base URL: http://127.0.0.1:8080/v1
  Model:    mox-tiny-builtin (or your loaded .mox model name)
  API Key:  leave empty
```

No key, offline-capable, data never leaves the device.

## Model format

Proprietary `.mox` format: magic `MOXWGT\0\x01` + version + hyperparameters + named tensor table. See [`docs/model-format.md`](docs/model-format.md). The builtin tiny model (2 layers / dim 32 / 4 heads / vocab 262) needs no external file.

> Compatibility note: `engine.rs` / `backend.rs` / `runtime.rs` / `server.rs` / `tuning.rs` are the 0.1–0.2 multi-engine capability descriptors and config layer, kept for MFP protocol compatibility and parameter-naming reference. **Since 0.3.0 they take part in no real inference** — all real inference goes through `nn/*` + `engine_core.rs`.

## Status

| Item | Status |
| --- | --- |
| Self-built tensor ops + tokenizer + sampler | ✅ |
| Self-built decoder-only forward pass + KV cache | ✅ |
| Self-built `.mox` format + builtin tiny model | ✅ |
| In-process engine `NativeEngine` (kernel.inference) | ✅ |
| Pure-std OpenAI-compatible HTTP + SSE | ✅ |
| `moxllm smoke/run/serve` really runs self-built engine | ✅ |
| Multi-device: CPU multithread+SIMD / GPU software SIMT / heterogeneous | ✅ |
| Q8/Q4 quantization + 4 split strategies | ✅ |
| `devices` detection + `bench` real benchmark | ✅ |
| Zero third-party deps, 107 tests green, clippy clean | ✅ |
| GUI (Tauri desktop) | 🚧 planned |
| GUI / terminal local-model integration | 🚧 planned |
| Larger general model support (currently builtin tiny model) | 🚧 planned |

## License

MIT
