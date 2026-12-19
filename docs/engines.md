# 推理引擎参考笔记（历史调研底稿）

> **⚠️ 定位说明（0.3.0 起）**：mox-llm-studio 已是**纯自研、内置、零第三方依赖**的推理引擎。
> 本文是 0.1–0.2 时期为设计自研算子/采样器/参数体系而整理的**第三方引擎调研底稿**，
> 保留作为算子实现与参数命名的参考（例如采样参数语义、环境变量覆盖机制）。
> **它不代表当前 runtime 依赖或调用任何第三方引擎**——真实推理全部走 `src/nn/*` + `src/engine_core.rs`。
> 0.4.0 起，多设备计算架构的参考来源与自研对照见 [`compute.md`](compute.md)（candle/ggml/ONNX/llama.cpp 等）。
> 新接口请优先阅读 [`model-format.md`](model-format.md)、[`compute.md`](compute.md) 与 [README](../README.md)。

---

> 本文记录 mox-llm-studio 早期调研各引擎时用到的**真实参数、命令与能力边界**。
> 事实以 2026-12 抓取的上游源码与文档为准，每条关键事实附来源；上游改动快，命令复制前先看来源链接。
> 标注「未核验」的项表示未从一手源码确认，不作为实现依据。

## 1. 总览：三条路线，各自的角色

| 引擎 | 路线 | 核心产物 | 擅长 | 在本项目中的位置 |
| --- | --- | --- | --- | --- |
| llama.cpp | 通用推理底座 | GGUF 量化模型 | 全平台、CPU 优化最成熟、推测解码最全 | 首选底座，`serve` 计划的生产者 |
| llamafile | 单文件分发 | 自启动可执行文件 | 免安装、CPU 单文件跑模型 | 打包管线的参考原型 |
| MLC LLM | 编译先行 | 按设备预编译的模型库 | WebGPU / 移动端 / 跨 GPU | 浏览器与移动端的参考实现 |
| ONNX Runtime GenAI | 生态集成 | ONNX 模型 | Windows NPU / DirectML / OpenVINO | Windows NPU 场景的备选适配器 |

四者的共同点是都能提供或接近 OpenAI 兼容接口，差异在于**什么在编译期决定、什么在运行期可调**，这正是本项目「多引擎抽象 + 推理时特调」的分界依据。

## 2. llama.cpp：参数体系与可复制命令

### 2.1 声明式参数表：`common_arg` 与 `LLAMA_ARG_*`

llama.cpp 的参数定义在 `common/arg.cpp`，用 `common_arg(name).set_env("LLAMA_ARG_XXX")` 把短名、长名、环境变量名绑在同一处；解析时命令行优先于环境变量，布尔参数自动支持反向变量 `LLAMA_ARG_NO_*`。[来源](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/common/arg.cpp)

| 短名 | 长名 | 环境变量 | 用途 |
| --- | --- | --- | --- |
| `-t` | `--threads` | `LLAMA_ARG_THREADS` | 生成线程数 |
| `-c` | `--ctx-size` | `LLAMA_ARG_CTX_SIZE` | 上下文窗口 |
| `-n` | `--predict` | `LLAMA_ARG_N_PREDICT` | 最大生成 token |
| `-b` | `--batch-size` | `LLAMA_ARG_BATCH` | 逻辑 batch |
| `-ub` | `--ubatch-size` | `LLAMA_ARG_UBATCH` | 物理 ubatch |
| — | `--temp` | `LLAMA_ARG_TEMPERATURE` | 采样温度 |
| — | `--top-k` | `LLAMA_ARG_TOP_K` | top-k 采样 |
| — | `--top-p` | `LLAMA_ARG_TOP_P` | top-p 采样 |
| — | `--min-p` | `LLAMA_ARG_MIN_P` | min-p 采样 |
| — | `--flash-attn` | `LLAMA_ARG_FLASH_ATTN` | Flash Attention 开关 |

**对 moxllm 的启示**：参数名、默认值、环境变量名应该集中在一处声明，由同一份表生成 `--help` 与解析逻辑；环境变量做默认值、命令行覆盖。这套做法已经在 `src/cli.rs` 的 `MOX_LLM_*` 实现中沿用。

> `--model → LLAMA_ARG_MODEL` 在抓取的 `arg.cpp` 片段中未出现，但官方 Docker Compose 示例确认该环境变量有效；写示例时优先引用已验证的用法。[来源](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md)

### 2.2 server：OpenAI 兼容端点、监听与并发

`llama-server` 明确标注 OpenAI 兼容的端点只有四个：`GET /v1/models`、`POST /v1/completions`、`POST /v1/chat/completions`、`POST /v1/embeddings`。[来源](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md)

需要注意的边界：

- `/v1/rerank`、`/v1/reranking` 是内部 `/reranking` 的别名，文档明确写着**不是 OpenAI 兼容**；`/v1/health` 是健康检查别名，公开无需 API key。不要把 `/v1/rerank` 写进 OpenAI 兼容清单。
- 监听默认是 `127.0.0.1:9931`（**不是 8080**），另有 `--reuse-port`、`--api-prefix PREFIX`。本项目生成启动计划时显式指定 `-p 8080`，是为了对齐 moxsh-terminal 的 Local 端点约定。
- 并发由 `-np/--parallel`（默认 -1 自动）、continuous batching（默认开，`--no-cont-batching` 关闭）、统一 KV cache（`-kvu`）三者共同决定，另有 `--threads-http`。
- 生成线程与 prompt/batch 线程可分开：`-t` 与 `-tb/--threads-batch`；草稿模型还有 `--spec-draft-threads/-td`。
- prompt 缓存默认开启（`--cache-prompt`），`-cram/--cache-ram` 默认 8192 MiB，`-sps/--slot-prompt-similarity` 默认 0.10。本项目「技能提示词 KV 复用」对齐这套语义。

### 2.3 推测解码：参数名以最新源码为准

早期笔记里的 `--spec-type draft`、`--spec-type mtp`、`--draft-n N` **都不是合法参数**，复制后会直接报错。当前源码的正确写法如下。[来源](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md)

- 草稿模型：`--spec-draft-model`、`-md`、`--model-draft`；HF 仓库用 `--spec-draft-hf/-hfd`。不存在独立的 `--draft` 开关。
- 推测方式 `--spec-type` 的合法值包括 `none`、`draft-simple`、`draft-eagle3`、`draft-dflash`、`draft-dflash2`、`draft-dspark`、`draft-lilicorr`、`draft-mtp`、`ngram-cache`、`ngram-simple`、`ngram-map-k`、`ngram-map-k4v`、`ngram-mod`；可用逗号组合，`--spec-default` 启用 `ngram-mod`。
- 草稿长度：`--spec-draft-n-max`（默认 3）、`--spec-draft-n-min`、接受阈值 `--spec-draft-p-split`（默认 0.10）。没有 `--draft-n`。
- 草稿模型卸载层数：`--spec-draft-ngl/-ngld`。

可直接复制的例子：

```bash
# EAGLE-3：需要先用 convert_hf_to_gguf.py --target-model-dir 转换草稿模型
llama-server -m Qwen3-4B.gguf -md Qwen3-4B-eagle3.gguf --spec-type draft-eagle3

# DFlash：块扩散草稿，配合 flash attention
llama-server -m model.gguf -md draft.gguf --spec-type draft-dflash \
  --spec-draft-n-max 15 -fa on --jinja

# n-gram：无需草稿模型，CPU 场景最实际的入口
llama-server -m model.gguf --spec-type ngram-simple --spec-draft-n-max 64
```

「无损」指输出仍服从目标模型分布（modified rejection sampling），但不代表逐字节一致：长序列下不同 kernel 与浮点误差会有差异。

### 2.4 编译期后端 vs 运行期开关

后端是编译期决定的，构建时可多后端共存；卸载层数与采样则是运行期的。[来源](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/build.md)

| 决策阶段 | 项目 | 典型开关 |
| --- | --- | --- |
| 编译期 | GPU 后端 | `-DGGML_CUDA=ON`、`-DGGML_VULKAN=ON`、`-DGGML_HIP=ON -DGPU_TARGETS=gfx...`；Metal 在 macOS 默认开，用 `-DGGML_METAL=OFF` 关 |
| 编译期 | CPU 加速 | `-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS`、`-DGGML_NATIVE=ON/OFF`、`-DGGML_CPU_KLEIDIAI=ON` |
| 编译期 | 更多后端 | MUSA / HRX / CANN / OpenCL / WebGPU；`GGML_BACKEND_DL` 可编成动态加载 |
| 运行期 | 设备选择 | `--device`、`--list-devices`、`--device none` 禁用 GPU |
| 运行期 | 卸载层数 | `-ngl/--n-gpu-layers` |
| 运行期 | 采样 / 上下文 / KV 量化 / 推测 | 见 2.2、2.3 |

`GGML_ACCELERATE`、`GGML_SYCL`、`GGML_OPENVINO` 在一手构建页没有精确 `-D` 示例（Mac Accelerate 描述为默认启用），不要写成确定命令。

**分界线**：后端编译、量化格式转换在编译期；卸载层数、采样、上下文、KV cache 量化、推测解码开关在运行期。`GGML_BACKEND_DL` + 运行时 `--device` 可以模糊这条线，但产物仍需在编译期准备好。

### 2.5 从零到 CPU 推理的最短命令链

```bash
cmake -B build && cmake --build build --config Release -j 8
./build/bin/llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF
```

第二条命令连模型下载都省了。带 GPU 支持的构建想强制 CPU，用 `--n-gpu-layers 0` 或 `--device none`，不需要换二进制。CPU 调优最小集是 `-t <核数> -c <上下文> -fa on`。[来源](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/README.md)、[构建页](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/build.md)

## 3. llamafile：单文件分发的工程细节

llamafile 把 llama.cpp、模型权重与 Cosmopolitan Libc 打成一个自启动可执行文件，跨平台、免安装。[技术细节](https://docs.mozilla.ai/llamafile/reference/technical_details)

- **免安装的本质**是 APE（Actually Portable Executable）+ `mmap()`：启动时释放 8KB loader，映射可执行文件与权重；权重 ZIP 做页对齐后可直接把指针交给 GPU。页对齐需要自写约 500 行 zipalign 代码，工程难点在这里，不在推理算法。
- **CPU 特调是运行时分派**：当前源码 `llamafile/sgemm.cpp` 的 `GemmFuncs` 用 `X86_HAVE(AVX/FMA/AVX2/AVX512F/VNNI/BF16)` 在 avx → fma → avx2 → avxvnni → avx512f → zen4 之间选择；ARM 用 `getauxval(AT_HWCAP)` 选 arm80/arm82；可用 `LLAMAFILE_DISABLE_SGEMM` 关闭。[来源](https://raw.githubusercontent.com/mozilla-ai/llamafile/main/llamafile/sgemm.cpp)
- **精度补偿**：tinyBLAS 用 Kahan 求和抑制 F32/F16/BF16 舍入误差增长，这是手写 matmul 能实用的关键。[来源](https://deepwiki.com/mozilla-ai/llamafile/4.2-cpu-backend)
- **CPU 要求**：当前支持文档要求 AMD64 至少支持 AVX，LAM/AVX512/AVX2/FMA/F16C/VNNI 按条件启用；ARM64 需 ARMv8a 以上。[来源](https://docs.mozilla.ai/llamafile/reference/support)

> 早期笔记写的 `check_cpu.c` + `__attribute__((constructor(101)))` + 「缺 SSE3 报错退出」是旧版机制，当前 0.10.x 源码中未核验到，不应作为现状写进文档。

**两层 CLI** 是值得借鉴的设计：wrapper 层提供 `--server` / `--chat` / `--cli` / `--gpu MODE` 等，透传层直接接受 llama.cpp 原生参数；帮助按模式分视图（`--help` / `--server --help` / `--chat --help` / `--cli --help`）。[来源](https://github.com/xiv3r/llamafile/blob/main/docs/cli_arguments.md)

```bash
./model.llamafile                          # 默认 chat + 8080 server
./model.llamafile --cli -p "..."           # 一次性 CLI 推理
./model.llamafile --server --host 0.0.0.0 --port 8080
./model.llamafile --gpu disable            # 强制 CPU
```

**对 moxllm 的启示**：`serve` / `run` 子命令 + 引擎参数透传对应两层 CLI；启动器应在加载前探测 CPU 能力，再决定量化档与后端，而不是崩了再处理。

## 4. MLC LLM：编译态与运行态分离

MLC LLM 用 TVM 把模型预编译成按设备命名的模型库，运行态只加载产物。[编译文档](https://raw.githubusercontent.com/mlc-ai/mlc-llm/main/docs/compilation/compile_models.rst)

**注册的 CLI 子命令**只有 `compile` / `convert_weight` / `gen_config` / `chat` / `serve` / `package` / `calibrate` / `router`，主入口按子命令懒加载。[来源](https://raw.githubusercontent.com/mlc-ai/mlc-llm/main/python/mlc_llm/__main__.py)

> `check_device` **不是**注册的 CLI 子命令，只有内部设备探测模块 `python/mlc_llm/cli/check_device.py`。早期笔记把它列成子命令是错的。[来源](https://raw.githubusercontent.com/mlc-ai/mlc-llm/main/python/mlc_llm/cli/check_device.py)

编译与运行各有各的参数，量化在编译阶段是强制项：

```bash
# 编译：输入是 mlc-chat-config.json，产物按设备命名；--output 必填
mlc_llm compile ./dist/Llama-2-7b-chat-hf-q4f16_1-MLC/mlc-chat-config.json \
  --device cuda -o dist/libs/llama-2-7b-q4f16_1-cuda.so

# 权重转换与模型编译是两步，量化在转换阶段强制
mlc_llm convert_weight <config> --quantization q4f16_1 -o <output>

# 运行：--model-lib 加载编译产物，--overrides 调整运行期配置
mlc_llm chat Llama-2-7b-chat-hf-q4f16_1-MLC --model-lib <path> --device cuda:0
mlc_llm serve Llama-2-7b-chat-hf-q4f16_1-MLC --model-lib <path> --host 127.0.0.1 --port 8000
```

`serve` 默认端口是 **8000**，提供 `GET /v1/models`、`POST /v1/chat/completions`（`/docs` 列出全部）。运行态 `--overrides` 可调整 `context_window_size`、`prefill_chunk_size`、`sliding_window_size`、`tensor_parallel_shards`；`--speculative-mode` 支持 `disable/small_draft/eagle/medusa`。[REST 文档](https://raw.githubusercontent.com/mlc-ai/mlc-llm/main/docs/deploy/rest.rst)

> 参数名 `--model-lib-path` / `--model-id` 未核验，当前源码是 `--model-lib` + 位置参数 `MODEL`。

**对 moxllm 的启示**：引擎注册表描述能力、启动计划描述运行时配置，两者的分层与 MLC 的编译态/运行态分离一致。

## 5. 推理时特调：能调什么、什么要重编译

| 维度 | 可调时机 | 具体项 |
| --- | --- | --- |
| 采样 | 运行时 | temperature / top_k / top_p / min_p、repeat / presence / frequency penalty |
| KV cache 量化 | 运行时 | `-ctk` / `-ctv`，可选 f32/f16/bf16/f8_e4m3/q8_0/q4_0/q4_1/iq4_nl/q5_0/q5_1，默认 f16 |
| Flash Attention | 运行时 | `-fa/--flash-attn [on\|off\|auto]`，降低 KV 占用（具体降幅未核验，不写百分比） |
| 上下文窗口 | 运行时 | `-c/--ctx-size`，但受模型训练上限约束（`0` 从模型读） |
| 推测解码 | 运行时 | `--spec-type`、`-md`、`--spec-draft-n-max`、`--spec-draft-threads`；部分 draft 模型需先转换 |
| 卸载层数 | 运行时 | `-ngl`，决定多少层放到 GPU |
| GPU/CPU 后端 | 编译期 | `-DGGML_*`；`GGML_BACKEND_DL` 可动态加载、`--device` 运行时选择 |
| 模型量化格式 | 编译/转换期 | GGUF 量化在转换阶段定；MLC 的量化在 `convert_weight` 阶段强制 |

**结论**：本项目「推理时特调不改权重」的边界是站得住的——采样、KV 量化、上下文、推测开关、卸载层数都在运行时；只有后端与权重格式属于编译/转换期决策。

## 6. 选型建议

| 场景 | 推荐 | 理由 |
| --- | --- | --- |
| 桌面 CPU / 无独显 | llama.cpp（GGUF Q4_K_M，`--cache-prompt`） | 纯 CPU 构建无需 GPU SDK，量化后内存占用低 |
| NVIDIA 独显 | llama.cpp（`-ngl` 全量卸载） | 后端编译期开启 CUDA，运行期控制层数 |
| Apple Silicon | llama.cpp（Metal）或 MLC LLM（Metal 编译产物） | Metal 在 macOS 默认开启 |
| Windows NPU | ONNX Runtime GenAI（DirectML/QNN） | 生态集成度高 |
| 浏览器 / 移动 Web | MLC LLM（WebGPU 编译产物） | 与 moxwebgpu 的 WebGPU 路线契合 |
| 免安装单文件分发 | llamafile 打包 | APE + mmap，双击即跑 |

> 早期笔记里有一张「Ollama / llama.cpp / vLLM 速度量级」表，因缺少可追溯的一手来源已移除。性能数据受硬件、温度、prompt 长度影响极大，需要在目标机器上实测后再写具体数字。

## 7. moxllm CLI 特调速查（可复制命令）

> 每条命令都能先加/改成 `moxllm plan` 核对：只打印启动计划、不执行。
> 本节只写运行期可复制的 moxllm 命令；编译期/转换期准备项单独标注，`moxllm` 不会替你编译模型或二进制。
> 后端按 MFP `inference-backend` 插槽解析（见 moxsh-terminal/docs/plugin-fabric-protocol.md §3），可由插件按同名替换；`market.*`/`kernel.*` 保留名拒绝注册。

```bash
moxllm backends                          # 列出已注册推理后端及能力（含编译期/运行期分界）
moxllm use llama.cpp                     # 选默认后端，写入 ~/.config/moxllm/backend
moxllm plan -m qwen3-4b.gguf             # 只打印计划，核对 --spec-type 等参数
moxllm mfp                               # 以 MFP 插件进程运行（stdin/stdout NDJSON）
```

`use` 的配置目录可用 `MOX_LLM_CONFIG_DIR` 覆盖；任何命令都能用 `--backend <name>` 临时覆盖默认选择。

| 场景 | 可复制命令 | 生成的关键上游参数 | 时机 |
| --- | --- | --- | --- |
| CPU 多线程 | `moxllm plan -m qwen3-4b.gguf -t 8 -c 8192 --temp 0.7 --top-p 0.95` | `-t 8 -c 8192 --temp 0.7 --top-p 0.95` | 运行期（§2.1/§2.2） |
| 独立草稿模型 | `moxllm plan -m qwen3-4b.gguf --speculative draft -md qwen3-0.6b-draft.gguf` | `-md … --spec-type draft-simple` | 运行期（§2.3） |
| EAGLE-3 | `moxllm plan -m qwen3-4b.gguf --speculative eagle3 -md qwen3-4b-eagle3.gguf` | `-md … --spec-type draft-eagle3` | 开关运行期；草稿模型需转换期准备（§2.3） |
| n-gram 免草稿 | `moxllm plan -m qwen3-4b.gguf --speculative ngram` | `--spec-type ngram-simple --spec-draft-n-max 8` | 运行期；没有 `--draft-n`（§2.3） |
| 量化模型 | `moxllm plan -m qwen3-4b-q4_k_m.gguf -c 8192` | `-m …q4_k_m.gguf -c 8192` | 权重格式 Q4_K_M 是转换期决定；`-c` 运行期（§5） |

- `--spec-type` 只接受 §2.3 列出的合法值；上表三种推测模式分别产出 `draft-simple` / `draft-eagle3` / `ngram-simple`，测试逐项核对且禁止生成 `--draft-n`。
- `moxllm` 目前暴露的运行期开关是 `-m/--model`、`--backend`、`-e/--engine`、`--host`、`-p/--port`、`-c/--ctx-size`、`-t/--threads`、`--temp`、`--top-p`、`--speculative`、`-md/--draft`；`--flash-attn`、`-ngl`、`--device` 等上游参数请用 `llama-server` 直接调用（见 §2.4），本 CLI 不假装支持。
- 一份配置默认生成 `--cache-prompt`（运行期 prompt 缓存）；`--flash-attn` 与 GPU 后端/量化格式需编译期或转换期准备（§2.4/§5）。

**极小模型冒烟（真实执行，失败不伪装成功）**：

```bash
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF          # 下载 0.8B 极小 GGUF（§2.5）
moxllm smoke -m <上一步保存的.gguf路径> -t 4      # 调用 llama-cli -m … -p "Reply with OK" -n 8 -st
```

无 `-m` 或模型文件不存在时 `smoke` 明确报错并给上述下载指引，退出码 1；缺少 `llama-cli` 执行器同样报错，不会打印假的“成功”。一次性生成的 `-m/-p/-n/-st` 来自 [llama.cpp tools/cli/README.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/cli/README.md)；若只构建了新版 `llama` 入口，需先提供 `llama-cli` 可执行文件，或用 `plan` 核对命令后手动执行。

**事实来源**（与本文前面各节一致）：[参数表 common/arg.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/common/arg.cpp)、[推测解码 docs/speculative.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md)、[编译期后端 docs/build.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/build.md)、[server README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md)。性能数字需目标机实测，此处不给出。
