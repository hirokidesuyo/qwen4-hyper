# qwen4-hyper

High-speed, zero-dependency hybrid **GPU / CPU / NVMe** inference engine written from scratch in C++20 and CUDA for **Qwen4-35B-A3B** (35B total / 3B active MoE with Hyper-Connections, Gated DeltaNet, PLE N-gram Engram, and GQA) on Windows x64 + NVIDIA GPUs.

Designed to run a 35B MoE model at **33–38+ tok/s** even on a **6 GB VRAM laptop GPU + 16 GB RAM**—while scaling automatically to 8 GB / 12 GB / 16 GB+ VRAM and 32 GB+ RAM systems.

## Highlights

- **Zero Runtime CUDA Toolkit Dependency**: Dynamically loads `nvcuda.dll` (CUDA Driver API) at runtime. Ships as a single `qwen4-hyper.exe` + `qwen4_kernels.fatbin`.
- **Multi-Architecture GPU Support**: Multi-arch CUDA fatbin (`sm_75`, `sm_80`, `sm_86`, `sm_89` native SASS + `compute_89` PTX forward compatibility) supporting **RTX 20 / 30 / 40 / 50 series** and datacenter GPUs (Turing through Blackwell).
- **3-Tier Adaptive Expert Placement (VRAM / RAM / NVMe)**:
  - **Tier 0 (VRAM)**: Static hot experts + optional Second-Chance Clock dynamic VRAM LRU ring that promotes hot session experts asynchronously over PCIe (`cuMemcpyHtoDAsync`). Automatically skipped if all 10,240 experts fit in VRAM.
  - **Tier 1 (RAM)**: Contiguous 4 KiB-aligned RAM slab computed in parallel by a topology-aware AVX2/FMA spin-wait thread pool (auto-detects P-cores vs E-cores via `GetLogicalProcessorInformationEx`).
  - **Tier 2 (NVMe)**: Direct asynchronous `OVERLAPPED` Windows `ReadFile` DMA into a Clock-protected RAM LRU ring, overlapped with RAM-resident expert computation. Optional `--pack` builds a contiguous 4 KiB-aligned cache file without modifying original GGUFs.
- **Full CUDA Graph Execution**: Captures all 40 Transformer layers (30 Gated DeltaNet + 10 Full Attention), all 40 Shared Experts, and greedy LM Head into CUDA Graphs.
- **BasinKV 64K Context in Fixed 40 MiB VRAM**: Bounded-VRAM hot KV window (`W=2048`) with semantic Top-K cold KV block archival and refresh in pinned host RAM, supporting up to 65,536 tokens without OOM.
- **Built-in Web UI & OpenAI-Compatible HTTP/SSE Server**: Run `--serve` and open `http://127.0.0.1:8080/` in any browser for a zero-dependency chat UI (streaming SSE, collapsible `<think>` reasoning, Markdown + code copy, multi-session history, live VRAM/RAM/NVMe & BasinKV telemetry, and generation settings), alongside `/v1/models` and `/v1/chat/completions`.

## Benchmarks

Measured with `--bench 256` (BasinKV 64K enabled, greedy decoding) on a consumer laptop:
- **CPU**: Intel Core i7-12650H (6P + 4E, AVX2/FMA, 12 P-core threads auto-detected)
- **GPU**: NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)
- **RAM**: 16 GB DDR5 (~7 GB free)
- **Storage**: KIOXIA EXCERIA G2 NVMe SSD

| Quantization | Decode Speed | Prefill Speed | Expert Placement (VRAM / RAM / NVMe) | Decode Expert Hits (VRAM / RAM / NVMe) |
| :--- | :---: | :---: | :---: | :---: |
| **UD-IQ2_XS** (`qwen4_kernels.fatbin`) | **38.07 tok/s** (26.27 ms/tok) | 24.53 tok/s | 2,077 / 6,065 / 2,098 | 65.51% / 34.06% / 0.43% |
| **GSQ-RCO-IQ3_XXS** | **33.82 tok/s** (29.57 ms/tok) | 13.39 tok/s | 1,604 / 5,407 / 3,229 | 60.63% / 38.19% / 1.19% |

## Requirements

### Runtime
- Windows 10 / 11 (x64) with AVX2 + FMA + F16C CPU
- NVIDIA GPU (Turing `sm_75` / RTX 20 series or newer) with up-to-date NVIDIA display driver (`nvcuda.dll`)
- Qwen4-35B-A3B GGUF model (single-file or 2-shard split GGUF)

### Supported Quantizations
- **Routed MoE Experts**: `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`
- **Dense / Attention / Shared Experts**: `F32`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`
- **Token Embeddings**: `BF16`, `Q8_0`, `IQ4_NL`
- **PLE N-gram Table**: `Q8_0`, `IQ4_NL`

### Build Dependencies
- Visual Studio 2022 (or Build Tools) with **Desktop development with C++** (`cl.exe`)
- CUDA Toolkit (`nvcc`) installed either natively on Windows **or** inside WSL2

## Building

```powershell
# Default: builds qwen4-hyper.exe + multi-arch qwen4_kernels.fatbin
.\build.ps1

# Optional: build PTX-only kernel (qwen4_kernels.ptx, JIT-compiled by driver)
.\build.ps1 -PtxOnly

# Optional: specify a WSL distro when using WSL nvcc fallback
.\build.ps1 -WslDistro Ubuntu-24.04
```

`build.ps1` automatically locates Windows native `nvcc.exe` (falling back to WSL `nvcc` if absent) and Visual Studio `vcvars64.bat` via `vswhere.exe`.

## Usage

For 2-shard split GGUF models (`*-00001-of-00002.gguf` + `*-00002-of-00002.gguf`), passing shard 1 via `-m` automatically detects shard 2 in the same directory.

### Single Prompt
```powershell
.\qwen4-hyper.exe -m path\to\Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf `
  -p "Explain the architecture of Mixture-of-Experts models concisely."
```

### Interactive Multi-Turn Chat
```powershell
.\qwen4-hyper.exe -m path\to\Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf `
  --pack experts.pack --chat --temp 0.6
```
In chat mode: `/reset` clears KV/GDN state, `/ctx` shows BasinKV memory usage, `/think` toggles `<think>` mode, and `exit` quits.

### OpenAI-Compatible HTTP/SSE Server
```powershell
.\qwen4-hyper.exe -m path\to\Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf `
  --pack experts.pack --serve --host 127.0.0.1 --port 8080
```

### Benchmark
```powershell
.\qwen4-hyper.exe -m path\to\Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf `
  --pack experts.pack --bench 256
```

## CLI Options

| Flag | Default | Description |
| :--- | :---: | :--- |
| `-m, --model <path>` | *(required)* | Path to GGUF model (single file or shard 1; auto-detects shard 2) |
| `--shard1 <path>` | — | Alias for `--model` |
| `--shard2 <path>` | *(auto)* | Explicit path to shard 2 (containing `per_layer_token_embd.weight`) |
| `--pack <path>` | *(off)* | Contiguous expert pack cache file (created once; original GGUF is read-only) |
| `--profile <path>` | *(off)* | Optional expert frequency profile (`<layer> <expert> <hits>`) for VRAM/RAM priority |
| `--kernel <path>` | *(auto)* | Explicit `.fatbin` / `.ptx` / `.cubin` path (alias: `--cubin`) |
| `--threads <N>` | `auto` | CPU threads for cold experts (auto-detects P-core count) |
| `--vram-reserve <MiB>` | `500` | Free VRAM headroom to leave for OS / display |
| `--ram-experts <MiB>` | `0` (auto) | RAM budget for warm experts (`0` = available physical RAM minus 768 MiB) |
| `--max-ctx <N>` | `65536` | Maximum context length via BasinKV (`W=2048` hot VRAM window) |
| `-p, --prompt <text>` | — | Run a single prompt with Qwen chat template |
| `--raw-prompt <text>` | — | Run a raw prompt without chat template |
| `--prompt-file <path>` | — | Read UTF-8 prompt from file |
| `--system <text>` | — | Optional system prompt |
| `-n, --max-tokens <N>` | `-1` | Max generated tokens (`-1` = unlimited until EOS / `max-ctx`) |
| `--temp <T>` | `0.0` | Sampling temperature (`0.0` = greedy) |
| `--top-k <K>` | `20` | Top-K sampling |
| `--top-p <P>` | `0.95` | Top-P (nucleus) sampling |
| `--seed <S>` | `42` | RNG seed |
| `--think` | `false` | Enable thinking mode (`<think>`) |
| `--bench [N]` | `128` | Run decode speed benchmark for `N` tokens |
| `--chat` | — | Interactive multi-turn chat mode |
| `--serve` | — | Start OpenAI-compatible HTTP/SSE server |
| `--host <addr>` | `127.0.0.1` | Server bind address |
| `--port <N>` | `8080` | Server port |
| `--model-id <name>` | `qwen4-35b-a3b` | Model ID reported by `/v1/models` |

## Architecture Overview

```text
src/
├── main.cpp           # CLI, chat loop, benchmark harness, Ctrl+C handling
├── engine.hpp         # Qwen4-35B-A3B forward pass, 3-tier expert placement, CUDA Graphs
├── kernels.cu         # Custom CUDA kernels (IQ1–IQ3 / K-quant GEMV, HC, PLE, GDN, GQA, MoE)
├── cpu_experts.hpp    # AVX2/FMA IQ1–IQ3 dot kernels & topology-aware spin-wait thread pool
├── basin_kv.hpp       # BasinKV bounded-VRAM (W=2048) + host cold KV manager (64K context)
├── cuda_drv.hpp       # Dynamic nvcuda.dll (CUDA Driver API) loader
├── gguf.hpp           # Zero-copy Windows memory-mapped GGUF v3 reader
├── quant_tables.hpp   # GGML IQ1/IQ2/IQ3/IQ4 lookup tables
├── tokenizer.hpp      # Byte-level BPE tokenizer & Qwen chat template
└── http_server.hpp    # Lightweight Winsock2 OpenAI-compatible HTTP/SSE server
└── webui.hpp          # Embedded zero-dependency Web UI served at GET /
```

## License

MIT License — see [LICENSE](LICENSE).
