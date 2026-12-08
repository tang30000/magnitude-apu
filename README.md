<h1 align="center">Magnitude-APU</h1>

<p align="center"><strong>Magnitude fork with Double-Sandwich INT4 KV-Cache (<code>--kv-codec sandwich-int4</code>)</strong></p>

> [!NOTE]
> **Magnitude-APU** is a fork of [magnitudedev/magnitude](https://github.com/magnitudedev/magnitude) (Apache 2.0) that integrates **Double-Sandwich INT4 KV-Cache** (`ampome-apu-sandwich`) for long-context MoE inference on VRAM-constrained GPUs (e.g., 6 GB – 8 GB laptops).
>
> **Project Positioning**: This project serves as the **CPU-side software alternative (`ampome-apu-sandwich`) prior to the release of [Ampome](https://ampome.com)'s dedicated hardware Attention Accelerator**, offloading compressed INT4 middle-context KV storage and attention computation to host RAM + CPU AVX2 while keeping hot Sink/Local windows on GPU.

## What's New in Magnitude-APU (`--kv-codec sandwich-int4`)

- **Double-Sandwich KV Architecture**: Splits the KV cache into `[GPU BF16 Sink (4) | CPU AVX2 Split-Half INT4 Middle (-7 offset) | GPU BF16 Local (256)]`, keeping steady-state GPU KV memory constant regardless of context length.
- **Exact Online-Softmax Merge**: Computes GPU `[Sink | Local | Fresh]` and Middle INT4 branches independently and merges their unnormalized outputs with natural-base-`e` `(m, l)` statistics (`attention_sandwich_merge`).
- **SM80+ Tensor-Core MMA Prefill**: Both GPU and Middle INT4 prefill branches run `BM=64 × KEYS=32` BF16 Tensor-Core MMA (`mma.sync.aligned.m16n8k16`) with bank-conflict-free swizzled shared memory.
- **AVX2 Parallel Eviction & Auto Slab Reclaim**: Evicted BF16 KV slabs are quantized in parallel across all layers via AVX2 + Rayon, and temporary prefill slabs are automatically shrunk back to the CUDA pool when transitioning to decode so `ExpertBank` keeps maximum MoE VRAM slots.
- **Zero Regression**: Existing `--kv-codec affine-k8v4` and `--kv-codec dense` paths remain untouched.

### Measured 16K Long-Context Benchmark (`Qwen3-30B-A3B-Instruct-2507-Q4_K_M`)

Tested on **RTX 3060 Laptop (6 GB VRAM) + 16 GB System RAM** (`15,547` input tokens, 16K Passkey `839204`):

| KV Codec | 16K Passkey | Prefill Time | Prefill Throughput | Steady-State `gpu_kv` | VRAM MoE Slots |
| --- | :---: | :---: | :---: | :---: | :---: |
| Upstream `affine-k8v4` | PASS | `23.79 s` | `653.6 tok/s` | `694.36 MiB` | `21 / 32` |
| **`sandwich-int4` (APU)** | **PASS** | **`30.37 s`** | **`511.9 tok/s`** | **`144.16 MiB` (-79.2%)** | **`26 / 32`** |

*(Also verified PASS on 32K Passkey `28,047` tokens with `192.16 MiB` `gpu_kv` and `25/32` VRAM MoE slots.)*

### Build & Usage (Windows / CUDA)

```powershell
# Build release CLI inside inference/
cd inference
cargo build --release -p magnitude-engine-cli

# Run with Double-Sandwich INT4 KV-cache
.\target\release\magnitude-engine.exe `
  --model path\to\Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf `
  --device cuda `
  --context-tokens 16384 `
  --kv-codec sandwich-int4 `
  --port 18080
```

### Current Backend Support

- **Supported**: NVIDIA CUDA (SM80+ recommended) on `x86_64` with AVX2, `head_dim = 128` (e.g., Qwen3 / Qwen3-MoE).
- **Not Yet Implemented**: AMD / Vulkan, Apple Metal, and non-128 `head_dim` models for `--kv-codec sandwich-int4` (use default `affine-k8v4` or `dense` on those platforms).

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/icon-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/icon-light.svg">
    <img alt="Magnitude icon" src="assets/brand/icon-light.svg" width="120">
  </picture>
</p>

<h1 align="center">Magnitude (Upstream)</h1>

<p align="center"><strong>Run powerful open models on the hardware you already own</strong></p>

<p align="center">
  <a href="https://magnitude.dev/download"><img src="https://img.shields.io/badge/-Download-gray?style=flat-square&labelColor=0369a1&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmZmZmIiBzdHJva2Utd2lkdGg9IjIuMjUiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI%2BPHBhdGggZD0iTTEyIDN2MTIiLz48cGF0aCBkPSJtNyAxMCA1IDUgNS01Ii8%2BPHBhdGggZD0iTTQgMTd2MmEyIDIgMCAwIDAgMiAyaDEyYTIgMiAwIDAgMCAyLTJ2LTIiLz48L3N2Zz4%3D" alt="Download Magnitude"></a>
  <a href="https://docs.magnitude.dev"><img src="https://img.shields.io/badge/%F0%9F%93%95-Docs-0369a1?style=flat-square&labelColor=0369a1&color=gray" alt="Documentation"></a>
  <a href="https://discord.gg/EHt48pPWdC"><img src="https://img.shields.io/badge/-Discord-gray?style=flat-square&logo=discord&logoColor=white&labelColor=5865F2" alt="Discord"></a>
  <a href="https://x.com/usemagnitude"><img src="https://img.shields.io/badge/-Twitter-gray?style=flat-square&logo=x&logoColor=white&labelColor=000000" alt="Follow Magnitude on Twitter"></a>
  <a href="https://github.com/magnitudedev/magnitude/stargazers"><img src="https://img.shields.io/github/stars/magnitudedev/magnitude" alt="GitHub Repo stars"></a>
</p>

Magnitude is an open source inference engine that spreads models across your GPU, RAM, and SSD so they run on everyday Macs and PCs. It works on Apple Silicon, NVIDIA, AMD, Intel, or just a CPU. One click connects it to the agent you already use (Pi, OpenCode, Hermes, Codex, and more).

⭐ Help us reach more developers and grow the Magnitude community. Star this repo!

## Get started

Download the installer:

- **macOS:** [Apple silicon](https://magnitude.dev/api/installer?os=darwin&arch=arm64&package=dmg) · [Intel](https://magnitude.dev/api/installer?os=darwin&arch=x64&package=dmg)
- **Windows:** [x64](https://magnitude.dev/api/installer?os=windows&arch=x64&package=windows-exe)
- **Linux x64:** [.deb](https://magnitude.dev/api/installer?os=linux&arch=x64&package=deb) · [.rpm](https://magnitude.dev/api/installer?os=linux&arch=x64&package=rpm) · [.pkg.tar.zst](https://magnitude.dev/api/installer?os=linux&arch=x64&package=pacman)
- **Linux ARM64:** [.deb](https://magnitude.dev/api/installer?os=linux&arch=arm64&package=deb) · [.rpm](https://magnitude.dev/api/installer?os=linux&arch=arm64&package=rpm)

Setting up a server? Install the CLI only:

```sh
curl -fsSL https://magnitude.dev/install.sh | sh     # macOS / Linux
irm https://magnitude.dev/install.ps1 | iex          # Windows PowerShell
```

For more info, see [CLI only](https://docs.magnitude.dev/installation/cli-only). For Docker container installs, see [Docker](https://docs.magnitude.dev/installation/docker).

## Why Magnitude?

- **Use your whole machine:** streams experts from RAM and SSD, not just your GPU
- **Tuned to your chip:** compiles and optimizes kernels per model on your exact hardware
- **Works out of the box:** configures itself for your machine, no flags or manual tuning
- **Built for concurrent agents:** flexing KV memory and shared prefix caches
- **Works with your agent:** one click connects Pi, OpenCode, Hermes, Codex, and more
- **Free, private, open source:** no token costs, nothing leaves your machine, Apache 2.0

## How it runs on everyday hardware

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks/machines-dark.svg">
  <img alt="Decode speed of Qwen 3.8 Flash Next and DeepSeek V4.1 Flash across Mac mini M5 Pro, RTX 3090, DGX Spark, and RTX 5090" src="assets/benchmarks/machines-light.svg" width="800">
</picture>

[View full benchmarks →](https://magnitude.dev/benchmarks)

## FAQ

### How does it run models bigger than my memory?

Most large open models today are ultra sparse MoEs: they are split into hundreds of small parts called experts, and only ~5% activate for each token. Magnitude spreads the model into tiers (GPU VRAM holds the shared layers and most used experts, system RAM holds the next tier of frequently used experts, and your NVMe SSD holds the rest). On every token, Magnitude predicts and prefetches upcoming experts up from SSD to RAM to VRAM before the GPU needs them.

### Why is it faster than other local engines?

Other engines ship one-size-fits-all kernels, because tuning each model for each chip by hand would take forever. Magnitude tunes kernels automatically on your actual chip when you download a model, pairs each model with its best speculative decoding drafter, and predicts and prefetches streamed experts off RAM and SSD ahead of time. [See the full benchmarks.](https://magnitude.dev/benchmarks)

### What hardware do I need?

Any Apple Silicon, NVIDIA, AMD, or Intel GPU, or nothing but a CPU, on macOS, Linux, or Windows (desktop app, headless CLI, or Docker). VRAM needs to fit at least the active experts for a model; beyond that, the more experts you can cache in VRAM and RAM the faster it runs, and a faster NVMe SSD (like PCIe 5.0) speeds up anything that spills to disk. Magnitude profiles your machine and recommends the best models before you download anything.

### Which models can I run?

Any GGUF model from Hugging Face in a supported family, including fine-tunes and other people's quants. We write optimized kernels for each of the most popular open-weight families, including sparse MoE models that stream from RAM and SSD. See the families and the models we recommend at [magnitude.dev/models](https://magnitude.dev/models).

### Which agents work with it?

One click connects Pi, OpenCode, Hermes, OpenClaw, Codex, Claude Code, Oh My Pi, and Cline. Anything else works through the OpenAI-compatible API.

### Will streaming wear out my SSD or slow down my computer?

No. Streaming model weights from your SSD is strictly read-only, so it causes zero flash wear. Magnitude also uses direct uncached reads instead of OS disk swap, and dynamically shrinks KV memory when sessions go idle so your computer stays responsive.

### Is it free and private?

Yes. Magnitude is 100% free and open source under Apache 2.0. Prompts, files, and models stay on your machine, with no token costs, API keys, or internet connection needed once a model is downloaded.
