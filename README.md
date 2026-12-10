# ZenAttention

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![GPU](https://img.shields.io/badge/GPU-Blackwell_SM120-76B900.svg)](#requirements)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%2B-76B900.svg)](#build-from-source)

**4-bit (NVFP4) attention computed directly on a quantized KV cache for streaming video diffusion on NVIDIA Blackwell GPUs.**

Streaming video diffusion models attend to a key–value (KV) cache of past frames at every denoising step. Existing low-bit attention kernels (SageAttention2++, SageAttention3) keep the cache in bf16 and requantize the entire window on every call, whereas existing 4-bit KV caches (LongLive 2.0) dequantize back to bf16 before attention. **ZenAttention** bridges both halves: each finished chunk is quantized once into NVFP4 records, older frames are attended to directly in 4-bit tensor-core arithmetic with closed-form bias corrections, and the newest cached frame stays in an 8-bit tier sharing one online softmax.

- **Fastest on every model measured:** **628 effective TOPS** per call on an RTX 5090 (**1.45×** SageAttention2++, **3.4×** FlashAttention-2). Across eight streaming video and world models, self-attention is **2.6–3.5×** faster than bf16 and **1.23–1.50×** faster than SageAttention2++.
- **End-to-end denoising speedups:** 1-minute Self-Forcing videos denoise in **52.2 s** vs. **98.8 s** with bf16 (**1.89×**, and **1.21×** over SageAttention2++). LongLive-2.0-5B with its 4-bit (W4A4) linear layers runs **1.84×** faster than LongLive 2.0's official 4-bit release (**1.18×** over SageAttention2++ with the same weights).
- **One-third the KV-cache memory:** Cuts KV-cache memory to **33–35% of bf16** (**1.94 vs. 5.62 GiB** on Self-Forcing; **3.23 vs. 9.67 GiB** on LongLive-2.0-5B), reducing peak denoising VRAM on LongLive-2.0-5B from **24.3 to 17.5 GiB**.
- **bf16 / 8-bit quality:** Matches bf16 and 8-bit attention on VBench across all **946** Self-Forcing prompts (11 s), 128 MovieGen prompts (60 s), and LongLive-2.0-5B (VBench-Long). Latent detail stays within **0.7%** of bf16 across all eight models, whereas SageAttention3 loses **4–28%** and is flagged in 10/21 VBench cells.
- **Drop-in integration:** A single `install(...)` call for Self-Forcing, LongLive-1.3B, and LongLive-2.0-5B—no retraining and no weight modifications.

## Measured performance

<img src="assets/overview_advantages.png" alt="Left: effective TOPS of one attention call (4.7K queries x 23.4K keys, RTX 5090): FlashAttention-2 183, SageAttention3 432, SageAttention2++ 433, ZenAttention 628 (1.45x). Middle: LongLive-2.0-5B, one 64-second 704x1280 video, denoising time: with bf16 linear layers bf16 attention 164.6 s, LongLive 2.0 NVFP4 KV cache 164.8 s, SageAttention2++ 119.8 s, ZenAttention 107.3 s; with 4-bit (W4A4) linear layers LongLive 2.0's 4-bit release 126.4 s, ZenAttention 68.8 s (1.84x). Right: self-attention speedup against SageAttention2++ on eight streaming models: Self-Forcing 1.46x, Causal Forcing 1.48x, Context Forcing 1.42x, CausVid 1.50x, LongLive-1.3B 1.35x, LingBot-World v2 1.23x, LongLive-2.0-5B 1.24x, ABot-World-0 1.37x" width="920">

| Metric | Setting | ZenAttention | Baselines |
|---|---|---|---|
| Single attention call | 4.7K queries × 23.4K keys | **628 TOPS** | 433 SageAttention2++ (1.45×); 183 FlashAttention-2 (3.4×) |
| Self-attention per video | Self-Forcing, 60 s | **17.3 s** | 25.4 s SageAttention2++ (1.46×); 56.9 s bf16 (3.3×) |
| Full denoising network | Self-Forcing, 60 s | **52.2 s** | 63.0 s SageAttention2++ (1.21×); 98.8 s bf16 (1.89×) |
| Full denoising network | LongLive-2.0-5B, 64 s | **107.3 s** | 119.8 s SageAttention2++ (1.12×); 164.6 s bf16 (1.53×) |
| Full denoising (W4A4 linear) | LongLive-2.0-5B, 64 s | **68.8 s** | 126.4 s LongLive 2.0 4-bit release (1.84×); 1.18× vs. SageAttention2++ |
| KV-cache memory | Self-Forcing, 21-frame window | **1.94 GiB** | 5.62 GiB bf16; 2.83 GiB 8-bit persistent cache |
| KV-cache memory | LongLive-2.0-5B, 32-frame window | **3.23 GiB** | 9.67 GiB bf16 |
| Peak denoising VRAM | LongLive-2.0-5B, 64 s (bf16 weights) | **17.5 GiB** | 24.3 GiB bf16; 24.6 GiB SageAttention2++ |
| VBench (21 cells) | Self-Forcing (946 @ 11 s; 128 @ 60 s) | **0/21 flagged** | SageAttention3 flagged in 10/21 and 14/21 |
| Latent detail | Eight streaming models | **within 0.7% of bf16** | SageAttention3 loses 4–28% |

All measurements use compiled kernels on a single NVIDIA RTX 5090 in each model's official inference pipeline. See [Comparison and analysis](docs/comparison.md) for the full breakdown.

## How it works

<img src="assets/overview_architecture.png" alt="Overview of ZenAttention in four panels. (a) A finished chunk is written once as NVFP4 records with the statistics for the corrections. (b) The kernel: an FP4 tier reads the records as stored (FP4 product, corrected score with one fused multiply-add, online softmax with dithered rounding, FP4 product) and an 8-bit tier covers the newest cached frame and the current chunk; both update one online softmax state. (c) Each bias of FP4 attention and its closed-form correction. (d) The 21-frame cache window of a rollout, with 17 older frames in the FP4 tier and 4 frames in the 8-bit tier, and the thread block of the kernel: one producer warp and 11 consumer warps per SM" width="920">

When a chunk finishes denoising, ZenAttention quantizes it once to NVFP4 and writes it into a ring buffer alongside compact per-key statistics. Advancing the sliding window updates only an index table—nothing is requantized. At each denoising step, only the incoming queries are quantized. The current chunk and the newest cached frame execute in an 8-bit tier (INT8/FP8), while all older cached frames execute directly on the stored 4-bit records. Closed-form bias corrections apply in a single fused multiply-add (FMA) per score, and both tiers share one online softmax inside a single CUDA kernel. See [Method](docs/method.md) and [Related work](docs/related_work.md) for details.

## Requirements

- **GPU:** NVIDIA Blackwell with FP4 tensor-core support (compute capability 12.0, e.g., RTX 50 series / RTX PRO Blackwell). Tested on **RTX 5090** and **RTX PRO 6000 Blackwell**.
- **OS & runtime:** Linux x86-64. The prebuilt binary targets Python 3.10 and the exact PyTorch/CUDA runtime listed in [`zen_attention/_bin/BUILD_INFO.txt`](zen_attention/_bin/BUILD_INFO.txt). For any other Python or PyTorch version, [build from source](#build-from-source).
- **Kernel limits:** `head_dim = 128`, `batch_size = 1`, up to `7,168` queries per call, and up to `8` cached chunk slots.

## Quick start

```bash
git clone --depth 1 https://github.com/ZenCompute/ZenAttention.git
cd ZenAttention
pip install -e . --no-build-isolation --no-deps   # optional: installs `zen_attention` into the active environment
```

If your environment matches [`BUILD_INFO.txt`](zen_attention/_bin/BUILD_INFO.txt), no CUDA build step is needed:

```bash
sha256sum zen_attention/_bin/_zen_fp4.cpython-310-x86_64-linux-gnu.so   # verify against BUILD_INFO.txt
python examples/quickstart.py   # correctness check: CUDA kernel vs. PyTorch reference vs. exact fp32
python examples/bench.py        # per-call latency vs. cached history length
```

### Drop-in model integration

Run from the target model's repository with `ZenAttention` on `PYTHONPATH`:

```python
from integrations.self_forcing import install   # or integrations.longlive, integrations.longlive2
install(pipeline.generator.model, pipeline)     # call once before pipeline.inference(...)
```

See each integration module's docstring for exact commit compatibility and supported pipeline flags.

### Standalone kernel API

```python
from zen_attention import KernelCache

cache = KernelCache(heads=12, slots=6, frame_len=1560, frames_per_chunk=3, seed=layer_index)
cache.write(k_chunk, v_chunk, slot)       # once per finished chunk
out = cache.attend(q, k_cur, v_cur)       # every denoising step of the current chunk
```

Tensor layouts, ring-slot semantics, and limits are documented in [`zen_attention/kernel.py`](zen_attention/kernel.py).

## Build from source

Kernel sources live in [`csrc/`](csrc). `build.sh` compiles the extension for the active Python/PyTorch environment and installs it into `zen_attention/_bin/` (no GPU is required at build time):

```bash
PYTHON=python CUDA_HOME=/usr/local/cuda bash build.sh   # requires CUDA 12.8+
python examples/quickstart.py
```

The prebuilt binary was compiled from this source using CUDA 12.8 (`CUDA_HOME`) and CUDA 13.5 `nvcc` for the attention kernel (`CUDA_HOME_ATTN`, ~2% faster than 12.8).

| File | Description |
|---|---|
| `csrc/attention.cu` | Fused attention kernel: 8-bit tier, bias-corrected FP4 tier, shared online softmax |
| `csrc/prepare.cu` | Per-call query quantization/statistics and per-chunk NVFP4 cache record writer |
| `csrc/zen_attention.h` | Record layouts and kernel launch parameters |
| `csrc/bindings.cpp` | PyBind11 ring-cache bindings for Python |

## Supported models

- **Self-Forcing** (Wan 2.1 1.3B, 480×832): [`integrations/self_forcing.py`](integrations/self_forcing.py)
- **LongLive-1.3B**: [`integrations/longlive.py`](integrations/longlive.py)
- **LongLive-2.0-5B** (704×1280): [`integrations/longlive2.py`](integrations/longlive2.py)
- **Causal-Forcing, Context-Forcing, CausVid, LingBot-World v2 1.3B, and ABot-World-0 5B:** benchmarked with the exact same kernel unchanged (no model-specific glue scripts included here).

## Results & documentation

- [Comparison and analysis](docs/comparison.md) — speed, memory, and quality across all eight models on one page.
- [Speed](docs/results/speed.md) · [Memory](docs/results/memory.md) · [Quality](docs/results/quality.md) — per-model tables, side-by-side clips, and full 1-minute videos.
- [Head-to-head with LongLive 2.0](docs/results/longlive2.md) — detailed comparison against LongLive 2.0's built-in NVFP4 KV cache.
- [Where existing approaches fall short](docs/results/approaches.md) — five KV-cache/attention designs compared side by side.
- [Known issues and scope](docs/known_issues.md) — stability analysis, constraints, and non-applicable architectures.

## Repository layout

| Path | Description |
|---|---|
| `zen_attention/kernel.py` | Python wrapper for the CUDA kernel (`KernelCache`) |
| `zen_attention/_bin/` | Prebuilt SM120 extension binary and `BUILD_INFO.txt` |
| `zen_attention/reference.py` | Pure-PyTorch reference operator (matches CUDA kernel to ~`1e-4` relative L2; for study/verification) |
| `csrc/`, `build.sh`, `pyproject.toml` | CUDA/PTX kernel sources, build script, and editable package metadata |
| `integrations/` | Drop-in integrations for Self-Forcing, LongLive-1.3B, and LongLive-2.0-5B |
| `examples/` | Correctness check (`quickstart.py`) and micro-benchmark (`bench.py`) |
| `docs/` | Method overview, benchmark reports, known issues, and literature attribution |
| `assets/` | Figures, side-by-side GIFs, and full comparison MP4s |

## Citation

If you find ZenAttention useful in your research, please cite:

```bibtex
@article{song2026zenattention,
  title={ZenAttention: 4-bit Attention Directly on a Quantized KV Cache for Streaming Video Diffusion},
  author={Song, Yingwei and Zhu, Tony and Peng, Kelly and Gao, Yuan and Yang, Huanrui},
  year={2026}
}
```

## License

ZenAttention (including kernel sources and prebuilt binary) is released under the [Apache License 2.0](LICENSE). Third-party attributions are listed in [`NOTICE`](NOTICE).
