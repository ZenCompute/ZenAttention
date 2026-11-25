# ZenAttention

**The fastest attention kernel for streaming video diffusion.** 4-bit attention computed directly
on the stored key/value cache, on NVIDIA Blackwell GPUs.

- **Fastest on every model measured.** 628 effective TOPS per attention call on an RTX 5090,
  against 433 for SageAttention2++, 432 for SageAttention3 and 183 for FlashAttention2. On eight
  streaming video and world models, self-attention is 2.6x to 3.5x faster than FlashAttention2 and
  1.23x to 1.50x faster than SageAttention2++.
- **Faster videos, not only a faster kernel.** One minute of Self-Forcing video denoises in 52 s
  instead of 99 s (1.89x). LongLive 2.0 with its own 4-bit linear layers runs 1.84x faster than as
  shipped.
- **A third of the cache memory.** The key/value cache takes 1.94 GiB instead of 5.62 GiB on
  Self-Forcing and 3.23 GiB instead of 9.67 GiB on LongLive-2.0-5B, where peak GPU memory while
  denoising falls from 24.3 to 17.5 GiB.
- **The quality of 8-bit attention.** On all 946 VBench prompts, no VBench cell separates
  ZenAttention from the bf16 baseline or from 8-bit attention, and latent detail stays within 0.7%
  of bf16 on all eight models. 4-bit attention without corrections (SageAttention3) differs in 10
  of 21 VBench cells and loses 4% to 28% of the detail.
- **Drop-in.** One `install(...)` call for Self-Forcing, LongLive and LongLive 2.0. No retraining,
  and the model's weights are untouched.

Streaming video models keep the keys and values of past frames in a cache and attend to it at
every denoising step. SageAttention re-quantises that cache at every call, and LongLive 2.0's
4-bit cache is converted back to bf16 before every call. ZenAttention stores the cache once in
NVFP4 (4-bit floating point) and runs attention on the stored 4-bit data as it is, so the cache is
smaller and the attention is faster at the same time. Closed-form corrections counter the bias of
4-bit operands and keep the output at the level of 8-bit attention.

> Pre-release: interfaces may change before the public release.

## Measured advantages

<img src="assets/overview_advantages.png" alt="Left: effective TOPS of one attention call (4.7K queries x 23.4K keys, RTX 5090): FlashAttention2 183, SageAttention3 432, SageAttention2++ 433, ZenAttention 628 (1.45x). Middle: LongLive-2.0-5B, one 64-second 704x1280 video, denoising time: with bf16 linear layers bf16 attention 164.6 s, LongLive 2.0 NVFP4 KV cache 164.8 s, SageAttention2++ 119.8 s, ZenAttention 107.3 s; with 4-bit (W4A4) linear layers LongLive 2.0's 4-bit release 126.4 s, ZenAttention 68.8 s (1.84x). Right: self-attention speed against SageAttention2++ on eight streaming models: Self-Forcing 1.46x, Causal Forcing 1.48x, Context Forcing 1.42x, CausVid 1.50x, LongLive-1.3B 1.35x, LingBot-World v2 1.23x, LongLive-2.0-5B 1.24x, ABot-World-0 1.37x" width="920">

| Measure | Setting | ZenAttention | Compared with |
|---|---|---|---|
| One attention call | 4.7K queries x 23.4K keys | 628 TOPS | 433 SageAttention2++ (1.45x); 183 FlashAttention2 |
| Self-attention per video | Self-Forcing, one minute | 17.3 s | 25.4 s SageAttention2++ (1.46x); 56.9 s bf16 (3.3x) |
| Whole denoising network | Self-Forcing, one minute | 52.2 s | 63.0 s SageAttention2++ (1.21x); 98.8 s bf16 (1.89x) |
| Whole denoising network | LongLive-2.0-5B, 64 s | 107.3 s | 119.8 s SageAttention2++ (1.12x); 164.6 s bf16 (1.53x) |
| KV-cache size | Self-Forcing, 21-frame window | 1.94 GiB | 5.62 GiB bf16; 2.83 GiB 8-bit persistent cache |
| KV-cache size | LongLive-2.0-5B, 32-frame window | 3.23 GiB | 9.67 GiB bf16 |
| Peak GPU memory while denoising | LongLive-2.0-5B, 64 s | 17.5 GiB | 24.3 GiB bf16; 24.6 GiB SageAttention2++ |
| VBench, 21 cells | Self-Forcing, 946 prompts at 11 s and 128 prompts at one minute | no cell differs from bf16 | SageAttention3 differs in 10 of 21 and 14 of 21 |
| Latent detail | eight models | within 0.7% of bf16 on every model | SageAttention3 loses 4% to 28% |

One RTX 5090, compiled kernels, each model's own inference pipeline. Per-model numbers:
[Comparison and analysis](docs/comparison.md).

## How it works

<img src="assets/overview_architecture.png" alt="Overview of ZenAttention in four panels. (a) A finished chunk is written once as NVFP4 records with the statistics for the corrections. (b) The kernel: an FP4 tier reads the records as stored (FP4 product, corrected score with one fused multiply-add, online softmax with dithered rounding, FP4 product) and an 8-bit tier covers the newest cached frame and the current chunk; both update one online softmax state. (c) Each bias of FP4 attention and its closed-form correction. (d) The 21-frame cache window of a rollout, with 17 older frames in the FP4 tier and 4 frames in the 8-bit tier, and the thread block of the kernel: one producer warp and 11 consumer warps per SM" width="920">

A finished chunk is quantised to NVFP4 once and written to a ring cache, together with a few
statistics per key that the corrections need; sliding the window moves an index and nothing is
re-quantised. Each call quantises only its queries. The newest cached frame and the current chunk
use 8-bit operands, older frames 4-bit operands read from the cache as stored. The biases of 4-bit
operands are corrected with one fused multiply-add per score, and both tiers share one online
softmax in one kernel. More in [Method](docs/method.md) and [Related work](docs/related_work.md).

## Requirements

- GPU with FP4 tensor-core support (compute capability 12.0: RTX 50 series, RTX PRO Blackwell). Tested on RTX 5090.
- Linux x86-64. The prebuilt binary needs Python 3.10 and the PyTorch and CUDA runtime versions listed in
  `zen_attention/_bin/BUILD_INFO.txt`; for any other version, [build from source](#build-from-source).
- Limits of the kernel: head dimension 128, batch size 1, at most 7168 queries per call and 8
  cached chunks.

## Quick start

With the PyTorch build of the prebuilt binary there is no build step. From the repository root:

```bash
sha256sum zen_attention/_bin/_zen_fp4.cpython-310-x86_64-linux-gnu.so   # compare with BUILD_INFO.txt
python examples/quickstart.py   # install check: kernel vs. PyTorch reference vs. exact attention
python examples/bench.py        # time of one call against the number of cached frames
```

In a supported model, run from the model's repository with this repository on `PYTHONPATH`:

```python
from integrations.self_forcing import install   # or integrations.longlive, integrations.longlive2
install(pipeline.generator.model, pipeline)     # once, before pipeline.inference(...)
```

Usage and scope of each integration are in its file's docstring. The kernel on its own:

```python
from zen_attention import KernelCache

cache = KernelCache(heads=12, slots=6, frame_len=1560, frames_per_chunk=3, seed=layer_index)
cache.write(k_chunk, v_chunk, slot)       # once, when a chunk is finished
out = cache.attend(q, k_cur, v_cur)       # every denoising step of the current chunk
```

Tensors, the slot contract and the limits are documented in `zen_attention/kernel.py`.

## Build from source

The kernel sources are in [`csrc/`](csrc). `build.sh` compiles them for the Python and PyTorch of
the current environment and writes the module to `zen_attention/_bin/`:

```bash
PYTHON=python CUDA_HOME=/usr/local/cuda bash build.sh   # CUDA 12.8 or newer, a GPU is not needed to build
python examples/quickstart.py
```

The prebuilt binary is this source built with CUDA 12.8, and with the nvcc of CUDA 13.5 for the
attention kernel (`CUDA_HOME_ATTN`, about 2% faster than 12.8).

| File | Content |
|---|---|
| `csrc/attention.cu` | the attention kernel: 8-bit tier, FP4 tier with the corrections, one online softmax |
| `csrc/prepare.cu` | per call: query quantisation and statistics; per chunk: the cache records |
| `csrc/zen_attention.h` | cache layouts and kernel arguments |
| `csrc/bindings.cpp` | the ring cache object exposed to Python |

## Supported models

- Self-Forcing (Wan 2.1 1.3B, 480x832): [`integrations/self_forcing.py`](integrations/self_forcing.py).
- LongLive-1.3B: [`integrations/longlive.py`](integrations/longlive.py).
- LongLive-2.0-5B (704x1280): [`integrations/longlive2.py`](integrations/longlive2.py).
- Causal-Forcing, Context-Forcing, CausVid, LingBot-World v2 1.3B and ABot-World-0 5B: measured
  with the kernel unchanged; no glue code in this repository.

## Results

- [Comparison and analysis](docs/comparison.md): speed, memory and quality on all eight models, on one page.
- [Speed](docs/results/speed.md), [Memory](docs/results/memory.md), [Quality](docs/results/quality.md): per-model numbers, side-by-side clips and full videos.
- [Head to head with LongLive 2.0](docs/results/longlive2.md): against LongLive 2.0's own NVFP4 KV cache.
- [Where existing options fall short](docs/results/approaches.md): five approaches in one table.
- [Known issues and scope](docs/known_issues.md).

## What is in this repository

| Path | Content |
|---|---|
| `zen_attention/kernel.py` | Python interface to the CUDA kernel |
| `zen_attention/_bin/` | Prebuilt kernel binary (see *Requirements*) |
| `csrc/`, `build.sh` | Kernel sources (CUDA, inline PTX) and the build script |
| `zen_attention/reference.py` | Readable PyTorch reference of the operator (slow; for study and for checking outputs) |
| `integrations/` | Glue code for Self-Forcing, LongLive-1.3B and LongLive 2.0 |
| `examples/` | Install check and micro-benchmark |
| `docs/` | Method, results, known issues and related work |
| `assets/` | Figures, side-by-side clips and full videos |

The reference implementation defines the operator completely and agrees with the kernel to about
1e-4 (relative L2) per call. It takes seconds per call, so it is meant for study and for checking
outputs, not for full rollouts.

## Citation

If you find this work useful, please cite:

```bibtex
@article{song2026zenattention,
  title={ZenAttention: 4-bit Attention Directly on a Quantized KV Cache for Streaming Video Diffusion},
  author={Song, Yingwei and Zhu, Tony and Peng, Kelly and Gao, Yuan and Yang, Huanrui},
  year={2026}
}
```

## License

ZenAttention, kernel sources and prebuilt binary included, is released under the
[Apache License 2.0](LICENSE). Third-party attributions are in [`NOTICE`](NOTICE).
