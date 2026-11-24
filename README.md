# ZenAttention

**The fastest attention kernel for streaming video diffusion.** 4-bit attention computed directly
on the stored key/value cache, on NVIDIA Blackwell GPUs.

- **Fastest on every model measured.** 628 effective TOPS per attention call on an RTX 5090,
  against 433 for SageAttention2++, 432 for SageAttention3 and 183 for FlashAttention2. On nine
  streaming video and world models, self-attention is 2.4x to 3.5x faster than FlashAttention2 and
  faster than both SageAttention kernels on all nine (up to 1.50x over SageAttention2++).
- **Faster videos, not only a faster kernel.** One minute of Self-Forcing video denoises in 52 s
  instead of 99 s (1.89x). LongLive 2.0 with its own 4-bit linear layers runs 1.84x faster than as
  shipped.
- **A third of the cache memory.** The key/value cache takes 1.94 GiB instead of 5.62 GiB on
  Self-Forcing and 3.23 GiB instead of 9.67 GiB on LongLive-2.0-5B.
- **The quality of 8-bit attention.** On all 946 VBench prompts, no VBench cell separates
  ZenAttention from the bf16 baseline or from 8-bit attention. 4-bit attention without corrections
  (SageAttention3) differs in 10 of 21.
- **Drop-in.** One `install(...)` call for Self-Forcing, LongLive and LongLive 2.0. No retraining,
  and the model's weights are untouched.

Streaming video models keep the keys and values of past frames in a cache and attend to it at
every denoising step. SageAttention re-quantises that cache at every call, and LongLive 2.0's
4-bit cache is converted back to bf16 before every call. ZenAttention stores the cache once in
NVFP4 (4-bit floating point) and runs attention on the stored 4-bit data as it is, so the cache is
smaller and the attention is faster at the same time. A small set of corrections removes the bias
of 4-bit operands and keeps the output at the level of 8-bit attention.

> Pre-release: interfaces may change before the public release.

**All measured comparisons, with figures and analysis, on one page: [Comparison and analysis](docs/comparison.md).**

## Measured advantages

<img src="assets/overview_advantages.png" alt="Left: effective TOPS of one attention call (4.7K queries x 23K keys, RTX 5090): FlashAttention2 183, SageAttention3 432, SageAttention2++ 433, ZenAttention 628 (1.45x). Middle: LongLive-2.0-5B, 64 s of video, denoising time: with bf16 linear layers FlashAttention2 164.6 s, LongLive 2.0 NVFP4 cache 164.8 s, SageAttention2++ 119.8 s, ZenAttention 107.3 s (1.53x); with W4A4 linear layers LongLive 2.0 NVFP4 cache 126.4 s, ZenAttention 68.8 s (1.84x). Right: self-attention speed-up over FlashAttention2 per video, including cache writes, on nine models: 2.4x to 3.5x for ZenAttention" width="920">

| Measure | Setting | ZenAttention | Compared with |
|---|---|---|---|
| One attention call | Self-Forcing, 18 frames of history | 1.40 ms | 2.12 ms SageAttention2++ (8-bit) |
| Self-attention per video | Self-Forcing, one-minute rollout | 17.1 s | 25.4 s SageAttention2++ (1.49x); 22.9 s 8-bit persistent cache (1.34x) |
| Whole denoising network | Self-Forcing, one minute, upstream pipeline | 52.2 s | 63.0 s SageAttention2++ (1.21x); 98.8 s bf16 (1.89x) |
| KV-cache size | Self-Forcing, 21-frame window | 1.94 GiB | 5.62 GiB bf16; 2.83 GiB 8-bit persistent cache |
| KV-cache size | LongLive-2.0-5B, 32-frame window | 3.23 GiB | 9.67 GiB bf16; 2.72 GiB LongLive 2.0 NVFP4 KV cache |
| VBench, 21 cells | Self-Forcing, all 946 VBench prompts at 11 seconds and 128 prompts at one minute | no cell separates it from the bf16 baseline or SageAttention2++ | SageAttention3 differs in 10 of 21 and 14 of 21 |
| Latent detail | nine models, 8 to 946 prompts each | 0.19 to 0.66 points below 8-bit attention on three models (CausVid, Causal-Forcing, LingBot-World); not resolved on the other six | 8-bit attention (SageAttention2++); VBench does not register a difference of this size |

One RTX 5090, compiled kernels; the first chunk of every rollout goes through the baseline kernel.
The figure's right panel times self-attention including the 4-bit cache writes, the table without
them: on Self-Forcing ZenAttention is 1.49x faster than SageAttention2++ without the cache writes
and 1.47x with them. For Self-Forcing the bf16 and SageAttention3 times in the figure come from a
separate run and are scaled by that run's SageAttention2++ time. The 1.3B timings were taken with
the previous binary build; the current one gives identical outputs at about 0.5% more time per
call on the 1.3B models. Per-model numbers and caveats are in
[Comparison and analysis](docs/comparison.md) and [Detailed results](#detailed-results).

## How it works

<img src="assets/overview_architecture.png" alt="Four steps of one ZenAttention call: write each chunk once as NVFP4 records with statistics for the corrections; split the cached frames by age into an 8-bit tier (newest frame and current chunk) and an FP4 tier (older frames); correct the FP4 scores inside the matrix product; update one online softmax over both tiers" width="920">

A finished chunk is quantised to NVFP4 once and written to a ring cache, together with a few
statistics per key that the corrections need; sliding the window moves an index and nothing is
re-quantised. Each call quantises only its queries. The newest history frame and the current chunk
use 8-bit operands, older frames 4-bit operands read from the cache as stored. The biases that
4-bit operands introduce are corrected with one fused multiply-add per score after the FP4 matrix
product, from statistics stored with the cache, and both tiers update one
online softmax in one kernel, with each row divided by the sum of its rounded weights.
[Method](docs/method.md) lists the corrections and explains why the newest frame needs 8 bits;
[Related work](docs/related_work.md) gives the origin of each ingredient.

## Requirements

- GPU with FP4 tensor-core support (compute capability 12.0: RTX 50 series, RTX PRO Blackwell). Tested on RTX 5090;
  quality runs also on an RTX PRO 6000 Blackwell.
- Linux x86-64, Python 3.10, PyTorch and CUDA runtime versions as listed in `zen_attention/_bin/BUILD_INFO.txt`.
  The binary is tied to that exact PyTorch build.
- Limits of this binary: head dimension 128, batch size 1, at most 7168 queries per call and 8
  cached chunks. Self-Forcing, LongLive-1.3B and LongLive-2.0-5B (7040 queries per call at
  704x1280) fit.

## Quick start

There is no build step. From the repository root:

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

## Supported models

- Self-Forcing (Wan 2.1 1.3B, 480x832): [`integrations/self_forcing.py`](integrations/self_forcing.py).
- LongLive-1.3B (sink chunk plus recent chunks): [`integrations/longlive.py`](integrations/longlive.py).
- LongLive-2.0-5B (704x1280, 7040 queries per call): [`integrations/longlive2.py`](integrations/longlive2.py); see also [Head to head with LongLive 2.0](docs/results/longlive2.md).
- Causal-Forcing, Context-Forcing, CausVid and Krea Realtime 14B (built on Wan 2.1): measured with the kernel unchanged, no glue code in this repository; see [Speed](docs/results/speed.md) and [Quality](docs/results/quality.md).
- LingBot-World v2 1.3B (camera-controlled world model, Wan 2.1) and ABot-World-0 5B (interactive world model, Wan 2.2): measured with the kernel unchanged, no glue code in this repository; see [Speed](docs/results/speed.md#world-models).
- Models it does not apply to, and MAGI-1: [Known issues and scope](docs/known_issues.md).

## Detailed results

- [Comparison and analysis](docs/comparison.md): every comparison on one page, with figures, what they show, where the method does not help, and the sample size of each study.
- [Speed](docs/results/speed.md): self-attention time on nine models, time of one call, and the whole denoising network on Self-Forcing, LongLive-1.3B and LongLive-2.0-5B.
- [Memory](docs/results/memory.md): key/value-cache size and peak GPU memory.
- [Quality](docs/results/quality.md): VBench and latent detail per model, with side-by-side clips and full videos.
- [Head to head with LongLive 2.0](docs/results/longlive2.md): against LongLive 2.0's own NVFP4 KV cache, with bf16 and with 4-bit linear layers.
- [Where existing options fall short](docs/results/approaches.md): cache format, work per call, memory, speed and quality of five approaches in one table.
- [Known issues and scope](docs/known_issues.md): a failure case on Self-Forcing, an optional robust layout, and models the method does not apply to.

## What is in this repository

| Path | Content |
|---|---|
| `zen_attention/kernel.py` | Python interface to the prebuilt CUDA kernel |
| `zen_attention/_bin/` | Prebuilt kernel binary (see *Requirements*) |
| `zen_attention/reference.py` | Readable PyTorch reference of the operator (slow; for study and for checking outputs) |
| `integrations/` | Glue code for Self-Forcing, LongLive-1.3B (`longlive.py`) and LongLive 2.0 (`longlive2.py`); usage in each file's docstring |
| `examples/` | Install check and micro-benchmark |
| `docs/` | Method, detailed results, known issues, and where each ingredient of the method comes from (`related_work.md`) |
| `assets/` | Figures, charts, side-by-side clips and full videos used in the README and in `docs/` |

The CUDA kernel is distributed as a prebuilt binary. Its source code is not part of this
repository. The reference implementation defines the operator completely and agrees with the
kernel to about 1e-4 (relative L2) per call on real model calls, including calls after the cache
window has started to slide. It takes seconds per call, so it is meant for study and for checking
outputs, not for full rollouts.

## License

To be announced with the public release. See `NOTICE` for third-party attributions.
