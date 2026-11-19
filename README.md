# ZenAttention

4-bit attention computed directly on a stored key/value cache, for cached autoregressive
(streaming) video diffusion on NVIDIA Blackwell GPUs.

Streaming video models keep the keys and values of past frames in a cache and attend to it at
every denoising step. ZenAttention stores that cache once in NVFP4 (4-bit floating point) and
runs attention on the stored 4-bit data without converting it back, so the cache is smaller and
the attention is faster at the same time. A small set of corrections keeps the output at the
level of 8-bit attention.

> Status: pre-release. Interfaces and numbers may change.

![LongLive-2.0-5B around 30 s: baseline, 8-bit, ZenAttention, naive 4-bit, LongLive 2.0 NVFP4 cache](assets/longlive2_5b_reading.gif)

*LongLive-2.0-5B, 704x1280, seconds 28 to 34 of the rollout. Same prompt and seed; only the self-attention
kernel on cached history differs. Top: bf16 baseline, SageAttention2++ (8-bit), ZenAttention.
Bottom: SageAttention3 (naive 4-bit), LongLive 2.0's own NVFP4 KV cache, the baseline rerun with
a small perturbation.*

## Where existing options fall short

| Approach | Cache stored as | Work before each call | Saves memory | Attention speed | Quality in streaming rollouts |
|---|---|---|---|---|---|
| SageAttention2++ (8-bit attention) | bf16 | re-quantise the whole window to 8-bit | no | about 2.3x bf16 | same as baseline |
| 8-bit persistent cache (LightX2V) | 8-bit, written once | none | about 2x | 1.1x SageAttention2++ | same as baseline |
| SageAttention3 (4-bit attention) | bf16 | re-quantise the whole window to 4-bit | no | 0.85x to 1.08x SageAttention2++ | collapses (detail -7% to -15%) |
| LongLive 2.0 NVFP4 KV cache | 4-bit, written once | de-quantise the whole cache to bf16 | about 3.5x | same as bf16 | about 2 points low |
| **ZenAttention** | 4-bit, written once | none | about 2.9x | 1.5x SageAttention2++ | within 1 point of 8-bit |

## What is in this repository

| Path | Content |
|---|---|
| `zen_attention/kernel.py` | Python interface to the prebuilt CUDA kernel |
| `zen_attention/_bin/` | Prebuilt kernel binary (see *Requirements*) |
| `zen_attention/reference.py` | Readable PyTorch reference of the operator (slow; for study and for checking outputs) |
| `integrations/` | Glue code for Self-Forcing and LongLive |
| `examples/` | Install check and micro-benchmark |
| `assets/` | Side-by-side clips, full videos and stills used below |

The CUDA kernel is distributed as a prebuilt binary. Its source code is not part of this
repository. The reference implementation defines the operator completely and can be used to
reproduce the quality results without the binary.

## Requirements

- GPU with FP4 tensor-core support (compute capability 12.0: RTX 50 series). Tested on RTX 5090.
- Linux x86-64, Python 3.10, PyTorch and CUDA runtime versions as listed in `zen_attention/_bin/BUILD_INFO.txt`.

## Method in brief

For each attention call, the current chunk reads the cached history:

1. **Write once.** When a chunk is finished, its keys and values are quantised to NVFP4 and
   written to a ring cache. Sliding the window moves an index; nothing is re-quantised.
2. **Two precision tiers, one softmax.** The newest history frame and the current chunk use
   8-bit operands; older frames use 4-bit operands. Scores of all tiers are normalised together.
3. **Bias corrections for the 4-bit tier.** Mean/residual split of the keys, de-shrink of the
   quantised inner product, variance (Jensen) correction of the scores, stochastic rounding of
   the lowest level of the attention weights with a denominator computed from the rounded
   weights, and a per-channel gain on the values.

Why the newest frame needs 8 bits: Wan-family streaming models contain a head that copies the
same position of the previous frame almost one-to-one. The 4-bit score error on that head is as
large as its score margin, and this random error cannot be removed analytically.

Each ingredient has precedents in the quantisation and LLM KV-cache literature; see
`docs/related_work.md` for attribution.

## Results

All measurements on one RTX 5090 with compiled kernels (no emulation). Protocol: the first chunk
of every rollout goes through the baseline kernel; all later chunks use the kernel under test.

Quality is reported as the change, in percent, of two latent statistics relative to the bf16
baseline: *norm* is the latent norm of a 3-frame chunk, *detail* is the norm of the latent minus
its 3x3 box mean. A negative detail value means the picture is losing fine structure. "Baseline
spread" is half the difference between two baseline runs that differ by a 0.17% perturbation; a
kernel inside that spread cannot be distinguished from the baseline.

### Self-Forcing (Wan 2.1 1.3B, 480x832)

Self-attention time of a one-minute rollout (240 latent frames, 21-frame window):

| Kernel | Seconds | vs. SageAttention2++ |
|---|---|---|
| SageAttention2++ (8-bit, re-quantises per call) | 25.4 | 1.00x |
| 8-bit persistent cache (LightX2V) | 22.9 | 1.11x |
| ZenAttention | 17.1 | 1.49x |

A single attention call with 18 frames of history takes 1.40 ms with ZenAttention and 2.12 ms
with SageAttention2++ (1.51x). In a separate run of the same rollout, bf16 FlashAttention took
56.9 s and SageAttention3 29.2 s (SageAttention2++ 24.7 s in that run).

KV-cache size (30 layers, 21-frame window): 5.62 GiB in bf16, 2.83 GiB as an 8-bit persistent
cache, 1.94 GiB with ZenAttention.

Quality: on 8 held-out prompts at 45 latent frames, no prompt shows a detail gap to 8-bit
attention under a criterion fixed before the runs (ZenAttention at least 3 points from the
baseline while SageAttention2++ stays within 2). Over one minute, ZenAttention and
SageAttention2++ both stay inside the baseline's own spread; SageAttention3 loses 11% to 31% of
detail in the first 30 seconds.

### LongLive-1.3B (one minute, 8 held-out prompts, 2 runs per kernel)

LongLive keeps the first chunk permanently ("sink") plus the most recent chunks. The kernel
supports this layout without changes.

![LongLive-1.3B around 30 s](assets/longlive_1.3b_reading.gif)

*Seconds 27 to 33. Top: bf16 baseline, SageAttention2++ (8-bit). Bottom: ZenAttention, SageAttention3 (naive 4-bit).*

![LongLive-1.3B, second prompt](assets/longlive_1.3b_goldrush.gif)

Change relative to the baseline over the last 30 seconds (%):

| | Baseline spread | SageAttention2++ (8-bit) | ZenAttention | SageAttention3 (4-bit) |
|---|---|---|---|---|
| Detail, mean of 8 prompts | 0.14 | -0.26 | -0.60 | -14.99 |
| Norm, mean of 8 prompts | 0.20 | -0.18 | -0.36 | -9.05 |
| Detail, worst prompt | | -1.36 | -1.77 | -20.9 |

No prompt meets the gap criterion. ZenAttention is nevertheless about 0.3 points below 8-bit
attention in detail, consistently enough to be resolved on this model (its baseline is very
stable); the difference is not visible.

Self-attention time of the one-minute rollout:

| Kernel | Seconds | vs. SageAttention2++ |
|---|---|---|
| bf16 FlashAttention | 34.5 | 0.44x |
| SageAttention2++ | 15.2 | 1.00x |
| SageAttention3 | 17.4 | 0.87x |
| ZenAttention (earlier kernel build) | 12.6 | 1.18x |

Full one-minute videos: [reading on a cloud](assets/longlive_1.3b_reading.mp4),
[gold-rush town](assets/longlive_1.3b_goldrush.mp4).

### LongLive-2.0-5B (704x1280, 32-frame window)

LongLive 2.0 ships its own NVFP4 KV cache. It stores keys and values in 4 bits but converts the
whole cache back to bf16 before every attention call, so it saves memory and not time.

| | LongLive 2.0 NVFP4 KV cache | ZenAttention |
|---|---|---|
| Cache stored in 4 bits | yes | yes (plus an 8-bit record of the newest frame) |
| Attention computed on the 4-bit data | no, de-quantised to bf16 first | yes |
| Bias corrections | none | see *Method in brief* |
| Self-attention time, 128 s rollout | 162.5 s (bf16: 163.0 s) | 64.0 s |
| Detail change, 4 prompts | -2.04% | -0.39% |
| KV-cache bytes (bf16: 9.67 GiB) | 2.72 GiB | about 3.2 GiB |

Change relative to the baseline on chunks 8 to 23, 4 prompts, one run per kernel (%):

| | Baseline spread | SageAttention2++ | ZenAttention | LongLive 2.0 NVFP4 KV | SageAttention3 |
|---|---|---|---|---|---|
| Detail | 0.25 | +0.43 | -0.39 | -2.04 | -7.27 |
| Norm | 0.79 | -0.13 | -0.75 | -2.18 | -7.58 |

Self-attention time of a 128-second rollout (768 latent frames, 14,400 calls):

| Kernel | Seconds | vs. SageAttention2++ |
|---|---|---|
| bf16 FlashAttention | 163.0 | 0.45x |
| LongLive 2.0 NVFP4 KV cache | 162.5 | 0.45x |
| SageAttention2++ | 73.6 | 1.00x |
| SageAttention3 | 68.1 | 1.08x |
| ZenAttention (earlier kernel build) | 64.0 | 1.14x |

![LongLive-2.0-5B, second prompt](assets/longlive2_5b_goldrush.gif)

Full videos (first 64 s): [reading on a cloud](assets/longlive2_5b_reading.mp4),
[gold-rush town](assets/longlive2_5b_goldrush.mp4).

Notes on this comparison:

- The LongLive 2.0 cache was run with its reference quantiser. Its compiled quantiser backend
  was not built for these measurements, so the time it spends quantising and de-quantising is
  not reported here; the attention time above is unaffected by that choice because its attention
  runs on bf16 data either way.
- The quality table has one run per kernel on four prompts. On one of them ZenAttention is 3.0
  points low. At the full 128 seconds the baseline's own spread reaches 3 to 6 points and only
  SageAttention3 can still be told apart.
- The ZenAttention timings for both LongLive models are from an earlier kernel build with
  identical outputs; the current build is 1.2x faster per call on Self-Forcing.
- Cache sizes are bytes of the stored cache. Peak GPU memory of a deployment that keeps only the
  4-bit records has not been measured yet.

### Scope

The method targets Wan-family models with a ring cache. On MAGI-1 (4.5B) it gives no advantage:
the middle layers put 50% to 63% of the attention mass on frames that ZenAttention keeps in 4
bits, the per-call error falls between 8-bit attention and SageAttention3, and the whole
rollout is 1.8% faster.

## License

To be announced with the public release. See `NOTICE` for third-party attributions.
