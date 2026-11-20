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

*LongLive-2.0-5B, 704x1280, seconds 28 to 34 of the rollout. Same prompt and seed; only the
self-attention kernel on cached history differs. Top: bf16 baseline, SageAttention2++ (8-bit),
ZenAttention. Bottom: SageAttention3 (naive 4-bit), LongLive 2.0's own NVFP4 KV cache, the
baseline rerun with a small perturbation.*

## At a glance

Self-attention time on three streaming models (one RTX 5090, compiled kernels):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_speed_dark.svg">
  <img src="assets/fig_speed_light.svg" alt="Self-attention time on Self-Forcing, LongLive-1.3B and LongLive-2.0-5B for bf16 FlashAttention, SageAttention2++, SageAttention3, an 8-bit persistent cache, the LongLive 2.0 NVFP4 KV cache and ZenAttention" width="880">
</picture>

Size of the key/value cache:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_memory_dark.svg">
  <img src="assets/fig_memory_light.svg" alt="KV-cache size on Self-Forcing and LongLive-2.0-5B for a bf16 cache, an 8-bit persistent cache, the LongLive 2.0 NVFP4 KV cache and ZenAttention" width="880">
</picture>

Picture quality, as the change of fine detail in the latents relative to the bf16 baseline:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_quality_dark.svg">
  <img src="assets/fig_quality_light.svg" alt="Change of latent detail relative to the bf16 baseline on LongLive-1.3B and LongLive-2.0-5B" width="880">
</picture>

## Where existing options fall short

| Approach | Cache stored as | Work before each call | Saves memory | Faster attention | Quality in streaming rollouts |
|---|---|---|---|---|---|
| SageAttention2++ (8-bit attention) | bf16 | re-quantise the whole window | no | yes | same as baseline |
| 8-bit persistent cache (LightX2V) | 8-bit, written once | none | yes | yes | same as baseline |
| SageAttention3 (4-bit attention) | bf16 | re-quantise the whole window | no | about the same as 8-bit | collapses |
| LongLive 2.0 NVFP4 KV cache | 4-bit, written once | de-quantise the whole cache | yes | no | about 2 points low |
| **ZenAttention** | 4-bit, written once | none | yes | yes, fastest | within 1 point of 8-bit |

## Head to head with LongLive 2.0

LongLive 2.0 ships its own NVFP4 KV cache. It stores keys and values in 4 bits, then converts
the whole cache back to bf16 before every attention call and runs ordinary bf16 attention. It
saves memory and not time, and it applies no bias correction. ZenAttention keeps the cache in
4 bits as well, computes attention on the stored 4-bit data, and corrects the bias that 4-bit
operands introduce.

Both on LongLive-2.0-5B, 704x1280, 32-frame window, same prompts and seeds:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_longlive2_dark.svg">
  <img src="assets/fig_longlive2_light.svg" alt="ZenAttention against the LongLive 2.0 NVFP4 KV cache: self-attention time 64.0 s against 162.5 s, detail change -0.39% against -2.04%, cache size about 3.2 GiB against 2.72 GiB" width="880">
</picture>

- **Time.** The LongLive 2.0 cache leaves attention time where bf16 is (162.5 s against 163.0 s
  for a 128-second video). ZenAttention takes 64.0 s.
- **Quality.** On four prompts the LongLive 2.0 cache is 2.0 points below the baseline in
  detail, negative on all four. ZenAttention is 0.4 points below, with mixed sign.
- **Memory.** Both cut the bf16 cache by about three times. The LongLive 2.0 cache is slightly
  smaller (2.72 GiB against about 3.2 GiB) because ZenAttention also keeps an 8-bit record of
  the newest frame.

![LongLive-2.0-5B, second prompt](assets/longlive2_5b_goldrush.gif)

Full videos (first 64 s): [reading on a cloud](assets/longlive2_5b_reading.mp4),
[gold-rush town](assets/longlive2_5b_goldrush.mp4).

How to read this comparison:

- The LongLive 2.0 cache was run with its reference quantiser. Its compiled quantiser backend
  was not built for these measurements, so the time it spends quantising and de-quantising is
  not included for either side of the time panel; its attention runs on bf16 data either way.
- The quality panel has one run per kernel on four prompts. On one of them ZenAttention is 3.0
  points low. At the full 128 seconds the baseline's own run-to-run spread reaches 3 to 6 points
  and neither method can be told apart from the baseline.
- Cache sizes are bytes of the stored cache. Peak GPU memory of a deployment that keeps only the
  4-bit records has not been measured yet.
- The ZenAttention time is from an earlier kernel build with identical outputs; the current
  build is 1.2x faster per call on Self-Forcing.
- A run that combines LongLive 2.0's 4-bit linear layers (W4A4) with ZenAttention, so that the
  whole model is on a 4-bit path, is in progress.

## Results by model

All measurements on one RTX 5090 with compiled kernels (no emulation). The first chunk of every
rollout goes through the baseline kernel; all later chunks use the kernel under test.

Quality is the change, in percent, of latent statistics relative to the bf16 baseline. *Detail*
is the norm of a 3-frame latent chunk minus its 3x3 box mean; a negative value means the picture
is losing fine structure. The baseline's own spread is half the difference between two baseline
runs that differ by a 0.17% perturbation; a kernel inside that spread cannot be distinguished
from the baseline.

### Self-Forcing (Wan 2.1 1.3B, 480x832)

- **Speed.** One-minute rollout: 17.1 s of self-attention against 25.4 s for SageAttention2++
  (1.49x) and 22.9 s for the 8-bit persistent cache (1.34x). One call with 18 frames of history:
  1.40 ms against 2.12 ms.
- **Memory.** 5.62 GiB (bf16), 2.83 GiB (8-bit persistent cache), 1.94 GiB (ZenAttention).
- **Quality.** On 8 held-out prompts at 45 latent frames, no prompt shows a detail gap to 8-bit
  attention under a criterion fixed before the runs (ZenAttention at least 3 points from the
  baseline while SageAttention2++ stays within 2). Over one minute both stay inside the
  baseline's own spread; SageAttention3 loses 11% to 31% of detail in the first 30 seconds.
- **Known failure case.** The result above is for rollouts whose first chunk comes from bf16
  attention, the protocol used throughout. Starting one of these prompts from an fp32 first chunk
  instead, ZenAttention loses about 5.6 points of detail once the window starts to slide (9 runs;
  the rollout either drops by about 6 points or stays within 1), where SageAttention2++ loses
  0.9. Three other prompts tested the same way show no gap. The cause is under investigation.

### LongLive-1.3B (one minute, 8 held-out prompts, 2 runs per kernel)

LongLive keeps the first chunk permanently plus the most recent chunks. The kernel supports
this layout without changes.

![LongLive-1.3B around 30 s](assets/longlive_1.3b_reading.gif)

*Seconds 27 to 33. Top: bf16 baseline, SageAttention2++ (8-bit). Bottom: ZenAttention,
SageAttention3 (naive 4-bit).*

![LongLive-1.3B, second prompt](assets/longlive_1.3b_goldrush.gif)

- **Speed.** 12.6 s of self-attention per one-minute video against 15.2 s for SageAttention2++
  (1.20x, earlier kernel build) and 34.5 s for bf16.
- **Quality.** No prompt meets the gap criterion; the largest deviation is 1.8 points.
  ZenAttention is nevertheless about 0.3 points below 8-bit attention in detail, consistently
  enough to be resolved on this model, whose baseline is very stable. The difference is not
  visible. SageAttention3 loses 15 points.

Full one-minute videos: [reading on a cloud](assets/longlive_1.3b_reading.mp4),
[gold-rush town](assets/longlive_1.3b_goldrush.mp4).

### LongLive-2.0-5B

See *Head to head with LongLive 2.0* above. Against the generic kernels on this model:
SageAttention2++ 73.6 s and +0.4 points of detail, SageAttention3 68.1 s and -7.3 points,
ZenAttention 64.0 s and -0.4 points.

### Scope

The method targets Wan-family models with a ring cache. On MAGI-1 (4.5B) it gives no advantage:
the middle layers put 50% to 63% of the attention mass on frames that ZenAttention keeps in 4
bits, the per-call error falls between 8-bit attention and SageAttention3, and the whole
rollout is 1.8% faster.

## Method in brief

For each attention call, the current chunk reads the cached history:

1. **Write once.** When a chunk is finished, its keys and values are quantised to NVFP4 and
   written to a ring cache. Sliding the window moves an index; nothing is re-quantised.
2. **Two precision tiers, one softmax.** The newest history frame and the current chunk use
   8-bit operands; older frames use 4-bit operands. Scores of all tiers are normalised together.
3. **Bias corrections for the 4-bit tier.** Mean/residual split of the keys, de-shrink of the
   quantised inner product, variance (Jensen) correction of the scores, dithered rounding of the
   small 4-bit attention weights, and a per-channel gain on the values. The normaliser is
   computed from the rounded weights, so each output row is a proper weighted mean.

Why the newest frame needs 8 bits: Wan 2.1 contains a head that copies the same position of the
previous frame almost one-to-one (it is already present in the bidirectional model). The 4-bit
score error on that head is as large as its score margin, and this random error cannot be removed
analytically. On Self-Forcing this one head accounts for the loss of detail in the first frame of
each chunk; on LongLive, whose first-frame queries rely far less on the cached previous frame, the
8-bit newest frame makes no measurable difference and the bias corrections do the work.

Each ingredient has precedents in the quantisation and LLM KV-cache literature; see
`docs/related_work.md` for attribution.

## What is in this repository

| Path | Content |
|---|---|
| `zen_attention/kernel.py` | Python interface to the prebuilt CUDA kernel |
| `zen_attention/_bin/` | Prebuilt kernel binary (see *Requirements*) |
| `zen_attention/reference.py` | Readable PyTorch reference of the operator (slow; for study and for checking outputs) |
| `integrations/` | Glue code for Self-Forcing and LongLive |
| `examples/` | Install check and micro-benchmark |
| `docs/related_work.md` | Where each ingredient of the method comes from |
| `assets/` | Charts, side-by-side clips and full videos used above |

The CUDA kernel is distributed as a prebuilt binary. Its source code is not part of this
repository. The reference implementation defines the operator completely and agrees with the
kernel to about 1e-4 (relative L2) per call on real model calls, including calls after the cache
window has started to slide. It takes seconds per call, so it is meant for study and for checking
outputs, not for full rollouts.

## Requirements

- GPU with FP4 tensor-core support (compute capability 12.0: RTX 50 series). Tested on RTX 5090.
- Linux x86-64, Python 3.10, PyTorch and CUDA runtime versions as listed in `zen_attention/_bin/BUILD_INFO.txt`.
  The binary is tied to that exact PyTorch build.
- Limits of this binary: head dimension 128, batch size 1, at most 5120 queries per call and 8
  cached chunks. Self-Forcing and LongLive-1.3B fit. LongLive-2.0-5B at 704x1280 needs 7040
  queries per call; its numbers above were measured with a wider build that is not included yet.

## License

To be announced with the public release. See `NOTICE` for third-party attributions.
