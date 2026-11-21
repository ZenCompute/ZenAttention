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

Speed of the attention kernel against 8-bit attention, on seven streaming models (one RTX 5090,
compiled kernels, each pair measured in the same run):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_speedup_dark.svg">
  <img src="assets/fig_speedup_light.svg" alt="ZenAttention self-attention speed relative to SageAttention2++: 1.49x on Self-Forcing, 1.48x on Causal-Forcing, 1.42x on Context-Forcing, 1.50x on CausVid, 1.35x on LongLive-1.3B, 1.24x on LongLive-2.0-5B, 1.09x on Krea Realtime 14B" width="920">
</picture>

Whole denoising network with the model's own (upstream) pipeline, only the attention swapped, on Self-Forcing, LongLive-1.3B and LongLive-2.0-5B:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_e2e_dark.svg">
  <img src="assets/fig_e2e_light.svg" alt="End-to-end denoising time. Self-Forcing at one minute: bf16 98.8 s, SageAttention2++ 63.0 s, ZenAttention 52.2 s (1.21x faster than 8-bit, 1.89x faster than bf16). LongLive-1.3B at one minute: bf16 87.8 s, SageAttention2++ 69.3 s, ZenAttention 60.7 s (1.14x, 1.45x). LongLive-2.0-5B, 64 s: bf16 164.6 s, LongLive 2.0 NVFP4 KV cache 164.8 s, SageAttention2++ 119.8 s, ZenAttention 107.3 s (1.12x, 1.53x)" width="920">
</picture>

The end-to-end gain over 8-bit attention grows with video length (1.10x, 1.18x, 1.21x) because the cache
fills up and attention takes a larger share of the time. Of the 10.8 s saved at one minute, about 8.8 s
come from the kernel and 2 to 3 s from replacing the pipeline's own cache handling (it copies and shifts
the whole bf16 cache when the window is full). Including VAE decoding, the gain is 1.06x, 1.10x and
1.12x over 8-bit and 1.30x, 1.45x and 1.52x over bf16. On LongLive-1.3B, whose attention takes a
smaller share of the time, the one-minute gain is 1.14x over 8-bit and 1.45x over bf16. On
LongLive-2.0-5B (64 s of video) it is 1.12x over 8-bit and 1.53x over bf16, while LongLive 2.0's own
NVFP4 KV cache runs exactly as long as bf16. These timings, and all 1.3B speed numbers in this
README, were taken with the previous binary build; the current one accepts up to 7168 queries per call
and gives identical outputs, at about 0.5% more time per call on the 1.3B models.

Self-attention time by kernel on the three main models:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_speed_dark.svg">
  <img src="assets/fig_speed_light.svg" alt="Self-attention time on Self-Forcing, LongLive-1.3B and LongLive-2.0-5B for bf16 FlashAttention, SageAttention2++, SageAttention3, an 8-bit persistent cache, the LongLive 2.0 NVFP4 KV cache and ZenAttention" width="920">
</picture>

Cache size and peak GPU memory:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_memory_dark.svg">
  <img src="assets/fig_memory_light.svg" alt="KV-cache size on Self-Forcing and LongLive-2.0-5B, and measured peak GPU memory on LongLive-2.0-5B" width="920">
</picture>

Picture quality with a standard benchmark (VBench dimensions that apply to arbitrary videos):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_vbench_dark.svg">
  <img src="assets/fig_vbench_light.svg" alt="VBench scores relative to the bf16 baseline for SageAttention2++, ZenAttention and SageAttention3 on Self-Forcing, 24 prompts at 11 seconds and 4 prompts at one minute" width="920">
</picture>

Under a rule fixed before the runs, none of the 21 VBench cells (7 dimensions x whole video, first
and last third) separates ZenAttention from the baseline, from SageAttention2++ or from LightX2V's
8-bit persistent cache on 40 prompts at 11 seconds; SageAttention3 differs in 10 of 21. At one
minute (8 prompts) the only cell that separates ZenAttention from the baseline is imaging quality,
2.1 points higher; SageAttention3 differs in 13 of 21.

## Where existing options fall short

| Approach | Cache stored as | Work before each call | Saves memory | Faster attention | Quality in streaming rollouts |
|---|---|---|---|---|---|
| SageAttention2++ (8-bit attention) | bf16 | re-quantise the whole window | no | yes | same as baseline |
| 8-bit persistent cache (LightX2V) | 8-bit, written once | none | yes | yes | same as baseline |
| SageAttention3 (4-bit attention) | bf16 | re-quantise the whole window | no | about the same as 8-bit | collapses |
| LongLive 2.0 NVFP4 KV cache | 4-bit, written once | de-quantise the whole cache | yes | no (attention about 8% slower; whole network as slow as bf16) | about 1.6 points below 8-bit |
| **ZenAttention** | 4-bit, written once | none | yes | yes, fastest | close to 8-bit (0.2 to 0.3 points below on 1.3B models; not separable on 5B) |

## Head to head with LongLive 2.0

LongLive 2.0 ships its own NVFP4 KV cache. It stores keys and values in 4 bits, then converts
the whole cache back to bf16 before every attention call and runs ordinary bf16 attention. It
saves memory and not time, and it applies no bias correction. ZenAttention keeps the cache in
4 bits as well, computes attention on the stored 4-bit data, and corrects the bias that 4-bit
operands introduce.

Both on LongLive-2.0-5B, 704x1280, 32-frame window, same prompts and seeds:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_longlive2_dark.svg">
  <img src="assets/fig_longlive2_light.svg" alt="ZenAttention against the LongLive 2.0 NVFP4 KV cache: self-attention path 27.3 s against 84.8 s, whole model with 4-bit linear layers 68.8 s against 126.4 s with the same peak memory (11.0 against 10.9 GiB), detail change -0.7% against -1.6%, cache size 3.23 GiB against 2.72 GiB" width="920">
</picture>

- **Attention time.** The LongLive 2.0 cache does not make attention faster; it makes it slower.
  In a 64-second rollout with its compiled quantiser its path takes 84.8 s (bf16 attention 78.9 s,
  de-quantising 3.5 s, quantising 2.4 s) against 78.7 s for plain bf16, 33.5 s for
  SageAttention2++ and 27.3 s for ZenAttention.
- **The whole model in 4 bits.** LongLive 2.0 also ships 4-bit linear layers (W4A4), which run as
  native FP4 matrix products on this GPU. With those weights attention dominates the denoising
  time, so the attention kernel decides the total. With LongLive 2.0's own inference script, 64 s
  of video, one prompt, median of 5 runs: 126.4 s as shipped, 68.8 s with the same weights and
  ZenAttention (1.84x). Peak memory is the same for both (10.9 and 11.0 GiB while denoising). An
  earlier one-run figure of 12.4 GB against 10.2 GB came from the shipped script also allocating a
  cache for the unconditional branch, which is not used at guidance 1; it was not a property of
  either attention. On four prompts with three runs each, neither can be told apart in quality from
  W4A4 with bf16 attention.
- **Quality with bf16 weights.** Eight prompts, two or three runs per kernel and prompt. The
  LongLive 2.0 cache is 1.8 points below the baseline in detail (lower on all 8 prompts) and
  1.6 +- 0.7 points below SageAttention2++ (lower on 7 of 8). ZenAttention is 0.7 +- 0.7 points
  below SageAttention2++ (lower on 5 of 8), which this sample cannot separate from zero, and
  0.9 +- 0.4 points above the LongLive cache (higher on 7 of 8). The sample resolves differences
  of about 1.6 points, so a gap as small as the 0.2 to 0.3 points seen on the 1.3B models can
  neither be seen nor ruled out here. (An earlier interim figure on five prompts, 1.9 points
  below 8-bit, did not hold up on the full sample.)
- **Memory.** Both cut the bf16 cache (9.67 GiB) by about three times: 2.72 GiB for the LongLive
  2.0 cache, 3.23 GiB for ZenAttention, which also keeps an 8-bit record of the newest frame. With
  LongLive 2.0's inference script and the same settings for every path, peak memory allocated
  through PyTorch while denoising is 24.3 GiB with the bf16 cache, 17.4 GiB with the LongLive 2.0
  cache and 17.5 GiB with ZenAttention: the two 4-bit caches give the same peak. In our own harness
  windows of 48 and 64 frames fit in 32 GB with ZenAttention (19.3 GB and 20.9 GB) where the bf16
  cache does not.

![LongLive-2.0-5B, second prompt](assets/longlive2_5b_goldrush.gif)

Full videos (first 64 s): [reading on a cloud](assets/longlive2_5b_reading.mp4),
[gold-rush town](assets/longlive2_5b_goldrush.mp4).

How to read this comparison:

- The quality numbers have one to three runs per kernel per prompt. At the full 128 seconds the
  baseline's own spread reaches 3 to 6 points and neither method can be told apart from it.
- LongLive 2.0's quantiser was built with its compiled CUDA backend for the timings; with its
  reference backend quantising alone takes longer than the attention.
- LongLive-2.0-5B needs 7040 queries per call. The binary in this repository accepts up to 7168;
  on 5B calls it gives the same bits as the wider development build some measurements above used.
- Settings needed to run LongLive 2.0's script on a 32 GB card, applied to every path in the timing
  and memory numbers: T5 on the CPU (the script's own low-memory weight streaming), no key/value
  cache for the unconditional branch (guidance 1), the caches released before the final VAE decode,
  and the decode streamed to host memory (same pixels).

## Results by model

All measurements on one RTX 5090 with compiled kernels (no emulation). The first chunk of every
rollout goes through the baseline kernel; all later chunks use the kernel under test.

Besides VBench, quality is reported as the change, in percent, of latent statistics relative to
the bf16 baseline. *Detail* is the norm of a 3-frame latent chunk minus its 3x3 box mean; a
negative value means the picture is losing fine structure. The baseline's own spread is half the
difference between two baseline runs that differ by a 0.17% perturbation; a kernel inside that
spread cannot be distinguished from the baseline. These statistics resolve smaller differences
than VBench does: every low-bit kernel, 8-bit included, shrinks detail by 0.2 to 0.3% in the
first seconds, which VBench does not register.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_quality_dark.svg">
  <img src="assets/fig_quality_light.svg" alt="Change of latent detail relative to the bf16 baseline on LongLive-1.3B, CausVid and LongLive-2.0-5B" width="920">
</picture>

### Self-Forcing (Wan 2.1 1.3B, 480x832)

- **Speed.** One-minute rollout: 17.1 s of self-attention against 25.4 s for SageAttention2++
  (1.49x) and 22.9 s for the 8-bit persistent cache (1.34x). One call with 18 frames of history:
  1.40 ms against 2.12 ms. Whole denoising network with the upstream pipeline: 52.2 s against
  63.0 s (1.21x) and 98.8 s for bf16 (1.89x).
- **Peak memory, whole pipeline.** With `install(pipeline.generator.model, pipeline)` the upstream
  pipeline does not allocate its bf16 key/value cache, which the kernel does not read. Peak device
  memory (nvidia-smi) at 18 / 45 / 240 latent frames, VAE decoding at 18 and 45: 14.00 / 16.29 /
  8.96 GiB against 17.02 / 19.32 / 11.98 for bf16 and 17.03 / 19.35 / 12.14 for SageAttention2++,
  about 3 GiB less. Through PyTorch: 9.70 / 9.97 / 7.67 GiB against 12.71 / 12.97 / 10.67 for both.
- **Memory.** 5.62 GiB (bf16), 2.83 GiB (8-bit persistent cache), 1.94 GiB (ZenAttention).
- **Quality.** VBench: no dimension differs from the baseline or from 8-bit attention on 40
  prompts at 11 seconds. At one minute (8 prompts) the only dimension that differs is imaging
  quality, 2.1 points above the baseline. Latent statistics:
  on 8 held-out prompts at 45 latent frames no prompt shows a detail gap to 8-bit attention under
  a criterion fixed before the runs (ZenAttention at least 3 points from the baseline while
  SageAttention2++ stays within 2). SageAttention3 loses 11% to 31% of detail in the first 30
  seconds.
- **Known failure case.** The results above are for rollouts whose first chunk comes from bf16
  attention, the normal way to run the model. Starting one of the held-out prompts from an fp32
  first chunk instead, ZenAttention loses about 6 points of detail once the window starts to
  slide in two rollouts out of three (51 of 74); SageAttention2++ never does (0 of 8). A scan of
  24 further prompts, two rollouts each, finds the same kind of drop in about 8% of rollouts with
  either kind of first chunk, against 2 to 4% for SageAttention2++ and for the baseline rerun.
  Where we decoded such a drop, it is visible: at the start of the last chunk the picture turns
  hazy and grey within a few frames and stays so (one prompt, both rollouts; frame-to-frame change
  jumps from 2-4 to 13-14 grey levels). VBench does not flag it. A chunk-boundary jump metric finds
  no such event in ZenAttention's 40 standard prompts and 5 in SageAttention3's.
- **Rollouts with more detail.** In the same scan some ZenAttention rollouts end with much more
  latent detail than the baseline (up to +27%). Decoded, these are not noise or flicker but a
  different evolution of the scene: one keeps a sharp frontal shot and a detailed street where the
  baseline turns to a blurred back view; another keeps a starry sky the baseline loses. 8-bit
  attention diverges in the same way less often.
- **Optional robust layout.** Letting the 8-bit tier cover the whole newest chunk instead of its
  last frame (a constructor argument, no other change) removes most drops on the failing prompt
  (3 of 21 rollouts) at 3.6% more time per call and a 12.6% larger cache. It does not lower the
  rate in the 24-prompt scan, so it is not the default.

### LongLive-1.3B (one minute, 8 held-out prompts, 2 runs per kernel)

LongLive keeps the first chunk permanently plus the most recent chunks. The kernel supports
this layout without changes.

![LongLive-1.3B around 30 s](assets/longlive_1.3b_reading.gif)

*Seconds 27 to 33. Top: bf16 baseline, SageAttention2++ (8-bit). Bottom: ZenAttention,
SageAttention3 (naive 4-bit).*

![LongLive-1.3B, second prompt](assets/longlive_1.3b_goldrush.gif)

- **Speed.** 10.8 s of self-attention per one-minute video against 14.6 s for SageAttention2++
  (1.35x) and 33.7 s for bf16. Whole denoising network with LongLive's own inference script (one
  prompt, median of 5 timed runs after a warm-up): 60.7 s against 69.3 s for SageAttention2++
  (1.14x) and 87.8 s for bf16 (1.45x). Part of the gap to SageAttention2++ is the copy of the bf16
  cache that the upstream forward makes at every call, which the integration does not need.
- **Peak memory.** With `install(pipeline.generator.model, pipeline)`, peak memory allocated through
  PyTorch during denoising is 16.40 GiB against 18.63 GiB for bf16 and 18.71 GiB for
  SageAttention2++, and 20.14 GiB against 21.54 GiB including VAE decoding. The upstream script
  decodes all 957 frames at once, which does not fit in 32 GB for any kernel at one minute; these
  runs decode frame by frame (pixels bit-identical to the upstream decode on 24 frames).
- **Quality.** No prompt meets the gap criterion; the largest deviation is 1.8 points.
  ZenAttention is nevertheless about 0.3 points below 8-bit attention in detail, consistently
  enough to be resolved on this model, whose baseline is very stable. The difference is not
  visible. SageAttention3 loses 15 points.

Full one-minute videos: [reading on a cloud](assets/longlive_1.3b_reading.mp4),
[gold-rush town](assets/longlive_1.3b_goldrush.mp4).

### LongLive-2.0-5B

See *Head to head with LongLive 2.0* above. Against the generic kernels on this model:
SageAttention2++ 68.8 s, SageAttention3 65.0 s with 10 points less detail, ZenAttention 55.6 s
of self-attention for a 128-second video. Whole denoising network with LongLive 2.0's own script
and `integrations/longlive2.py` (64 s of video): 107.3 s against 119.8 s for SageAttention2++ and
164.6 s for bf16.

### More streaming models

The models LongLive 2.0 compares against that keep a key/value cache and use softmax attention,
plus one 14B model. All are built on Wan 2.1 and run with the kernel unchanged.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig_speed_more_dark.svg">
  <img src="assets/fig_speed_more_light.svg" alt="Self-attention time on Causal-Forcing, Context-Forcing, CausVid and Krea Realtime 14B" width="920">
</picture>

- **Causal-Forcing** (8 prompts, native 5 seconds): detail -0.4% for SageAttention2++, -0.9% for
  ZenAttention, -17.7% for SageAttention3; no prompt meets the gap criterion. At one minute, beyond
  the length it was trained for, two baseline runs differ by up to 20 points and nothing but
  SageAttention3's loss can be resolved.
- **CausVid** (8 prompts, native 5 seconds): detail +0.0% / -0.4% / -9.4% in the same order; no
  gap. In its long mode (13 overlapped rollouts, 59 seconds) one prompt of 8 meets the gap
  criterion while 8-bit attention deviates as much on another.
- **Context-Forcing** (8 prompts, one minute): two prompts of 8 meet the gap criterion, one high
  and one low; averaged over prompts ZenAttention is +0.1% and SageAttention2++ -0.9%, with the
  baseline's own spread at 1.6 points, so the two cannot be separated. This model re-applies the
  positional rotation to cached keys when its context shifts, so part of the cache is re-quantised
  (about four group writes per chunk, 4% of the attention time).
- **Krea Realtime 14B**: runs on a 32 GB card only with part of the weights swapped in from host
  memory. Its cache holds 3 frames, of which 2 are 4-bit, so there is little to gain: 1.09x in
  attention, under 1% of the rollout. One prompt, one run per kernel.

Across the models whose baseline is stable enough to resolve it (LongLive-1.3B, Causal-Forcing,
CausVid), ZenAttention sits 0.3 to 0.5 points of latent detail below 8-bit attention. VBench does
not register a difference of this size.

Not applicable: SANA-Video (linear attention; its cache is not a set of keys), SkyReels-V2 and
bidirectional Wan (no key/value cache), NOVA (head dimension 64, cache read once per frame).
Rolling-Forcing denoises five chunks jointly, 23,400 queries per call against this kernel's limit
of 5,120, and would keep only about a quarter of its keys in 4 bits.

### Scope

The method targets Wan-family models with a ring cache, and the gain grows with the length of
the cache. On MAGI-1 (4.5B) it gives no advantage: the middle layers put 50% to 63% of the
attention mass on frames that ZenAttention keeps in 4 bits, the per-call error falls between
8-bit attention and SageAttention3, and the whole rollout is 1.8% faster.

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
| `integrations/` | Glue code for Self-Forcing, LongLive-1.3B (`longlive.py`) and LongLive 2.0 (`longlive2.py`); usage in each file's docstring |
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
- Limits of this binary: head dimension 128, batch size 1, at most 7168 queries per call and 8
  cached chunks. Self-Forcing, LongLive-1.3B and LongLive-2.0-5B (7040 queries per call at
  704x1280) fit.

## License

To be announced with the public release. See `NOTICE` for third-party attributions.
