# Head to head with LongLive 2.0

ZenAttention against the NVFP4 KV cache that LongLive 2.0 ships, on LongLive-2.0-5B: attention
time, the whole model in 4 bits, quality and memory. Back to the [README](../../README.md).

![LongLive-2.0-5B around 30 s: baseline, 8-bit, ZenAttention, naive 4-bit, LongLive 2.0 NVFP4 cache](../../assets/longlive2_5b_reading.gif)

*LongLive-2.0-5B, 704x1280, seconds 28 to 34 of the rollout. Same prompt and seed; only the
self-attention kernel on cached history differs. Top: bf16 baseline, SageAttention2++ (8-bit),
ZenAttention. Bottom: SageAttention3 (naive 4-bit), LongLive 2.0's own NVFP4 KV cache, the
baseline rerun with a small perturbation.*

LongLive 2.0 ships its own NVFP4 KV cache. It stores keys and values in 4 bits, then converts
the whole cache back to bf16 before every attention call and runs ordinary bf16 attention. It
saves memory and not time, and it applies no bias correction. ZenAttention keeps the cache in
4 bits as well, computes attention on the stored 4-bit data, and corrects the bias that 4-bit
operands introduce.

Both on LongLive-2.0-5B, 704x1280, 32-frame window, same prompts and seeds:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_longlive2_dark.svg">
  <img src="../../assets/fig_longlive2_light.svg" alt="ZenAttention against the LongLive 2.0 NVFP4 KV cache: self-attention path 27.3 s against 84.8 s, whole model with 4-bit linear layers 68.8 s against 126.4 s with the same peak memory (11.0 against 10.9 GiB), detail change -0.7% against -1.6%, cache size 3.23 GiB against 2.72 GiB" width="920">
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

![LongLive-2.0-5B, second prompt](../../assets/longlive2_5b_goldrush.gif)

Full videos (first 64 s): [reading on a cloud](../../assets/longlive2_5b_reading.mp4),
[gold-rush town](../../assets/longlive2_5b_goldrush.mp4).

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

Against the generic kernels (bf16 FlashAttention, SageAttention2++, SageAttention3) on this model,
see the LongLive-2.0-5B sections of [Speed](speed.md) and [Quality](quality.md).
