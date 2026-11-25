# Head-to-head with LongLive 2.0

ZenAttention vs. LongLive 2.0's built-in NVFP4 KV cache on **LongLive-2.0-5B** (704×1280): attention latency, full 4-bit (W4A4) denoising speed, memory, and VBench-Long quality. Back to the [README](../../README.md).

![LongLive-2.0-5B around 30 s: baseline, 8-bit, ZenAttention, naive 4-bit, LongLive 2.0 NVFP4 cache](../../assets/longlive2_5b_reading.gif)

*LongLive-2.0-5B (704×1280), seconds 28–34 of a 64-second rollout (same prompt and seed; only the cached self-attention path differs). Top: bf16 baseline, SageAttention2++ (8-bit), ZenAttention. Bottom: SageAttention3 (uncorrected 4-bit), LongLive 2.0 NVFP4 KV cache, perturbed bf16 reference.*

LongLive 2.0's built-in cache stores keys and values in NVFP4, then dequantizes the entire cache back to bf16 before every attention call—saving memory without speeding up attention. ZenAttention stores the cache in NVFP4 as well, but computes attention directly on the stored 4-bit records with closed-form bias corrections.

All timings use LongLive 2.0's official inference script on a single NVIDIA RTX 5090 at 704×1280 with identical settings across all paths:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_longlive2_dark.svg">
  <img src="../../assets/fig_longlive2_light.svg" alt="ZenAttention against the LongLive 2.0 NVFP4 KV cache: self-attention path 27.3 s against 84.8 s, whole model with 4-bit linear layers 68.8 s against 126.4 s with the same peak memory (11.0 against 10.9 GiB), latent detail -0.23% against -0.48%, cache size 3.23 GiB against 2.72 GiB" width="920">
</picture>

- **Self-attention path (64 s rollout):** LongLive 2.0's NVFP4 cache takes **84.8 s** (78.9 s bf16 attention + 3.5 s dequantization + 2.4 s quantization) vs. **78.7 s** for plain bf16, **33.5 s** for SageAttention2++, and **27.3 s** for ZenAttention.
- **Full denoising network, bf16 weights (64 s, median of 5 runs):** 164.8 s (LongLive 2.0 NVFP4 cache), 164.6 s (bf16), 119.8 s (SageAttention2++), and **107.3 s** (ZenAttention).
- **Full 4-bit model (W4A4 linear layers):** With LongLive 2.0's native FP4 linear layers, attention dominates denoising time: **126.4 s** in the official 4-bit release vs. **68.8 s** with ZenAttention (**1.84× faster**) at virtually identical peak VRAM (**10.9 vs. 11.0 GiB**). Comparing all four paths with W4A4 weights gives 127.2 s (4-bit release, 10.9 GiB), 127.0 s (bf16 attention, 17.9 GiB), 82.6 s (SageAttention2++, 18.1 GiB), and **70.2 s** (ZenAttention, 11.0 GiB; **1.18×** over SageAttention2++).
- **Memory (bf16 weights):** Both caches cut the 9.67 GiB bf16 cache by roughly two-thirds (2.72 GiB for LongLive 2.0's cache; 3.23 GiB for ZenAttention, which includes the 8-bit newest-frame record and correction statistics). Peak denoising VRAM drops from 24.3 GiB (bf16) to **17.4 GiB** (LongLive 2.0 cache) and **17.5 GiB** (ZenAttention).

## Quality under VBench-Long

VBench-Long on 32 MovieGen prompts (60-second videos at 704×1280, bf16 weights; score × 100, higher is better):

| Metric | bf16 | bf16 (perturbed) | SageAttention2++ | LongLive 2.0 NVFP4 cache | **ZenAttention** |
|---|---:|---:|---:|---:|---:|
| Subject consistency | 98.05 | 97.91 | 98.01 | 97.81 | **98.10** |
| Background consistency | 97.19 | 97.14 | 97.22 | 97.07 | **97.22** |
| Motion smoothness | 99.07 | 98.99 | 99.03 | 99.03 | **99.09** |
| Dynamic degree | 56.25 | 56.04 | 50.62 | 55.42 | 52.19 |
| Aesthetic quality | 58.67 | 59.13 | 58.06 | 58.35 | **59.16** |
| Imaging quality | 68.14 | 68.32 | 67.98 | 68.46 | **68.52** |

No dimension separates ZenAttention from bf16 or SageAttention2++, whereas SageAttention3 (8 prompts) degrades in subject consistency, background consistency, and imaging quality. In prompt-level 95% bootstrap intervals, every `ZenAttention − bf16` interval includes zero, while LongLive 2.0's NVFP4 cache sits **0.24 [0.06, 0.45]** points below bf16 in subject consistency. Directly paired against LongLive 2.0's cache, ZenAttention scores higher by **+0.29 [0.12, 0.48]** in subject consistency, **+0.14 [0.02, 0.28]** in background consistency, and **+0.07 [0.01, 0.12]** in motion smoothness. (Dynamic degree measures the fraction of 2-second clips classified as dynamic, with paired standard error ~3 points on 32 prompts.)

Latent detail on the same 32 prompts: **−0.23%** (ZenAttention), +0.16% (SageAttention2++), and −0.48% (LongLive 2.0 cache)—all within baseline spread—compared to **−9.4%** for SageAttention3 (8 prompts).

![LongLive-2.0-5B, second prompt](../../assets/longlive2_5b_goldrush.gif)

Full 64-second comparison videos: [reading on a cloud](../../assets/longlive2_5b_reading.mp4) · [gold-rush town](../../assets/longlive2_5b_goldrush.mp4).
