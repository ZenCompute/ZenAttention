# Comparison and analysis

Speed, memory and quality of ZenAttention on eight streaming video and world models, on one page.
Per-model details, side-by-side clips and full videos: [Speed](results/speed.md),
[Memory](results/memory.md), [Quality](results/quality.md) and
[Head to head with LongLive 2.0](results/longlive2.md). Back to the [README](../README.md).

## What is compared

| Kernel | Arithmetic | Key/value cache |
|---|---|---|
| FlashAttention2 | bf16 | bf16 |
| SageAttention2++ | 8-bit (INT8 QK, FP8 PV) | bf16, re-quantised at every call |
| LightX2V persistent cache | 8-bit | 8-bit, written once |
| SageAttention3 | 4-bit (NVFP4) | bf16, re-quantised at every call |
| LongLive 2.0 NVFP4 KV cache | bf16 | NVFP4, de-quantised to bf16 at every call |
| **ZenAttention** | 4-bit for older frames, 8-bit for the newest frame and the current chunk | NVFP4 records, written once |

How the numbers were taken:

- One RTX 5090, compiled kernels, all kernels of one comparison in the same run. The first chunk
  of every rollout goes through bf16 attention.
- Quality is paired: every kernel generates the same prompt with the same seed. The baseline's own
  spread comes from rerunning bf16 with a 0.17% perturbation of every attention output.
- A VBench cell is flagged when its mean difference from bf16 is more than three times the
  baseline's own and at least 7 in 8 prompts agree in sign (rule fixed before the runs). There are
  21 cells: 7 dimensions times whole video, first third and last third.
- *Latent detail* is the norm of a latent chunk minus its 3x3 box mean, as a change in percent
  against the bf16 baseline. A negative value means the picture is losing fine structure. It is a
  finer scale than VBench.

## At a glance

| Model | Self-attention vs 8-bit | Self-attention vs bf16 | Whole denoising network vs 8-bit / bf16 | Latent detail vs bf16: 8-bit / ZenAttention / SageAttention3 |
|---|---|---|---|---|
| Self-Forcing 1.3B | 1.46x | 3.3x | 1.21x / 1.89x (one minute) | −0.17% / −0.25% / −19.2% (946 prompts, 11 s) |
| Causal-Forcing 1.3B | 1.48x | 3.5x | | −0.32% / −0.57% / −15.6% |
| Context-Forcing 1.3B | 1.42x | 3.4x | | −0.38% / −0.56% / −13.4% |
| CausVid 1.3B | 1.50x | 2.9x | | −0.06% / −0.25% / −9.2% |
| LongLive-1.3B | 1.35x | 3.1x | 1.14x / 1.45x (one minute) | −0.07% / −0.17% / −16.4% |
| LingBot-World v2 1.3B | 1.23x | 3.0x | | +0.18% / −0.48% / −13.3% |
| LongLive-2.0-5B | 1.24x | 2.9x | 1.12x / 1.53x (64 s); 1.84x over LongLive 2.0 as shipped with its 4-bit linear layers | +0.16% / −0.23% / −9.4% |
| ABot-World-0 5B | 1.37x | 2.6x | | −0.04% / −0.27% / −3.8% |

Self-attention times include the 4-bit cache writes. The whole denoising network was timed with
each model's own inference script on the three models that have glue code here. Latent detail is
the mean over 32 prompts or settings per model unless stated (SageAttention3 on 8 prompts for
Causal-Forcing, CausVid, Context-Forcing and both LongLive models).

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_speedup_dark.svg">
  <img src="../assets/fig_speedup_light.svg" alt="ZenAttention self-attention speed relative to SageAttention2++, same run: Self-Forcing 1.46x, Causal-Forcing 1.48x, Context-Forcing 1.42x, CausVid 1.50x, LongLive-1.3B 1.35x, LongLive-2.0-5B 1.24x, LingBot-World v2 1.3B 1.23x, ABot-World-0 5B 1.37x" width="920">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_e2e_dark.svg">
  <img src="../assets/fig_e2e_light.svg" alt="End-to-end denoising time. Self-Forcing at one minute: bf16 98.8 s, SageAttention2++ 63.0 s, ZenAttention 52.2 s. LongLive-1.3B at one minute: bf16 87.8 s, SageAttention2++ 69.3 s, ZenAttention 60.7 s. LongLive-2.0-5B, 64 s: bf16 164.6 s, LongLive 2.0 NVFP4 KV cache 164.8 s, SageAttention2++ 119.8 s, ZenAttention 107.3 s" width="920">
</picture>

- **1.23x to 1.50x faster than 8-bit attention and 2.6x to 3.5x faster than bf16 on all eight
  models.** SageAttention2++ keeps a bf16 cache and re-quantises the whole window at every call.
  ZenAttention reads older frames in 4 bits as they were stored and quantises only the queries.
- **1.12x to 1.21x for the whole denoising network over 8-bit, 1.45x to 1.89x over bf16.** On
  Self-Forcing the gain grows with video length (1.10x at 4 s, 1.21x at one minute) because the
  cache fills up and attention takes a larger share of the time.
- **A 4-bit cache by itself does not save time.** LongLive 2.0's NVFP4 cache de-quantises the whole
  cache to bf16 before every call, so its denoising network takes as long as with bf16 (164.8 s
  against 164.6 s for 64 s of video). ZenAttention takes 107.3 s. With LongLive 2.0's 4-bit linear
  layers, the whole model takes 68.8 s with ZenAttention against 126.4 s as shipped (1.84x).

## Memory

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_memory_dark.svg">
  <img src="../assets/fig_memory_light.svg" alt="KV-cache size on Self-Forcing (bf16 5.62 GiB, 8-bit persistent cache 2.83 GiB, ZenAttention 1.94 GiB) and LongLive-2.0-5B (bf16 9.67 GiB, LongLive 2.0 NVFP4 KV cache 2.72 GiB, ZenAttention 3.23 GiB), and peak GPU memory while denoising on Self-Forcing (10.7 against 7.7 GiB), LongLive-1.3B (18.6 against 16.4 GiB) and LongLive-2.0-5B (24.3 against 17.5 GiB)" width="920">
</picture>

- **A third of the cache.** 1.94 GiB against 5.62 GiB in bf16 on Self-Forcing (2.83 GiB for the
  8-bit persistent cache), and 3.23 GiB against 9.67 GiB on LongLive-2.0-5B.
- **Lower peak memory.** The kernel does not read a bf16 cache, so none is allocated. Peak GPU
  memory while denoising falls from 10.7 to 7.7 GiB on Self-Forcing, from 18.6 to 16.4 GiB on
  LongLive-1.3B and from 24.3 to 17.5 GiB on LongLive-2.0-5B. SageAttention2++ keeps the bf16
  cache and peaks where bf16 does.

## Quality

### VBench

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_vbench_dark.svg">
  <img src="../assets/fig_vbench_light.svg" alt="VBench scores relative to the bf16 baseline on Self-Forcing. 946 prompts at 11 seconds: SageAttention2++ and ZenAttention within 0.03 points on subject consistency, background consistency, aesthetic and imaging quality; SageAttention3 2.7 to 5.0 points lower. 128 prompts at one minute: SageAttention2++ and ZenAttention within 0.42 points; SageAttention3 4.1 to 18.8 points lower" width="920">
</picture>

- **On all 946 VBench prompts (11 s) and on 128 MovieGen prompts at one minute, no VBench cell
  separates ZenAttention from bf16 or from SageAttention2++.** At 946 prompts every 95% interval of
  ZenAttention minus bf16 lies within ±0.09 points.
- **The test detects a 4-bit failure.** The same rule flags SageAttention3 in 10 of 21 cells at
  11 s and in 14 of 21 at one minute, by up to 5 and 19 points.
- **Under LongLive 2.0's own protocol** (VBench-Long, 60-second videos, 32 MovieGen prompts) on
  LongLive-2.0-5B, no dimension separates ZenAttention from bf16 or from 8-bit attention, and
  ZenAttention is above LongLive 2.0's own cache by 0.29 points in subject consistency and 0.14 in
  background consistency. Details in [Head to head with LongLive 2.0](results/longlive2.md).

### Latent detail

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_quality_dark.svg">
  <img src="../assets/fig_quality_light.svg" alt="Change of latent detail relative to bf16 on eight models. SageAttention2++ between -0.60 and +0.18 percent, ZenAttention between -0.57 and +0.02 percent, LongLive 2.0 NVFP4 KV cache -0.48 percent on LongLive-2.0-5B, SageAttention3 between -3.8 and -27.9 percent" width="920">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_gap_dark.svg">
  <img src="../assets/fig_gap_light.svg" alt="ZenAttention minus SageAttention2++ in latent detail with 95 percent intervals: Self-Forcing 946 prompts -0.08; Self-Forcing one minute +0.62; LongLive-1.3B -0.10; LongLive-2.0-5B -0.39; Causal-Forcing -0.25; CausVid -0.19; Context-Forcing -0.17; LingBot-World -0.66; ABot-World -0.23. The interval excludes zero on Causal-Forcing, CausVid and LingBot-World" width="920">
</picture>

- **ZenAttention stays within 0.7% of bf16 on every model, as 8-bit attention does; SageAttention3
  loses 4% to 28%.**
- **Against 8-bit attention directly**, the two stay within 0.7 points on every model. On five of
  eight models, including all 946 Self-Forcing prompts, the 95% interval of their difference
  includes zero; on CausVid, Causal-Forcing and LingBot-World ZenAttention keeps 0.19, 0.25 and
  0.66 points less detail, which VBench does not register.

## Scope

- **The gain grows with the cache.** With a very short cache, or when attention is a small share
  of the model, the gain is smaller.
- **Binary limits.** Head dimension 128, batch size 1, at most 7168 queries per call and 8 cached
  chunks; GPUs with compute capability 12.0.
- Models the method does not apply to, and one-minute stability on Self-Forcing:
  [Known issues and scope](known_issues.md).
