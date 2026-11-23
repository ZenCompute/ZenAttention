# Comparison and analysis

Every measured comparison of ZenAttention on one page: speed, memory and quality on nine streaming
video and world models, what the numbers show, and where the method does not help. The per-topic
pages add per-model details, side-by-side clips and full videos: [Speed](results/speed.md),
[Memory](results/memory.md), [Quality](results/quality.md),
[Head to head with LongLive 2.0](results/longlive2.md) and
[Known issues and scope](known_issues.md). Back to the [README](../README.md).

## What is compared

| Kernel | Arithmetic | Key/value cache | Role in these comparisons |
|---|---|---|---|
| FlashAttention2 | bf16 | bf16 | baseline and quality reference |
| SageAttention2++ | 8-bit (INT8 QK, FP8 PV) | bf16, re-quantised at every call | fastest generic kernel; shipped default of ABot-World |
| LightX2V persistent cache | 8-bit | 8-bit, written once | an 8-bit cache format |
| SageAttention3 | 4-bit (NVFP4) | bf16, re-quantised at every call | 4-bit attention without corrections |
| LongLive 2.0 NVFP4 KV cache | bf16 | NVFP4, de-quantised to bf16 at every call | LongLive 2.0's own 4-bit cache |
| **ZenAttention** | 4-bit for older frames, 8-bit for the newest frame and the current chunk | NVFP4 records, written once | this repository |

How the numbers were taken:

- All kernels of one comparison run on the same GPU, in the same process, with compiled kernels
  (no emulation). The first chunk of every rollout goes through bf16 attention.
- Timings are on an RTX 5090. Quality is on an RTX 5090, except the 32-prompt runs of
  Causal-Forcing, CausVid and Context-Forcing, which ran on an RTX PRO 6000 Blackwell (same compute
  capability 12.0).
- Quality is paired: every kernel generates the same prompt with the same seed, one run per kernel
  unless stated. The baseline's own spread comes from rerunning bf16 with a 0.17% perturbation of
  every attention output (2 to 4 such runs per prompt).
- VBench decision rule, fixed before the runs: a cell differs when its mean difference is more
  than three times the baseline's own and at least 7 in 8 prompts agree in sign. There are 21
  cells: 7 dimensions times whole video, first third and last third.
- *Latent detail* is the norm of a 3-frame latent chunk minus its 3x3 box mean, as a change in
  percent against the bf16 baseline. A negative value means the picture is losing fine structure.
  It resolves differences of a few tenths of a percent, which VBench does not register.

## At a glance

| Model | Self-attention vs 8-bit | Self-attention vs bf16 | Whole denoising network vs 8-bit / bf16 | VBench cells that separate ZenAttention from bf16 or 8-bit | Latent detail, ZenAttention minus 8-bit [95% interval] |
|---|---|---|---|---|---|
| Self-Forcing 1.3B | 1.49x | 3.4x | 1.21x / 1.89x (one minute) | 0 of 21 on 946 prompts (11 s); 0 of 21 on 128 prompts (one minute) | −0.08 [−0.16, +0.01] (946 prompts) |
| LongLive-1.3B | 1.35x | 3.1x | 1.14x / 1.45x (one minute) | not run | −0.10 [−0.71, +0.44] (32 prompts) |
| LongLive-2.0-5B | 1.24x | 2.9x | 1.12x / 1.53x (64 s); 1.84x over LongLive 2.0 as shipped with its 4-bit linear layers | 0 of 6 VBench-Long dimensions (32 prompts, 60 s) | −0.69 [−2.35, +0.97] (8 prompts) |
| Causal-Forcing 1.3B | 1.48x | 3.5x | not measured | not run | −0.25 [−0.51, −0.01] (32 prompts) |
| Context-Forcing 1.3B | 1.42x | 3.4x | not measured | not run | −0.17 [−1.32, +0.91] (32 prompts) |
| CausVid 1.3B | 1.50x | 2.9x | not measured | not run | −0.19 [−0.29, −0.08] (32 prompts) |
| LingBot-World v2 1.3B | 1.23x | 3.0x | not measured | not run | −0.66 [−1.09, −0.23] (32 settings) |
| ABot-World-0 5B | 1.37x | 2.6x | not measured | not run | −0.23 [−0.68, +0.22] (32 settings) |
| Krea Realtime 14B | 1.09x | 2.4x | not measured (weights swapped in from host memory on a 32 GB card) | not run | one prompt only |

Each speed ratio compares kernels measured in the same run. Self-attention times exclude the 4-bit
cache writes, except on the two world models, where they are included (on Self-Forcing the ratio is
1.47x with them). The Self-Forcing bf16 time comes from a separate run and is scaled by that run's
SageAttention2++ time. The 1.3B timings were taken with the previous binary build; the current one
gives identical outputs at about 0.5% more time per call.

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_speedup_dark.svg">
  <img src="../assets/fig_speedup_light.svg" alt="ZenAttention self-attention speed relative to SageAttention2++, same run: Self-Forcing 1.49x, Causal-Forcing 1.48x, Context-Forcing 1.42x, CausVid 1.50x, LongLive-1.3B 1.35x, LongLive-2.0-5B 1.24x, LingBot-World v2 1.3B 1.23x, ABot-World-0 5B 1.37x, Krea Realtime 14B 1.09x" width="920">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_e2e_dark.svg">
  <img src="../assets/fig_e2e_light.svg" alt="End-to-end denoising time. Self-Forcing at one minute: bf16 98.8 s, SageAttention2++ 63.0 s, ZenAttention 52.2 s. LongLive-1.3B at one minute: bf16 87.8 s, SageAttention2++ 69.3 s, ZenAttention 60.7 s. LongLive-2.0-5B, 64 s: bf16 164.6 s, LongLive 2.0 NVFP4 KV cache 164.8 s, SageAttention2++ 119.8 s, ZenAttention 107.3 s" width="920">
</picture>

- **1.23x to 1.50x faster than 8-bit attention on eight of nine models.** SageAttention2++ keeps a
  bf16 cache and re-quantises the whole window at every call. ZenAttention reads older frames in 4
  bits as they were stored and quantises only the queries. The gain follows how much of each call
  reads 4-bit history: Krea Realtime 14B keeps 3 frames of context, of which 2 are 4-bit, and gains
  only 1.09x.
- **1.12x to 1.21x for the whole denoising network over 8-bit, 1.45x to 1.89x over bf16**, measured
  with each model's own inference script on the three models that have glue code here. On
  Self-Forcing the gain grows with video length (1.10x, 1.18x, 1.21x at about 4 s, 11 s and one
  minute) because the cache fills up and attention takes a larger share of the time.
- **A 4-bit cache by itself does not save time.** LongLive 2.0's NVFP4 cache de-quantises the whole
  cache to bf16 before every call, so its denoising network takes as long as with bf16 (164.8 s
  against 164.6 s for 64 s of video). ZenAttention takes 107.3 s. With LongLive 2.0's 4-bit linear
  layers, the whole model takes 68.8 s with ZenAttention against 126.4 s as shipped (1.84x).

## Memory

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_memory_dark.svg">
  <img src="../assets/fig_memory_light.svg" alt="KV-cache size on Self-Forcing and LongLive-2.0-5B, and measured peak GPU memory on LongLive-2.0-5B" width="920">
</picture>

- **Self-Forcing:** the cache is 1.94 GiB against 5.62 GiB in bf16 (2.9x smaller) and 2.83 GiB for
  the 8-bit persistent cache. Peak device memory of the whole pipeline is about 3 GiB below bf16 at
  4 s, 11 s and one minute of video.
- **LongLive-2.0-5B:** 3.23 GiB against 9.67 GiB in bf16. LongLive 2.0's own cache is smaller
  (2.72 GiB) because ZenAttention also keeps an 8-bit record of the newest frame and a few
  statistics per key; with LongLive 2.0's script, peak memory while denoising is the same for both
  (17.5 and 17.4 GiB, against 24.3 GiB with the bf16 cache). Windows of 48 and 64 frames fit in
  32 GB with ZenAttention, where the bf16 cache does not.

## Quality

### VBench

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_vbench_dark.svg">
  <img src="../assets/fig_vbench_light.svg" alt="VBench scores relative to the bf16 baseline on Self-Forcing. 946 prompts at 11 seconds: SageAttention2++ and ZenAttention within 0.03 points on subject consistency, background consistency, aesthetic and imaging quality; SageAttention3 2.7 to 5.0 points lower. 128 prompts at one minute: SageAttention2++ and ZenAttention within 0.42 points; SageAttention3 4.1 to 18.8 points lower" width="920">
</picture>

- **On all 946 VBench prompts (11 s) and on 128 MovieGen prompts at one minute, no VBench cell
  separates ZenAttention from bf16 or from SageAttention2++.** At 946 prompts every 95% interval of
  ZenAttention minus bf16 lies within ±0.09 points, and none of the 11 prompt categories (72 to 100
  prompts each) shows a difference. LightX2V's 8-bit persistent cache, measured on 128 of these
  prompts and on 32 of the one-minute prompts, cannot be separated from ZenAttention either.
- **The test can detect a 4-bit failure.** The same rule flags SageAttention3 in 10 of 21 cells at
  11 s and in 14 of 21 at one minute, by up to 5 points at 11 s and up to 19 points at one minute.
- **Under LongLive 2.0's own protocol** (VBench-Long, 60-second videos, 32 MovieGen prompts) on
  LongLive-2.0-5B, no dimension separates ZenAttention from bf16 or from 8-bit attention.
  ZenAttention is above LongLive 2.0's own cache by 0.29 [0.12, 0.48] points in subject
  consistency, 0.14 [0.02, 0.28] in background consistency and 0.07 [0.01, 0.12] in motion
  smoothness. Details in [Head to head with LongLive 2.0](results/longlive2.md).

### Latent detail

Against the bf16 baseline, per model:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_quality_dark.svg">
  <img src="../assets/fig_quality_light.svg" alt="Change of latent detail relative to bf16 on nine models. SageAttention2++ between -0.60 and +0.18 percent, ZenAttention between -0.71 and +0.02 percent, LongLive 2.0 NVFP4 KV cache -1.62 percent, SageAttention3 between -3.8 and -27.9 percent" width="920">
</picture>

ZenAttention against 8-bit attention, paired by prompt:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_gap_dark.svg">
  <img src="../assets/fig_gap_light.svg" alt="ZenAttention minus SageAttention2++ in latent detail with 95 percent intervals: Self-Forcing 946 prompts -0.08 not resolved; Self-Forcing one minute +0.62 not resolved; LongLive-1.3B -0.10 not resolved; LongLive-2.0-5B -0.69 not resolved; Causal-Forcing -0.25 resolved; CausVid -0.19 resolved; Context-Forcing -0.17 not resolved; LingBot-World -0.66 resolved; ABot-World -0.23 not resolved" width="920">
</picture>

- **8-bit attention and ZenAttention stay within about 0.7% of bf16 on every model; SageAttention3 loses
  4% to 28%** and LongLive 2.0's cache 1.6% on LongLive-2.0-5B.
- **ZenAttention keeps slightly less detail than 8-bit attention on some models.** On three of nine
  models the 95% interval excludes zero: 0.19 points less on CausVid, 0.25 on Causal-Forcing and
  0.66 on LingBot-World. On the other six, including all 946 Self-Forcing prompts (−0.08
  [−0.16, +0.01]) and 32 LongLive-1.3B prompts (−0.10 [−0.71, +0.44]), the difference is not
  resolved. Where resolved, the deficit is 20 to 60 times smaller than SageAttention3's loss on
  the same model, and VBench does not register it. On LongLive-1.3B two earlier, smaller studies
  gave −0.34 [−0.64, −0.04] (8 other prompts, two runs per kernel) and −0.19 ± 0.16 (standard
  error; 5 prompts, four bf16 runs per prompt); the 32-prompt interval contains both values.
- **ABot-World-0 5B: no shift on average, more spread.** ZenAttention's deviations from bf16
  scatter more than those of 8-bit attention: in 5 of 32 settings ZenAttention is at least 3
  points from bf16 while 8-bit attention stays within 2, and the reverse happens in none. Two of
  the five come from the same source image. With 4 source images this is not resolved.
- **One minute on Self-Forcing.** Rollouts that lose detail in the middle of the video (chunks 10
  to 14 more than 3% below bf16) occur for 14 of 128 prompts with ZenAttention, 11 with 8-bit
  attention and 11 with an unperturbed bf16 rerun; the counts cannot be separated (McNemar
  p = 0.65 against 8-bit). See [Known issues and scope](known_issues.md).

## Where it does not help

- **Short contexts.** The gain comes from reading 4-bit history. With 3 frames of context (Krea
  Realtime 14B) it is 1.09x in attention and under 1% of the rollout.
- **Models that re-rotate cached keys.** Context-Forcing re-applies the positional rotation to
  cached keys when its context shifts, so part of the cache is quantised again (about four group
  writes per chunk, 4% of the attention time). It is still 1.42x faster than 8-bit attention.
- **A failure case on Self-Forcing.** With a first chunk computed in fp32 instead of bf16, one
  prompt loses detail in most runs. Details and an optional layout that removes most drops are in
  [Known issues and scope](known_issues.md), together with the models the method does not apply to.
- **Binary limits.** Head dimension 128, batch size 1, at most 7168 queries per call and 8 cached
  chunks; GPUs with compute capability 12.0.

## Sample sizes

| Study | Model | Prompts | Video length | Runs per kernel and prompt | Baseline runs per prompt |
|---|---|---|---|---|---|
| VBench, latent detail | Self-Forcing | all 946 VBench prompts (SageAttention3 and LightX2V on a stratified 128) | 11 s (45 latent frames) | 1 | 2 (one perturbed); a third, unperturbed run on 403 prompts |
| VBench, latent detail | Self-Forcing | 128 MovieGen prompts (SageAttention3 and LightX2V on the first 32) | one minute (240 latent frames) | 1 | 3 (one perturbed, one unperturbed rerun) |
| VBench-Long | LongLive-2.0-5B | 32 MovieGen prompts (SageAttention3 on 8) | 60 s | 1 | 2 (one perturbed) |
| Latent detail | LongLive-1.3B | 32 MovieGen prompts (SageAttention3 on 8) | one minute | 1 | 3 (two perturbed) |
| Latent detail | LongLive-2.0-5B | 8 | chunks 8 to 23 | 2 to 3 | 2 to 3 |
| Latent detail | Causal-Forcing, CausVid | 32 (SageAttention3 on 8) | 5 s (native length) | 1 | 4 |
| Latent detail | Context-Forcing | 32 (SageAttention3 on 8) | one minute | 1 | 4 |
| Latent detail | LingBot-World v2 1.3B | 32 settings: 6 example images x 5 to 6 seeds | 17 to 22 chunks | 1 | 4 |
| Latent detail | ABot-World-0 5B | 32 settings: 4 images x 8 seeds | 60 chunks | 1 | 4 |
| Speed | all nine models | 1 to 32 per model, see [Speed](results/speed.md) | as in the figures | all kernels in one run | — |
