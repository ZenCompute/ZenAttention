# Quality

VBench scores and the change of latent detail relative to the bf16 baseline, per model, with
side-by-side clips and full videos. Every kernel generates the same prompt with the same seed; the
first chunk of every rollout goes through the baseline kernel. Back to the
[README](../../README.md).

## VBench

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_vbench_dark.svg">
  <img src="../../assets/fig_vbench_light.svg" alt="VBench scores relative to the bf16 baseline for SageAttention2++, ZenAttention and SageAttention3 on Self-Forcing, all 946 VBench prompts at 11 seconds and 128 MovieGen prompts at one minute" width="920">
</picture>

Cells of 21 (7 dimensions x whole video, first and last third) flagged against bf16 on
Self-Forcing, and the largest whole-video difference from bf16 in VBench points:

| | 11 s, 946 prompts | | one minute, 128 prompts | |
|---|---|---|---|---|
| | flagged | max difference | flagged | max difference |
| SageAttention2++ | 0 of 21 | 0.02 | 0 of 21 | 0.42 |
| SageAttention3 (128 and 32 prompts) | 10 of 21 | 5.0 | 14 of 21 | 18.8 |
| **ZenAttention** | **0 of 21** | **0.03** | **0 of 21** | **0.15** |

At 946 prompts every 95% interval of ZenAttention minus bf16 lies within ±0.09 points. VBench-Long
on LongLive-2.0-5B is in [Head to head with LongLive 2.0](longlive2.md).

## Latent detail

*Detail* is the norm of a latent chunk minus its 3x3 box mean, as a change in percent against the
bf16 baseline; a negative value means the picture is losing fine structure. It resolves smaller
differences than VBench does.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_quality_dark.svg">
  <img src="../../assets/fig_quality_light.svg" alt="Change of latent detail relative to the bf16 baseline on eight models for SageAttention2++, ZenAttention, SageAttention3 and, on LongLive-2.0-5B, the LongLive 2.0 NVFP4 KV cache" width="920">
</picture>

| Model | Prompts | SageAttention2++ | SageAttention3 | ZenAttention | ZenAttention minus 8-bit [95% interval] |
|---|---|---|---|---|---|
| Self-Forcing, 11 s | 946 | −0.17 | −19.2 | −0.25 | −0.08 [−0.16, +0.01] |
| Self-Forcing, one minute | 128 | −0.60 | −27.9 | +0.02 | +0.62 [−1.33, +2.34] |
| Causal-Forcing | 32 | −0.32 | −15.6 | −0.57 | **−0.25** [−0.51, −0.01] |
| CausVid | 32 | −0.06 | −9.2 | −0.25 | **−0.19** [−0.29, −0.08] |
| Context-Forcing | 32 | −0.38 | −13.4 | −0.56 | −0.17 [−1.32, +0.91] |
| LongLive-1.3B | 32 | −0.07 | −16.4 | −0.17 | −0.10 [−0.71, +0.44] |
| LongLive-2.0-5B | 32 | +0.16 | −9.4 | −0.23 | −0.39 [−1.54, +0.73] |
| LingBot-World v2 1.3B | 32 | +0.18 | −13.3 | −0.48 | **−0.66** [−1.09, −0.23] |
| ABot-World-0 5B | 32 | −0.04 | −3.8 | −0.27 | −0.23 [−0.68, +0.22] |

Change against bf16 over the whole video, in percent; bold: the interval excludes zero.
SageAttention3 is evaluated on 128 and 32 prompts (Self-Forcing) and on 8 prompts (Causal-Forcing,
CausVid, Context-Forcing and both LongLive models).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_gap_dark.svg">
  <img src="../../assets/fig_gap_light.svg" alt="ZenAttention minus SageAttention2++ in latent detail with 95 percent intervals on eight models; the interval excludes zero on Causal-Forcing, CausVid and LingBot-World" width="920">
</picture>

ZenAttention stays within 0.7% of bf16 on every model, as 8-bit attention does, while
SageAttention3 loses 4% to 28% and visibly degrades the scene.

## Side by side

LongLive-1.3B, one minute. Top: bf16 baseline, SageAttention2++ (8-bit). Bottom: ZenAttention,
SageAttention3 (4-bit without corrections).

![LongLive-1.3B around 30 s](../../assets/longlive_1.3b_reading.gif)

![LongLive-1.3B, second prompt](../../assets/longlive_1.3b_goldrush.gif)

Full one-minute videos: [reading on a cloud](../../assets/longlive_1.3b_reading.mp4),
[gold-rush town](../../assets/longlive_1.3b_goldrush.mp4). LongLive-2.0-5B clips are in
[Head to head with LongLive 2.0](longlive2.md).
