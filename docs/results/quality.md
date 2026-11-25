# Quality

VBench scores, latent detail across all eight models, side-by-side clips, and full 1-minute comparison videos. Every kernel uses the same prompt and seed, with the first chunk computed in bf16 so all runs start identically. Back to the [README](../../README.md).

## VBench (Self-Forcing)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_vbench_dark.svg">
  <img src="../../assets/fig_vbench_light.svg" alt="VBench scores relative to the bf16 baseline for SageAttention2++, ZenAttention and SageAttention3 on Self-Forcing, all 946 VBench prompts at 11 seconds and 128 MovieGen prompts at one minute" width="920">
</picture>

Cells of 21 (7 dimensions × whole video, first third, last third) flagged against bf16 on Self-Forcing, together with the largest whole-video difference (in VBench points):

| Method | 11 s (946 prompts): flagged | 11 s: max \|Δ\| | 60 s (128 prompts): flagged | 60 s: max \|Δ\| |
|---|---:|---:|---:|---:|
| SageAttention2++ | 0/21 | 0.02 | 0/21 | 0.42 |
| SageAttention3 *(128 / 32 prompts)* | 10/21 | 5.0 | 14/21 | 18.8 |
| **ZenAttention** | **0/21** | **0.03** | **0/21** | **0.15** |

At 946 prompts, every 95% bootstrap interval for `ZenAttention − bf16` falls within **±0.09 points**. For LongLive-2.0-5B VBench-Long results, see [Head-to-head with LongLive 2.0](longlive2.md).

## Latent detail

*Latent detail* measures the relative change (%) in high-frequency spatial norm (`||x - box_3x3(x)||`) against the bf16 baseline; negative values indicate blurring/loss of fine detail. This metric resolves finer differences than VBench.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_quality_dark.svg">
  <img src="../../assets/fig_quality_light.svg" alt="Change of latent detail relative to the bf16 baseline on eight models for SageAttention2++, ZenAttention, SageAttention3 and, on LongLive-2.0-5B, the LongLive 2.0 NVFP4 KV cache" width="920">
</picture>

| Model | Prompts | SageAttention2++ | SageAttention3 | **ZenAttention** | ZenAttention − 8-bit [95% CI] |
|---|---:|---:|---:|---:|---|
| Self-Forcing (11 s) | 946 | −0.17 | −19.2 | **−0.25** | −0.08 [−0.16, +0.01] |
| Self-Forcing (60 s) | 128 | −0.60 | −27.9 | **+0.02** | +0.62 [−1.33, +2.34] |
| Causal-Forcing | 32 | −0.32 | −15.6 | **−0.57** | **−0.25** [−0.51, −0.01] |
| CausVid | 32 | −0.06 | −9.2 | **−0.25** | **−0.19** [−0.29, −0.08] |
| Context-Forcing | 32 | −0.38 | −13.4 | **−0.56** | −0.17 [−1.32, +0.91] |
| LongLive-1.3B | 32 | −0.07 | −16.4 | **−0.17** | −0.10 [−0.71, +0.44] |
| LongLive-2.0-5B | 32 | +0.16 | −9.4 | **−0.23** | −0.39 [−1.54, +0.73] |
| LingBot-World v2 1.3B | 32 | +0.18 | −13.3 | **−0.48** | **−0.66** [−1.09, −0.23] |
| ABot-World-0 5B | 32 | −0.04 | −3.8 | **−0.27** | −0.23 [−0.68, +0.22] |

*Change vs. bf16 over the full video (%). Bold differences indicate 95% confidence intervals excluding zero. SageAttention3 is evaluated on 128/32 prompts on Self-Forcing and 8 prompts on Causal-Forcing, CausVid, Context-Forcing, and both LongLive models.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_gap_dark.svg">
  <img src="../../assets/fig_gap_light.svg" alt="ZenAttention minus SageAttention2++ in latent detail with 95 percent intervals on eight models; the interval excludes zero on Causal-Forcing, CausVid and LingBot-World" width="920">
</picture>

ZenAttention stays within **0.7%** of bf16 across every model (matching 8-bit attention), whereas SageAttention3 loses **4–28%** and visibly degrades the video.

## Side-by-side videos

LongLive-1.3B (60 s). Top: bf16 baseline, SageAttention2++ (8-bit). Bottom: ZenAttention, SageAttention3 (uncorrected 4-bit).

![LongLive-1.3B around 30 s](../../assets/longlive_1.3b_reading.gif)

![LongLive-1.3B, second prompt](../../assets/longlive_1.3b_goldrush.gif)

Full 1-minute comparison videos: [reading on a cloud](../../assets/longlive_1.3b_reading.mp4) · [gold-rush town](../../assets/longlive_1.3b_goldrush.mp4). For LongLive-2.0-5B clips, see [Head-to-head with LongLive 2.0](longlive2.md).
