# Quality

VBench scores and the change of latent detail relative to the bf16 baseline, per model, with
side-by-side clips and full videos. Back to the [README](../../README.md); all models side by side
with sample sizes: [Comparison and analysis](../comparison.md).

Measurements on an RTX 5090 with compiled kernels (no emulation); the 32-prompt runs of
Causal-Forcing, CausVid and Context-Forcing ran on an RTX PRO 6000 Blackwell. All kernels of one
comparison ran on the same GPU. The first chunk of every rollout goes through the baseline kernel;
all later chunks use the kernel under test.

## VBench

Picture quality with a standard benchmark (VBench dimensions that apply to arbitrary videos):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_vbench_dark.svg">
  <img src="../../assets/fig_vbench_light.svg" alt="VBench scores relative to the bf16 baseline for SageAttention2++, ZenAttention and SageAttention3 on Self-Forcing, all 946 VBench prompts at 11 seconds and 128 MovieGen prompts at one minute" width="920">
</picture>

Under a rule fixed before the runs, none of the 21 VBench cells (7 dimensions x whole video, first
and last third) separates ZenAttention from the baseline, from SageAttention2++ or from LightX2V's
8-bit persistent cache, on all 946 VBench prompts at 11 seconds and on 128 MovieGen prompts at one
minute. At 946 prompts every 95% interval of ZenAttention minus the baseline lies within ±0.09
points, and none of the 11 prompt categories (72 to 100 prompts each) shows a difference.
SageAttention3 differs in 10 of 21 cells at 11 seconds and in 14 of 21 at one minute. These
replace the earlier 40-prompt and 8-prompt results.

## Latent detail

Besides VBench, quality is reported as the change, in percent, of latent statistics relative to
the bf16 baseline. *Detail* is the norm of a 3-frame latent chunk minus its 3x3 box mean; a
negative value means the picture is losing fine structure. The baseline's own spread is half the
difference between two baseline runs that differ by a 0.17% perturbation; a kernel inside that
spread cannot be distinguished from the baseline. These statistics resolve smaller differences
than VBench does: every low-bit kernel, 8-bit included, shrinks detail by 0.2 to 0.3% in the
first seconds, which VBench does not register.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_quality_dark.svg">
  <img src="../../assets/fig_quality_light.svg" alt="Change of latent detail relative to the bf16 baseline on nine models for SageAttention2++, ZenAttention, SageAttention3 and, on LongLive-2.0-5B, the LongLive 2.0 NVFP4 KV cache" width="920">
</picture>

ZenAttention against 8-bit attention, paired by prompt, with 95% intervals:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_gap_dark.svg">
  <img src="../../assets/fig_gap_light.svg" alt="ZenAttention minus SageAttention2++ in latent detail with 95 percent intervals on nine models; resolved below zero on Causal-Forcing, CausVid and LingBot-World, not resolved on the other six" width="920">
</picture>

## Self-Forcing (Wan 2.1 1.3B, 480x832)

- **Quality.** VBench: no cell differs from the baseline or from 8-bit attention on all 946 VBench
  prompts at 11 seconds or on 128 MovieGen prompts at one minute. Latent detail over the whole
  video: −0.25% for ZenAttention and −0.17% for SageAttention2++ at 946 prompts (difference −0.08
  [−0.16, +0.01], not resolved); +0.02% and −0.60% at one minute, where two baseline runs differ
  by about 6 points per prompt on average. SageAttention3 loses 19% at 11 seconds and 28% at one minute.

These results are for rollouts whose first chunk comes from bf16 attention. A failure case with
another first chunk, rollouts that end with more detail than the baseline, and an optional layout
that removes most drops are described in [Known issues and scope](../known_issues.md).

## LongLive-1.3B (one minute)

LongLive keeps the first chunk permanently plus the most recent chunks. The kernel supports
this layout without changes.

![LongLive-1.3B around 30 s](../../assets/longlive_1.3b_reading.gif)

*Seconds 27 to 33. Top: bf16 baseline, SageAttention2++ (8-bit). Bottom: ZenAttention,
SageAttention3 (naive 4-bit).*

![LongLive-1.3B, second prompt](../../assets/longlive_1.3b_goldrush.gif)

- **Quality.** On 32 MovieGen prompts with one run per kernel, latent detail over the last 30
  seconds changes by −0.07% for SageAttention2++ and −0.17% for ZenAttention; the difference,
  −0.10 [−0.71, +0.44], is not resolved (two baseline runs differ by about 1 point per prompt on
  average). No prompt meets the gap criterion (ZenAttention at
  least 3 points from the baseline while SageAttention2++ stays within 2); the reverse happens on
  one prompt. Two earlier, smaller studies gave −0.34 [−0.64, −0.04] (8 other prompts, two runs
  per kernel) and −0.19 ± 0.16 (standard error; 5 prompts, four baseline runs per prompt); the
  32-prompt interval contains both values. The difference is not visible. SageAttention3 loses
  16 points (8 prompts).

Full one-minute videos: [reading on a cloud](../../assets/longlive_1.3b_reading.mp4),
[gold-rush town](../../assets/longlive_1.3b_goldrush.mp4).

## LongLive-2.0-5B

Quality against LongLive 2.0's own NVFP4 KV cache, with side-by-side clips, is in
[Head to head with LongLive 2.0](longlive2.md). SageAttention3 has 10 points less detail on this
model ([Speed](speed.md)).

## More streaming models

The models LongLive 2.0 compares against that keep a key/value cache and use softmax attention,
plus one 14B model. All are built on Wan 2.1 and run with the kernel unchanged.

Causal-Forcing, CausVid and Context-Forcing were measured on 32 prompts each, with four bf16
baseline runs per prompt as the reference and one run per kernel (SageAttention3 on 8 prompts).
Latent detail over the whole video:

- **Causal-Forcing** (native 5 seconds): −0.32% for SageAttention2++, −0.57% for ZenAttention,
  −15.6% for SageAttention3; ZenAttention minus 8-bit −0.25 [−0.51, −0.01]. One prompt of 32
  meets the gap criterion. At one minute, beyond the length it was trained for, two baseline runs
  differ by up to 20 points and nothing but SageAttention3's loss can be resolved (8 prompts).
- **CausVid** (native 5 seconds): −0.06% / −0.25% / −9.2% in the same order; ZenAttention minus
  8-bit −0.19 [−0.29, −0.08]. No prompt meets the gap criterion. In its long mode (13 overlapped
  rollouts, 59 seconds, 8 prompts) one prompt meets the gap criterion while 8-bit attention
  deviates as much on another.
- **Context-Forcing** (one minute): −0.38% / −0.56% / −13.4%; ZenAttention minus 8-bit −0.17
  [−1.32, +0.91], not resolved; the baseline's own spread is 1.7 points. Three prompts of 32 meet
  the gap criterion in the last third and one over the whole video; in the last third ZenAttention
  is outside the range of the four baseline runs on 13 of 32 prompts, 8-bit attention on 9. This model re-applies the positional rotation to cached
  keys when its context shifts, so part of the cache is re-quantised (about four group writes per
  chunk, 4% of the attention time).
- **Krea Realtime 14B**: one prompt, one run per kernel; see [Speed](speed.md).

Across all nine models, ZenAttention is 0.19 to 0.66 points of latent detail below 8-bit
attention where the 95% interval excludes zero (CausVid, Causal-Forcing, LingBot-World), and
not resolved on the other six. VBench does not register a difference of this
size.

## World models

- **LingBot-World v2 1.3B** (32 settings: 6 example images x 5-6 seeds, 4 bf16 baseline runs as the
  reference, one run per kernel): latent detail in the last third +0.75% for SageAttention2++,
  -0.41% for ZenAttention, -14.1% for SageAttention3, with a baseline spread of 2.24 points. Paired
  against 8-bit attention, ZenAttention is 1.2 +- 0.4 points lower (25 of 32 settings; over the
  whole rollout 0.66 +- 0.21), a resolved deficit in the same direction as on the Wan 2.1 video
  models; its mean distance to the bf16 baseline equals that of SageAttention2++ (1.9 vs 1.8
  points). Norm shows no difference.
- **ABot-World-0 5B** (32 settings: 4 images x 8 seeds, 4 bf16 baseline runs, one run per kernel,
  bf16 linear layers): latent detail in the last third +0.11% for SageAttention2++, +0.03% for
  ZenAttention, −3.95% for SageAttention3, baseline spread 2.18 points; paired against 8-bit
  attention −0.08 +- 0.44, no shift. ZenAttention's deviations scatter more than those of 8-bit
  attention: 5 of 32 settings meet the gap criterion and none meets the reverse one (two of the
  five on the same image). With 4 source images this is not resolved.
