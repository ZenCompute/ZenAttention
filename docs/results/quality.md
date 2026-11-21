# Quality

VBench scores and the change of latent detail relative to the bf16 baseline, per model, with
side-by-side clips and full videos. Back to the [README](../../README.md).

All measurements on one RTX 5090 with compiled kernels (no emulation). The first chunk of every
rollout goes through the baseline kernel; all later chunks use the kernel under test.

## VBench

Picture quality with a standard benchmark (VBench dimensions that apply to arbitrary videos):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_vbench_dark.svg">
  <img src="../../assets/fig_vbench_light.svg" alt="VBench scores relative to the bf16 baseline for SageAttention2++, ZenAttention and SageAttention3 on Self-Forcing, 40 prompts at 11 seconds and 8 prompts at one minute" width="920">
</picture>

Under a rule fixed before the runs, none of the 21 VBench cells (7 dimensions x whole video, first
and last third) separates ZenAttention from the baseline, from SageAttention2++ or from LightX2V's
8-bit persistent cache on 40 prompts at 11 seconds; SageAttention3 differs in 10 of 21. At one
minute (8 prompts) the only cell that separates ZenAttention from the baseline is imaging quality,
2.1 points higher; SageAttention3 differs in 13 of 21.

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
  <img src="../../assets/fig_quality_light.svg" alt="Change of latent detail relative to the bf16 baseline on LongLive-1.3B, CausVid and LongLive-2.0-5B" width="920">
</picture>

## Self-Forcing (Wan 2.1 1.3B, 480x832)

- **Quality.** VBench: no dimension differs from the baseline or from 8-bit attention on 40
  prompts at 11 seconds. At one minute (8 prompts) the only dimension that differs is imaging
  quality, 2.1 points above the baseline. Latent statistics:
  on 8 held-out prompts at 45 latent frames no prompt shows a detail gap to 8-bit attention under
  a criterion fixed before the runs (ZenAttention at least 3 points from the baseline while
  SageAttention2++ stays within 2). SageAttention3 loses 11% to 31% of detail in the first 30
  seconds.

These results are for rollouts whose first chunk comes from bf16 attention. A failure case with
another first chunk, rollouts that end with more detail than the baseline, and an optional layout
that removes most drops are described in [Known issues and scope](../known_issues.md).

## LongLive-1.3B (one minute, 8 held-out prompts, 2 runs per kernel)

LongLive keeps the first chunk permanently plus the most recent chunks. The kernel supports
this layout without changes.

![LongLive-1.3B around 30 s](../../assets/longlive_1.3b_reading.gif)

*Seconds 27 to 33. Top: bf16 baseline, SageAttention2++ (8-bit). Bottom: ZenAttention,
SageAttention3 (naive 4-bit).*

![LongLive-1.3B, second prompt](../../assets/longlive_1.3b_goldrush.gif)

- **Quality.** No prompt meets the gap criterion; the largest deviation is 1.8 points.
  ZenAttention is nevertheless about 0.3 points below 8-bit attention in detail, consistently
  enough to be resolved on this model, whose baseline is very stable. The difference is not
  visible. SageAttention3 loses 15 points.

Full one-minute videos: [reading on a cloud](../../assets/longlive_1.3b_reading.mp4),
[gold-rush town](../../assets/longlive_1.3b_goldrush.mp4).

## LongLive-2.0-5B

Quality against LongLive 2.0's own NVFP4 KV cache, with side-by-side clips, is in
[Head to head with LongLive 2.0](longlive2.md). SageAttention3 has 10 points less detail on this
model ([Speed](speed.md)).

## More streaming models

The models LongLive 2.0 compares against that keep a key/value cache and use softmax attention,
plus one 14B model. All are built on Wan 2.1 and run with the kernel unchanged.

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
- **Krea Realtime 14B**: one prompt, one run per kernel; see [Speed](speed.md).

Across the models whose baseline is stable enough to resolve it (LongLive-1.3B, Causal-Forcing,
CausVid), ZenAttention sits 0.3 to 0.5 points of latent detail below 8-bit attention. VBench does
not register a difference of this size.

## World models

- **LingBot-World v2 1.3B** (32 settings: 6 example images x 5-6 seeds, 4 bf16 baseline runs as the
  reference, one run per kernel): latent detail in the last third +0.75% for SageAttention2++,
  -0.41% for ZenAttention, -14.1% for SageAttention3, with a baseline spread of 2.24 points. Paired
  against 8-bit attention, ZenAttention is 1.2 +- 0.4 points lower (25 of 32 settings), a resolved
  deficit in the same direction as on the Wan 2.1 video models; its mean distance to the bf16
  baseline equals that of SageAttention2++ (1.9 vs 1.8 points). Norm shows no difference.
- **ABot-World-0 5B**: quality run in progress.
