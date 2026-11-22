# Speed

Self-attention time and whole-pipeline time of ZenAttention against bf16 FlashAttention, 8-bit and
4-bit attention. Back to the [README](../../README.md).

All measurements on one RTX 5090 with compiled kernels (no emulation). The first chunk of every
rollout goes through the baseline kernel; all later chunks use the kernel under test.

## Self-attention

Speed of the attention kernel against 8-bit attention, on nine streaming video and world models
(one RTX 5090, compiled kernels, each pair measured in the same run):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_speedup_dark.svg">
  <img src="../../assets/fig_speedup_light.svg" alt="ZenAttention self-attention speed relative to SageAttention2++: 1.49x on Self-Forcing, 1.48x on Causal-Forcing, 1.42x on Context-Forcing, 1.50x on CausVid, 1.35x on LongLive-1.3B, 1.24x on LongLive-2.0-5B, 1.23x on LingBot-World v2 1.3B, 1.37x on ABot-World-0 5B, 1.09x on Krea Realtime 14B" width="920">
</picture>

Self-attention time by kernel on the three main models:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_speed_dark.svg">
  <img src="../../assets/fig_speed_light.svg" alt="Self-attention time on Self-Forcing, LongLive-1.3B and LongLive-2.0-5B for bf16 FlashAttention, SageAttention2++, SageAttention3, an 8-bit persistent cache, the LongLive 2.0 NVFP4 KV cache and ZenAttention" width="920">
</picture>

## Whole denoising network

Whole denoising network with the model's own (upstream) pipeline, only the attention swapped, on
Self-Forcing, LongLive-1.3B and LongLive-2.0-5B:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_e2e_dark.svg">
  <img src="../../assets/fig_e2e_light.svg" alt="End-to-end denoising time. Self-Forcing at one minute: bf16 98.8 s, SageAttention2++ 63.0 s, ZenAttention 52.2 s (1.21x faster than 8-bit, 1.89x faster than bf16). LongLive-1.3B at one minute: bf16 87.8 s, SageAttention2++ 69.3 s, ZenAttention 60.7 s (1.14x, 1.45x). LongLive-2.0-5B, 64 s: bf16 164.6 s, LongLive 2.0 NVFP4 KV cache 164.8 s, SageAttention2++ 119.8 s, ZenAttention 107.3 s (1.12x, 1.53x)" width="920">
</picture>

The end-to-end gain over 8-bit attention grows with video length (1.10x, 1.18x, 1.21x) because the cache
fills up and attention takes a larger share of the time. Of the 10.8 s saved at one minute, about 8.8 s
come from the kernel and 2 to 3 s from replacing the pipeline's own cache handling (it copies and shifts
the whole bf16 cache when the window is full). Including VAE decoding, the gain is 1.06x, 1.10x and
1.12x over 8-bit and 1.30x, 1.45x and 1.52x over bf16. On LongLive-1.3B, whose attention takes a
smaller share of the time, the one-minute gain is 1.14x over 8-bit and 1.45x over bf16. On
LongLive-2.0-5B (64 s of video) it is 1.12x over 8-bit and 1.53x over bf16, while LongLive 2.0's own
NVFP4 KV cache runs exactly as long as bf16. These timings, and all 1.3B speed numbers in this
repository, were taken with the previous binary build; the current one accepts up to 7168 queries per
call and gives identical outputs, at about 0.5% more time per call on the 1.3B models.

## By model

### Self-Forcing (Wan 2.1 1.3B, 480x832)

- **Speed.** One-minute rollout: 17.1 s of self-attention against 25.4 s for SageAttention2++
  (1.49x) and 22.9 s for the 8-bit persistent cache (1.34x). One call with 18 frames of history:
  1.40 ms against 2.12 ms. Whole denoising network with the upstream pipeline: 52.2 s against
  63.0 s (1.21x) and 98.8 s for bf16 (1.89x).

### LongLive-1.3B (one minute)

- **Speed.** 10.8 s of self-attention per one-minute video against 14.6 s for SageAttention2++
  (1.35x) and 33.7 s for bf16. Whole denoising network with LongLive's own inference script (one
  prompt, median of 5 timed runs after a warm-up): 60.7 s against 69.3 s for SageAttention2++
  (1.14x) and 87.8 s for bf16 (1.45x). Part of the gap to SageAttention2++ is the copy of the bf16
  cache that the upstream forward makes at every call, which the integration does not need.

### LongLive-2.0-5B

See [Head to head with LongLive 2.0](longlive2.md) for the comparison with LongLive 2.0's own
NVFP4 KV cache. Against the generic kernels on this model: SageAttention2++ 68.8 s, SageAttention3
65.0 s with 10 points less detail, ZenAttention 55.6 s of self-attention for a 128-second video.
Whole denoising network with LongLive 2.0's own script and `integrations/longlive2.py` (64 s of
video): 107.3 s against 119.8 s for SageAttention2++ and 164.6 s for bf16.

### More streaming models

The models LongLive 2.0 compares against that keep a key/value cache and use softmax attention,
plus one 14B model. All are built on Wan 2.1 and run with the kernel unchanged.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_speed_more_dark.svg">
  <img src="../../assets/fig_speed_more_light.svg" alt="Self-attention time on Causal-Forcing, Context-Forcing, CausVid and Krea Realtime 14B" width="920">
</picture>

- **Krea Realtime 14B**: runs on a 32 GB card only with part of the weights swapped in from host
  memory. Its cache holds 3 frames, of which 2 are 4-bit, so there is little to gain: 1.09x in
  attention, under 1% of the rollout. One prompt, one run per kernel.

## World models

Two world models that keep a write-once cache also run with the kernel unchanged (research harness,
no glue code in this repository). Self-attention time per rollout, including the 4-bit cache writes:

| Model | Setting | bf16 (FlashAttention2) | SageAttention3 | SageAttention2++ | ZenAttention |
|---|---|---|---|---|---|
| LingBot-World v2 1.3B (Wan 2.1, 4-frame chunks, 6032 queries per call) | 32 settings (6 example images x 5-6 seeds), 17-22 chunks | 15.85 s | 7.34 s | 6.53 s | 5.32 s (1.23x vs 8-bit, 2.98x vs bf16) |
| ABot-World-0 5B (Wan 2.2, 704x1280, 1280 reference tokens) | 32 settings (4 images x 8 seeds), 60 chunks | 25.86 s | 18.93 s | 13.47 s | 9.81 s (1.37x vs 8-bit, 2.64x vs bf16) |

SageAttention2++ is ABot-World's shipped default attention. Quality on both world models is on the
[Quality](quality.md#world-models) page.

Quality on Causal-Forcing, CausVid and Context-Forcing is on the [Quality](quality.md) page. Models
the kernel does not apply to are listed in [Known issues and scope](../known_issues.md).
