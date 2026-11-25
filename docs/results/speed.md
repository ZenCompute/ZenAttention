# Speed

Self-attention time and whole-pipeline time of ZenAttention against bf16 FlashAttention, 8-bit and
4-bit attention. One RTX 5090, compiled kernels, all kernels of one comparison in the same run.
Back to the [README](../../README.md).

## Self-attention

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_speedup_dark.svg">
  <img src="../../assets/fig_speedup_light.svg" alt="ZenAttention self-attention speed relative to SageAttention2++: 1.46x on Self-Forcing, 1.48x on Causal-Forcing, 1.42x on Context-Forcing, 1.50x on CausVid, 1.35x on LongLive-1.3B, 1.24x on LongLive-2.0-5B, 1.23x on LingBot-World v2 1.3B, 1.37x on ABot-World-0 5B" width="920">
</picture>

Self-attention time per rollout in seconds, including the 4-bit cache writes:

| Model (video) | bf16 | SageAttention3 | SageAttention2++ | ZenAttention | vs 8-bit |
|---|---|---|---|---|---|
| Self-Forcing (60 s) | 56.9 | 29.2 | 25.37 | **17.32** | 1.46x |
| Causal-Forcing (60 s) | 57.49 | 28.36 | 24.43 | **16.49** | 1.48x |
| Context-Forcing (60 s) | 57.49 | 28.32 | 24.16 | **17.04** | 1.42x |
| CausVid (5 s) | 2.43 | 1.58 | 1.25 | **0.83** | 1.50x |
| LongLive-1.3B (60 s) | 33.69 | 16.99 | 14.56 | **10.82** | 1.35x |
| LingBot-World v2 1.3B (17-22 chunks) | 15.85 | 7.34 | 6.53 | **5.32** | 1.23x |
| LongLive-2.0-5B (128 s) | 159.37 | 65.03 | 68.78 | **55.57** | 1.24x |
| ABot-World-0 5B (60 chunks) | 25.86 | 18.93 | 13.47 | **9.81** | 1.37x |

One attention call with 23,400 keys reaches 628 effective TOPS against 433 for SageAttention2++,
432 for SageAttention3 and 183 for FlashAttention2. The advantage per call grows with the cached
history, because only the 4-bit tier grows. On Self-Forcing ZenAttention is also 1.34x faster than
LightX2V's 8-bit persistent cache (attention time without cache writes).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_speed_dark.svg">
  <img src="../../assets/fig_speed_light.svg" alt="Self-attention time on Self-Forcing, LongLive-1.3B and LongLive-2.0-5B for bf16 FlashAttention, SageAttention2++, SageAttention3 and ZenAttention" width="920">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_speed_more_dark.svg">
  <img src="../../assets/fig_speed_more_light.svg" alt="Self-attention time on Causal-Forcing, Context-Forcing and CausVid" width="920">
</picture>

## Whole denoising network

Each model's own inference pipeline with only the attention swapped, median of 5 runs:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_e2e_dark.svg">
  <img src="../../assets/fig_e2e_light.svg" alt="End-to-end denoising time. Self-Forcing at one minute: bf16 98.8 s, SageAttention2++ 63.0 s, ZenAttention 52.2 s (1.21x faster than 8-bit, 1.89x faster than bf16). LongLive-1.3B at one minute: bf16 87.8 s, SageAttention2++ 69.3 s, ZenAttention 60.7 s (1.14x, 1.45x). LongLive-2.0-5B, 64 s: bf16 164.6 s, LongLive 2.0 NVFP4 KV cache 164.8 s, SageAttention2++ 119.8 s, ZenAttention 107.3 s (1.12x, 1.53x)" width="920">
</picture>

| Model (video) | bf16 | SageAttention2++ | ZenAttention | vs 8-bit | vs bf16 |
|---|---|---|---|---|---|
| Self-Forcing (60 s) | 98.8 s | 63.0 s | **52.2 s** | 1.21x | 1.89x |
| LongLive-1.3B (60 s) | 87.8 s | 69.3 s | **60.7 s** | 1.14x | 1.45x |
| LongLive-2.0-5B (64 s) | 164.6 s | 119.8 s | **107.3 s** | 1.12x | 1.53x |
| LongLive-2.0-5B with its 4-bit linear layers | 126.4 s as shipped | | **68.8 s** | | 1.84x over the release |

The gain grows with video length, from 1.10x at 4 s to 1.21x at one minute on Self-Forcing,
because the cache fills up and attention takes a larger share of the time. The write-once cache
saves time twice: the kernel is faster, and there is no bf16 window left to maintain. In profiled
Self-Forcing rollouts, 8.8 s of the gain over SageAttention2++ are kernel time and 3.4 s come from
the bf16 window that a plug-in kernel must keep.

LongLive 2.0's own NVFP4 KV cache runs as long as bf16 (164.8 s); see
[Head to head with LongLive 2.0](longlive2.md).
