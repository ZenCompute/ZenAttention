# Speed

Self-attention latency and full denoising network runtime of ZenAttention vs. bf16 FlashAttention-2, 8-bit SageAttention2++, and 4-bit SageAttention3. All measurements use compiled kernels on a single NVIDIA RTX 5090. Back to the [README](../../README.md).

## Self-attention latency

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_speedup_dark.svg">
  <img src="../../assets/fig_speedup_light.svg" alt="ZenAttention self-attention speedup relative to SageAttention2++: 1.46x on Self-Forcing, 1.48x on Causal-Forcing, 1.42x on Context-Forcing, 1.50x on CausVid, 1.35x on LongLive-1.3B, 1.24x on LongLive-2.0-5B, 1.23x on LingBot-World v2 1.3B, 1.37x on ABot-World-0 5B" width="920">
</picture>

Total self-attention time per rollout in seconds (including ZenAttention's 4-bit cache writes):

| Model (rollout) | bf16 | SageAttention3 | SageAttention2++ | **ZenAttention** | vs. 8-bit |
|---|---:|---:|---:|---:|---:|
| Self-Forcing (60 s) | 56.9 | 29.2 | 25.37 | **17.32** | 1.46× |
| Causal-Forcing (60 s) | 57.49 | 28.36 | 24.43 | **16.49** | 1.48× |
| Context-Forcing (60 s) | 57.49 | 28.32 | 24.16 | **17.04** | 1.42× |
| CausVid (5 s) | 2.43 | 1.58 | 1.25 | **0.83** | 1.50× |
| LongLive-1.3B (60 s) | 33.69 | 16.99 | 14.56 | **10.82** | 1.35× |
| LingBot-World v2 1.3B (17–22 chunks) | 15.85 | 7.34 | 6.53 | **5.32** | 1.23× |
| LongLive-2.0-5B (128 s) | 159.37 | 65.03 | 68.78 | **55.57** | 1.24× |
| ABot-World-0 5B (60 chunks) | 25.86 | 18.93 | 13.47 | **9.81** | 1.37× |

A single attention call with 4,680 queries and 23,400 keys reaches **628 effective TOPS**, vs. 433 for SageAttention2++ (**1.45×**), 432 for SageAttention3, and 183 for FlashAttention-2 (**3.4×**); at 32,760 keys it reaches **637 TOPS** (**1.48×**). Speedup grows with cached history because only the 4-bit tier expands. On Self-Forcing, ZenAttention is also **1.34×** faster than LightX2V's persistent 8-bit cache in attention time (excluding cache writes).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_speed_dark.svg">
  <img src="../../assets/fig_speed_light.svg" alt="Self-attention time on Self-Forcing, LongLive-1.3B and LongLive-2.0-5B for bf16 FlashAttention-2, SageAttention2++, SageAttention3 and ZenAttention" width="920">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_speed_more_dark.svg">
  <img src="../../assets/fig_speed_more_light.svg" alt="Self-attention time on Causal-Forcing, Context-Forcing and CausVid" width="920">
</picture>

## Full denoising network

Measured in each model's official inference pipeline with only self-attention swapped (median of 5 runs):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_e2e_dark.svg">
  <img src="../../assets/fig_e2e_light.svg" alt="End-to-end denoising time. Self-Forcing at one minute: bf16 98.8 s, SageAttention2++ 63.0 s, ZenAttention 52.2 s (1.21x faster than 8-bit, 1.89x faster than bf16). LongLive-1.3B at one minute: bf16 87.8 s, SageAttention2++ 69.3 s, ZenAttention 60.7 s (1.14x, 1.45x). LongLive-2.0-5B, 64 s: bf16 164.6 s, LongLive 2.0 NVFP4 KV cache 164.8 s, SageAttention2++ 119.8 s, ZenAttention 107.3 s (1.12x, 1.53x)" width="920">
</picture>

| Model (rollout) | bf16 | SageAttention2++ | **ZenAttention** | vs. 8-bit | vs. bf16 |
|---|---:|---:|---:|---:|---:|
| Self-Forcing (60 s) | 98.8 s | 63.0 s | **52.2 s** | 1.21× | 1.89× |
| LongLive-1.3B (60 s) | 87.8 s | 69.3 s | **60.7 s** | 1.14× | 1.45× |
| LongLive-2.0-5B (64 s, bf16 weights) | 164.6 s | 119.8 s | **107.3 s** | 1.12× | 1.53× |
| LongLive-2.0-5B (64 s, W4A4 linear) | 126.4 s *(4-bit release)* | — | **68.8 s** | 1.18× *(70.2 vs. 82.6 s)* | **1.84×** *(vs. release)* |

End-to-end gains grow with video length (e.g., 1.10× at 4 s → 1.21× at 60 s on Self-Forcing) as the KV cache fills. The write-once design saves time twice: the FP4 kernel runs faster, and the pipeline no longer maintains a sliding bf16 window (on Self-Forcing, 8.8 s saved in kernel time and 3.4 s from eliminating bf16 window maintenance).

LongLive 2.0's built-in NVFP4 KV cache takes 164.8 s (matching plain bf16); see [Head-to-head with LongLive 2.0](longlive2.md).
