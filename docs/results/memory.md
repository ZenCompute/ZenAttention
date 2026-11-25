# Memory

Key/value-cache size and peak GPU memory of ZenAttention against the bf16 cache, an 8-bit
persistent cache and LongLive 2.0's NVFP4 KV cache. Back to the [README](../../README.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_memory_dark.svg">
  <img src="../../assets/fig_memory_light.svg" alt="KV-cache size on Self-Forcing and LongLive-2.0-5B, and peak GPU memory while denoising on Self-Forcing, LongLive-1.3B and LongLive-2.0-5B" width="920">
</picture>

## Cache size

The records take 33% to 35% of the bytes of a bf16 cache and 69% of an 8-bit cache: 177, 258 and
512 bytes per key and head on Self-Forcing.

| Model | bf16 | 8-bit persistent cache | LongLive 2.0 NVFP4 KV cache | ZenAttention |
|---|---|---|---|---|
| Self-Forcing, 21-frame window | 5.62 GiB | 2.83 GiB | | **1.94 GiB** |
| LongLive-2.0-5B, 32-frame window | 9.67 GiB | | 2.72 GiB | **3.23 GiB** |

ZenAttention's records are slightly larger than LongLive 2.0's cache because they also hold an
8-bit record of the newest frame and the statistics for the corrections.

## Peak GPU memory while denoising

The kernel does not read a bf16 cache, so with `install(pipeline.generator.model, pipeline)` none
is allocated. Memory allocated through PyTorch, each model's own inference script:

| Model (video) | bf16 | SageAttention2++ | ZenAttention |
|---|---|---|---|
| Self-Forcing (60 s) | 10.7 GiB | 10.7 GiB | **7.7 GiB** |
| LongLive-1.3B (60 s) | 18.6 GiB | 18.7 GiB | **16.4 GiB** |
| LongLive-2.0-5B (64 s) | 24.3 GiB | 24.6 GiB | **17.5 GiB** |

On LongLive-2.0-5B this matches the peak of LongLive 2.0's own NVFP4 cache (17.4 GiB), which
brings no speed-up. With LongLive 2.0's 4-bit linear layers both peak at 11 GiB.
