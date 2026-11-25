# Memory

KV-cache footprint and peak denoising VRAM of ZenAttention compared with bf16, a persistent 8-bit cache, and LongLive 2.0's NVFP4 KV cache. Back to the [README](../../README.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_memory_dark.svg">
  <img src="../../assets/fig_memory_light.svg" alt="KV-cache size on Self-Forcing and LongLive-2.0-5B, and peak GPU memory while denoising on Self-Forcing, LongLive-1.3B and LongLive-2.0-5B" width="920">
</picture>

## KV-cache size

ZenAttention's write-once records take **33–35%** of bf16 cache bytes and **69%** of a persistent 8-bit cache (177 vs. 258 vs. 512 bytes per key and head on Self-Forcing):

| Model | bf16 | 8-bit persistent cache | LongLive 2.0 NVFP4 cache | **ZenAttention** |
|---|---:|---:|---:|---:|
| Self-Forcing (21-frame window) | 5.62 GiB | 2.83 GiB | — | **1.94 GiB** |
| LongLive-2.0-5B (32-frame window) | 9.67 GiB | — | 2.72 GiB | **3.23 GiB** |

ZenAttention's cache is slightly larger than LongLive 2.0's raw NVFP4 storage because it also retains the 8-bit record of the newest cached frame and compact per-key correction statistics.

## Peak denoising VRAM

Because ZenAttention never reads a bf16 KV cache, calling `install(pipeline.generator.model, pipeline)` avoids allocating it altogether. Peak PyTorch GPU memory in each model's official inference script:

| Model (video length) | bf16 | SageAttention2++ | **ZenAttention** |
|---|---:|---:|---:|
| Self-Forcing (60 s) | 10.7 GiB | 10.7 GiB | **7.7 GiB** |
| LongLive-1.3B (60 s) | 18.6 GiB | 18.7 GiB | **16.4 GiB** |
| LongLive-2.0-5B (64 s, bf16 weights) | 24.3 GiB | 24.6 GiB | **17.5 GiB** |

On LongLive-2.0-5B, this matches the peak memory of LongLive 2.0's built-in NVFP4 cache (17.4 GiB) while delivering real speedups. With LongLive 2.0's W4A4 linear layers, both peak at ~**11.0 GiB** (vs. 18.1 GiB for SageAttention2++), and ZenAttention runs **1.84×** faster.
