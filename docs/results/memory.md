# Memory

Key/value-cache size and peak GPU memory of ZenAttention against the bf16 cache, an 8-bit
persistent cache and LongLive 2.0's NVFP4 KV cache. Back to the [README](../../README.md).

All measurements on one RTX 5090 with compiled kernels (no emulation). The first chunk of every
rollout goes through the baseline kernel; all later chunks use the kernel under test.

Cache size and peak GPU memory:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_memory_dark.svg">
  <img src="../../assets/fig_memory_light.svg" alt="KV-cache size on Self-Forcing and LongLive-2.0-5B, and measured peak GPU memory on LongLive-2.0-5B" width="920">
</picture>

## Self-Forcing (Wan 2.1 1.3B, 480x832)

- **Cache size.** 5.62 GiB (bf16), 2.83 GiB (8-bit persistent cache), 1.94 GiB (ZenAttention).
- **Peak memory, whole pipeline.** With `install(pipeline.generator.model, pipeline)` the upstream
  pipeline does not allocate its bf16 key/value cache, which the kernel does not read. Peak device
  memory (nvidia-smi) at 18 / 45 / 240 latent frames, VAE decoding at 18 and 45: 14.00 / 16.29 /
  8.96 GiB against 17.02 / 19.32 / 11.98 for bf16 and 17.03 / 19.35 / 12.14 for SageAttention2++,
  about 3 GiB less. Through PyTorch: 9.70 / 9.97 / 7.67 GiB against 12.71 / 12.97 / 10.67 for both.

## LongLive-1.3B (one minute)

- **Peak memory.** With `install(pipeline.generator.model, pipeline)`, peak memory allocated through
  PyTorch during denoising is 16.40 GiB against 18.63 GiB for bf16 and 18.71 GiB for
  SageAttention2++, and 20.14 GiB against 21.54 GiB including VAE decoding. The upstream script
  decodes all 957 frames at once, which does not fit in 32 GB for any kernel at one minute; these
  runs decode frame by frame (pixels bit-identical to the upstream decode on 24 frames).

## LongLive-2.0-5B

Cache size, peak memory with bf16 and with 4-bit (W4A4) weights, and the larger windows that fit in
32 GB are in the *Memory* and *The whole model in 4 bits* items of
[Head to head with LongLive 2.0](longlive2.md).
