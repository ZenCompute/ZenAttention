# Head to head with LongLive 2.0

ZenAttention against the NVFP4 KV cache that LongLive 2.0 ships, on LongLive-2.0-5B: attention
time, the whole model in 4 bits, quality and memory. Back to the [README](../../README.md).

![LongLive-2.0-5B around 30 s: baseline, 8-bit, ZenAttention, naive 4-bit, LongLive 2.0 NVFP4 cache](../../assets/longlive2_5b_reading.gif)

*LongLive-2.0-5B, 704x1280, seconds 28 to 34 of the rollout. Same prompt and seed; only the
self-attention kernel on cached history differs. Top: bf16 baseline, SageAttention2++ (8-bit),
ZenAttention. Bottom: SageAttention3 (4-bit without corrections), LongLive 2.0's own NVFP4 KV
cache, the baseline rerun with a small perturbation.*

LongLive 2.0's cache stores keys and values in 4 bits, then converts the whole cache back to bf16
before every attention call and runs ordinary bf16 attention. It saves memory and not time.
ZenAttention keeps the cache in 4 bits as well, computes attention on the stored 4-bit data, and
corrects the bias that 4-bit operands introduce.

All numbers use LongLive 2.0's own inference script on one RTX 5090 at 704x1280, with the same
settings for every path:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/fig_longlive2_dark.svg">
  <img src="../../assets/fig_longlive2_light.svg" alt="ZenAttention against the LongLive 2.0 NVFP4 KV cache: self-attention path 27.3 s against 84.8 s, whole model with 4-bit linear layers 68.8 s against 126.4 s with the same peak memory (11.0 against 10.9 GiB), latent detail -0.23% against -0.48%, cache size 3.23 GiB against 2.72 GiB" width="920">
</picture>

- **Attention time.** In a 64-second rollout the LongLive 2.0 cache path takes 84.8 s (bf16
  attention 78.9 s, de-quantising 3.5 s, quantising 2.4 s) against 78.7 s for plain bf16, 33.5 s
  for SageAttention2++ and 27.3 s for ZenAttention.
- **Whole denoising network, bf16 weights** (64 s of video, median of 5 runs): 164.8 s with the
  LongLive 2.0 cache, 164.6 s with bf16, 119.8 s with SageAttention2++, 107.3 s with ZenAttention.
- **The whole model in 4 bits.** LongLive 2.0 also ships 4-bit linear layers (W4A4), which run as
  native FP4 matrix products on this GPU. With those weights attention dominates the denoising
  time: 126.4 s as shipped, 68.8 s with the same weights and ZenAttention (1.84x), at the same
  peak memory (10.9 and 11.0 GiB).
- **Memory.** Both cut the bf16 cache (9.67 GiB) by about three times: 2.72 GiB for the LongLive
  2.0 cache, 3.23 GiB for ZenAttention, which also keeps an 8-bit record of the newest frame. Peak
  memory while denoising is 24.3 GiB with the bf16 cache, 17.4 GiB with the LongLive 2.0 cache and
  17.5 GiB with ZenAttention.

## Quality under LongLive 2.0's long-video protocol

VBench-Long on 32 MovieGen prompts, 60-second videos at 704x1280, bf16 weights (score x 100,
higher is better):

| | bf16 | bf16, perturbed | SageAttention2++ | LongLive 2.0 NVFP4 KV cache | ZenAttention |
|---|---|---|---|---|---|
| Subject consistency | 98.05 | 97.91 | 98.01 | 97.81 | 98.10 |
| Background consistency | 97.19 | 97.14 | 97.22 | 97.07 | 97.22 |
| Motion smoothness | 99.07 | 98.99 | 99.03 | 99.03 | 99.09 |
| Dynamic degree | 56.25 | 56.04 | 50.62 | 55.42 | 52.19 |
| Aesthetic quality | 58.67 | 59.13 | 58.06 | 58.35 | 59.16 |
| Imaging quality | 68.14 | 68.32 | 67.98 | 68.46 | 68.52 |

No dimension separates ZenAttention from bf16 attention or from SageAttention2++; SageAttention3
(8 prompts) is lower in subject consistency, background consistency and imaging quality. In 95%
bootstrap intervals over prompts, every difference between ZenAttention and bf16 includes zero,
the LongLive 2.0 cache is 0.24 [0.06, 0.45] points below bf16 in subject consistency, and
ZenAttention is above the LongLive 2.0 cache by 0.29 [0.12, 0.48] in subject consistency, 0.14
[0.02, 0.28] in background consistency and 0.07 [0.01, 0.12] in motion smoothness. Dynamic degree
is the share of 2-second clips classified as dynamic; its paired standard error is about 3 points
on 32 prompts.

Latent detail on the same 32 prompts: −0.23% for ZenAttention, +0.16% for SageAttention2++ and
−0.48% for the LongLive 2.0 cache, all within the baseline's own spread; SageAttention3 loses
9.4% (8 prompts).

![LongLive-2.0-5B, second prompt](../../assets/longlive2_5b_goldrush.gif)

Full videos (first 64 s): [reading on a cloud](../../assets/longlive2_5b_reading.mp4),
[gold-rush town](../../assets/longlive2_5b_goldrush.mp4).
