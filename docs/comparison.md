# Comparison and analysis

Speed, memory, and quality of ZenAttention across eight streaming video and world models on one page. For per-model breakdowns, side-by-side clips, and full videos, see [Speed](results/speed.md), [Memory](results/memory.md), [Quality](results/quality.md), and [Head-to-head with LongLive 2.0](results/longlive2.md). Back to the [README](../README.md).

## Methods compared

| Kernel | Arithmetic | KV cache |
|---|---|---|
| FlashAttention-2 | bf16 | bf16 |
| SageAttention2++ | 8-bit (INT8 `QK`, FP8 `PV`) | bf16, requantized at every call |
| LightX2V persistent cache | 8-bit | 8-bit, written once |
| SageAttention3 | 4-bit (NVFP4) | bf16, requantized at every call |
| LongLive 2.0 NVFP4 KV cache | bf16 | NVFP4, dequantized to bf16 at every call |
| **ZenAttention** | 4-bit for older frames; 8-bit for newest frame & current chunk | NVFP4 records, written once |

### Evaluation protocol

- **Hardware & timing:** Single NVIDIA RTX 5090, compiled kernels, all kernels in a comparison timed under the same configuration. The first chunk of every quality rollout uses bf16 attention so all runs start identically.
- **Paired quality:** Every kernel generates the same prompt and seed. Baseline spread is measured by rerunning bf16 with an independent 0.17% relative perturbation on every attention output.
- **VBench flagging:** A cell (out of 21 = 7 dimensions × whole video, first third, last third) is flagged when its mean paired difference from bf16 exceeds 3× the noise floor and at least 7/8 of prompts agree in sign.
- **Latent detail:** Relative change (%) in high-frequency spatial norm (`||x - box_3x3(x)||`) compared to the bf16 baseline. Negative values indicate blurring/loss of fine detail; this resolves much smaller differences than VBench.

## Summary across eight models

| Model | Self-attention vs. 8-bit | Self-attention vs. bf16 | Full denoising vs. 8-bit / bf16 | Latent detail vs. bf16 (8-bit / ZenAttention / SageAttention3) |
|---|---|---|---|---|
| Self-Forcing 1.3B | 1.46× | 3.3× | 1.21× / 1.89× (60 s) | −0.17% / −0.25% / −19.2% (946 prompts, 11 s) |
| Causal-Forcing 1.3B | 1.48× | 3.5× | — | −0.32% / −0.57% / −15.6% |
| Context-Forcing 1.3B | 1.42× | 3.4× | — | −0.38% / −0.56% / −13.4% |
| CausVid 1.3B | 1.50× | 2.9× | — | −0.06% / −0.25% / −9.2% |
| LongLive-1.3B | 1.35× | 3.1× | 1.14× / 1.45× (60 s) | −0.07% / −0.17% / −16.4% |
| LingBot-World v2 1.3B | 1.23× | 3.0× | — | +0.18% / −0.48% / −13.3% |
| LongLive-2.0-5B | 1.24× | 2.9× | 1.12× / 1.53× (64 s); **1.84×** vs. 4-bit release (W4A4) | +0.16% / −0.23% / −9.4% |
| ABot-World-0 5B | 1.37× | 2.6× | — | −0.04% / −0.27% / −3.8% |

Self-attention times include 4-bit cache writes. Full denoising times are measured in each model's official inference script for the three models with drop-in integrations in this repository. Latent detail reports the mean over 32 prompts/settings per model unless noted (SageAttention3 uses 128 prompts on Self-Forcing 11 s and 8 prompts on Causal-Forcing, CausVid, Context-Forcing, and both LongLive models).

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_speedup_dark.svg">
  <img src="../assets/fig_speedup_light.svg" alt="ZenAttention self-attention speedup relative to SageAttention2++: Self-Forcing 1.46x, Causal-Forcing 1.48x, Context-Forcing 1.42x, CausVid 1.50x, LongLive-1.3B 1.35x, LongLive-2.0-5B 1.24x, LingBot-World v2 1.3B 1.23x, ABot-World-0 5B 1.37x" width="920">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_e2e_dark.svg">
  <img src="../assets/fig_e2e_light.svg" alt="End-to-end denoising time. Self-Forcing at one minute: bf16 98.8 s, SageAttention2++ 63.0 s, ZenAttention 52.2 s. LongLive-1.3B at one minute: bf16 87.8 s, SageAttention2++ 69.3 s, ZenAttention 60.7 s. LongLive-2.0-5B, 64 s: bf16 164.6 s, LongLive 2.0 NVFP4 KV cache 164.8 s, SageAttention2++ 119.8 s, ZenAttention 107.3 s" width="920">
</picture>

- **1.23–1.50× faster than 8-bit attention and 2.6–3.5× faster than bf16 across all eight models.** SageAttention2++ maintains a bf16 cache and requantizes the full window at every call; ZenAttention reads stored 4-bit records directly and quantizes only incoming queries.
- **1.12–1.21× faster end-to-end denoising over 8-bit (1.45–1.89× over bf16).** On Self-Forcing, the end-to-end speedup grows with video length (1.10× at 4 s → 1.21× at 60 s) as the cache fills and attention takes a larger share of runtime.
- **A 4-bit cache alone does not accelerate attention.** LongLive 2.0's NVFP4 cache dequantizes back to bf16 before every call, leaving denoising time identical to bf16 (164.8 s vs. 164.6 s for 64 s of video), whereas ZenAttention completes in 107.3 s. With LongLive 2.0's W4A4 linear layers, ZenAttention denoises in **68.8 s** vs. **126.4 s** for the official 4-bit release (**1.84×**; **1.18×** over SageAttention2++ at 82.6 s).

## Memory

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_memory_dark.svg">
  <img src="../assets/fig_memory_light.svg" alt="KV-cache size on Self-Forcing (bf16 5.62 GiB, 8-bit persistent cache 2.83 GiB, ZenAttention 1.94 GiB) and LongLive-2.0-5B (bf16 9.67 GiB, LongLive 2.0 NVFP4 KV cache 2.72 GiB, ZenAttention 3.23 GiB), and peak GPU memory while denoising on Self-Forcing (10.7 against 7.7 GiB), LongLive-1.3B (18.6 against 16.4 GiB) and LongLive-2.0-5B (24.3 against 17.5 GiB)" width="920">
</picture>

- **One-third the KV-cache footprint:** 1.94 GiB vs. 5.62 GiB (bf16) and 2.83 GiB (8-bit persistent cache) on Self-Forcing; 3.23 GiB vs. 9.67 GiB on LongLive-2.0-5B.
- **Lower peak VRAM:** Because ZenAttention never reads a bf16 cache, none is allocated. Peak denoising memory drops from 10.7 to **7.7 GiB** on Self-Forcing, 18.6 to **16.4 GiB** on LongLive-1.3B, and 24.3 to **17.5 GiB** on LongLive-2.0-5B (whereas plug-in SageAttention2++ keeps the full bf16 cache).

## Quality

### VBench

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_vbench_dark.svg">
  <img src="../assets/fig_vbench_light.svg" alt="VBench scores relative to the bf16 baseline on Self-Forcing. 946 prompts at 11 seconds: SageAttention2++ and ZenAttention within 0.03 points on subject consistency, background consistency, aesthetic and imaging quality; SageAttention3 2.7 to 5.0 points lower. 128 prompts at one minute: SageAttention2++ and ZenAttention within 0.42 points; SageAttention3 4.1 to 18.8 points lower" width="920">
</picture>

- **No degradation on VBench:** Across all 946 VBench prompts (11 s) and 128 MovieGen prompts (60 s), 0/21 cells separate ZenAttention from bf16 or SageAttention2++. At 946 prompts, every 95% bootstrap interval for `ZenAttention − bf16` falls within **±0.09 points**.
- **Sensitivity check:** The same test flags SageAttention3 in **10/21** cells at 11 s and **14/21** at 60 s (drops of up to 5 and 19 points).
- **LongLive-2.0-5B (VBench-Long):** On 32 one-minute MovieGen prompts, no dimension separates ZenAttention from bf16 or SageAttention2++, and ZenAttention outperforms LongLive 2.0's built-in NVFP4 cache by +0.29 points in subject consistency and +0.14 points in background consistency. See [Head-to-head with LongLive 2.0](results/longlive2.md).

### Latent detail

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_quality_dark.svg">
  <img src="../assets/fig_quality_light.svg" alt="Change of latent detail relative to bf16 on eight models. SageAttention2++ between -0.60 and +0.18 percent, ZenAttention between -0.57 and +0.02 percent, LongLive 2.0 NVFP4 KV cache -0.48 percent on LongLive-2.0-5B, SageAttention3 between -3.8 and -27.9 percent" width="920">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig_gap_dark.svg">
  <img src="../assets/fig_gap_light.svg" alt="ZenAttention minus SageAttention2++ in latent detail with 95 percent intervals: Self-Forcing 946 prompts -0.08; Self-Forcing one minute +0.62; LongLive-1.3B -0.10; LongLive-2.0-5B -0.39; Causal-Forcing -0.25; CausVid -0.19; Context-Forcing -0.17; LingBot-World -0.66; ABot-World -0.23. The interval excludes zero on Causal-Forcing, CausVid and LingBot-World" width="920">
</picture>

- **Within 0.7% of bf16 on every model** (worst case: −0.57% on Causal-Forcing), matching 8-bit attention, whereas SageAttention3 loses **4–28%**.
- **Direct comparison with 8-bit attention:** ZenAttention and SageAttention2++ stay within 0.7 percentage points on every model. On five of eight models (including all 946 Self-Forcing prompts), the 95% confidence interval includes zero; on CausVid, Causal-Forcing, and LingBot-World v2, ZenAttention trails 8-bit by 0.19, 0.25, and 0.66 points.

## Scope

- Speedups scale with cache length; models with very short caches or small self-attention shares benefit less.
- Binary constraints: `head_dim = 128`, `batch_size = 1`, up to `7,168` queries/call, up to `8` cached chunks, Blackwell GPUs (`sm_120a`).
- See [Known issues and scope](known_issues.md) for stability analysis and non-applicable architectures.
