# Related work and attribution

ZenAttention builds on ideas from low-bit attention kernels, KV-cache quantization, and unbiased quantization estimators. This page summarizes the prior work relevant to each component, with arXiv identifiers where available. Back to the [README](../README.md).

## Low-bit attention kernels

- **SageAttention2 / SageAttention2++** (`thu-ml/SageAttention`): INT8 queries and keys with FP8 attention weights and values on tensor cores, plus key smoothing and the query-mean term. Our 8-bit tier adopts the same operand formats.
- **SageAttention3**: NVFP4 queries, keys, attention weights, and values on Blackwell FP4 tensor cores, requantized inside every call. Our 4-bit tier uses the same FP4 tensor-core formats directly on stored cache records.
- **DraftAttention2** (arXiv:2609.32628; `anemoi-project/anemoi`): single kernel combining NVFP4, INT8, and 16-bit phases with shared softmax state for stateless (non-cached) video attention.
- **VC-Attention** (arXiv:2609.15810): 4-bit attention kernel for bidirectional video diffusion transformers with a block-mean/residual split on values.
- **ScaleSearchAttention** (*"Search Your Block Floating Point Scales!"*, arXiv:2605.12464): NVFP4 attention over a mixed-precision cache keeping the first and most recent blocks at full precision in one softmax (evaluated in PyTorch simulation on language models).

## Write-once low-bit caches with high-precision recent tokens

- **KIVI** (arXiv:2402.02750) and **KVmix** (arXiv:2506.08018): retain the most recent tokens of an LLM KV cache at higher precision.
- **BitDecoding** (arXiv:2503.18773), **BitDecoding-FP4** (arXiv:2611.09825), and **Minima-KV** (arXiv:2608.23834): write-once packed low-bit KV caches for LLM decoding with higher-precision recent tokens fused into a single kernel (`BitDecoding-FP4` feeds FP4 pages natively to FP4 tensor cores; `Minima-KV` merges FP8 recent pages and 3-bit older pages in one online softmax).
- **Runway Characters** (arXiv:2611.05642): autoregressive video diffusion with a write-once FP8 ring cache read by an FP8 attention kernel.
- **LightX2V** (ModelTC, Sage KV ring): persistent INT8-key / FP8-value cache for streaming video models, written once with exact per-segment key means and fed directly to SageAttention2. This serves as the persistent 8-bit cache baseline in our benchmarks.
- **LongLive 2.0** (arXiv:2605.18739): stores finished chunks in NVFP4 and dequantizes them back to bf16 before attention.
- **Quant VideoGen** (arXiv:2602.02958), **"KV Cache Quantization for Self-Forcing: A 33-Method Empirical Study"** (arXiv:2603.27469), **QuantWM** (arXiv:2609.26425), and **TempoKV** (arXiv:2610.15324): low-bit KV caches for streaming video diffusion that dequantize to higher precision before attention.

## Mean/residual split

- **DeltaQuant** (CVPR 2026): block mean plus 4-bit residual with split mean and FP4 tensor-core products for linear layers.
- **VC-Attention**, **Quant VideoGen**, **QuantWM**, **TempoKV**, **LightX2V**, and **SageAttention2**: mean/centroid-plus-residual decompositions on keys, queries, or values.

## Scale correction for quantized inner products

- The inverse shrinkage factor `<x, x> / <x, Q(x)>` appears as the unbiasing scale in **DRIVE** (arXiv:2105.08339), **EDEN** (arXiv:2108.08842), and **RaBitQ** / **Extended RaBitQ** (arXiv:2405.12497, arXiv:2409.09913), and has been applied to attention keys in **RaBitQCache** (arXiv:2606.31519), **QJL** (arXiv:2406.03482), **Minima-KV**, and **Quartet II** (arXiv:2601.22813), alongside **TurboQuant** (arXiv:2504.19874).
- ZenAttention applies this scale correction to both queries and cached keys without random rotations, relying on 16-element NVFP4 microscaling blocks and validating the empirical gain directly in streaming rollouts.

## Variance (Jensen) correction

- **"Quantized Keys Steal Attention"** (Tuncer et al., arXiv:2605.26266) and **D'Alberto** (arXiv:2605.08114) identify the exponential mass shift toward noisier quantized keys and subtract half the score-noise variance for exact queries.
- ZenAttention extends this to quantized queries as well, evaluating both variance terms directly from the realized quantization error norms stored in the cache records.

## Rounding of attention weights

- Normalizing by the sum of *rounded* weights appears in **MXAttention** (arXiv:2607.24377), **ZYFA** (arXiv:2611.07496), **EFQ-Softmax** (arXiv:2609.09721), and **Softmax Bias Correction** (Pandey et al., arXiv:2309.01729). In our ablations, normalizing by the rounded sum preserves output norm (omitting it shifts latent norm to −0.22%).
- Stochastic rounding is classical (Gupta et al., 2015), with table/hash-based GPU variants studied in *"Lost in Rounding"* (arXiv:2611.12127); arXiv:2610.01889 reports stochastic rounding hurting 4-bit LLM attention when applied to accumulated products rather than operand `P`.

## Per-channel value scaling

- Per-channel post-quantization gain compensation follows **Banner et al.** (arXiv:1810.05723), here matching inner products along each value channel.

## Previous-frame attention heads

- Heads focusing on the same spatial position of the previous frame are documented in **Forcing-KV** (arXiv:2605.09681), **Head Forcing** (arXiv:2605.14487), **Sparse VideoGen** (arXiv:2502.01776), **HeadCast** (arXiv:2607.20125), and arXiv:2609.31654 in the context of sparsity and pruning rather than quantization precision.
- **KVTuner** (arXiv:2502.04420) argues that concentrated LLM heads tolerate low-bit keys well. On Wan-family streaming video models, we observe the opposite for Wan 2.1's previous-frame copy head, motivating our single-frame 8-bit tier.

## Summary of ZenAttention's contribution

ZenAttention unifies these ideas in a compiled Blackwell CUDA kernel tailored to compute-bound, multi-thousand-query streaming video diffusion: computing bias-corrected NVFP4 attention directly on write-once 4-bit cache records (at one FMA per score), pairing it with a single-frame 8-bit tier in one online softmax motivated by previous-frame copy-head sensitivity, and outperforming both 8-bit/4-bit plug-in attention and persistent 8-bit caches on real streaming video models.
