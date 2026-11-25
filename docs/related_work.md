# Related work and attribution

ZenAttention is assembled from ingredients that exist in the quantisation and KV-cache literature.
This page lists, per ingredient, the earlier work we know of. arXiv identifiers are given where the
work is on arXiv. None of the ingredients below is claimed as a new mechanism. Back to the
[README](../README.md).

## Low-bit attention kernels

- **SageAttention2 / SageAttention2++** (thu-ml/SageAttention): INT8 queries and keys with FP8
  attention weights and values on tensor cores, and the query-mean term (its Sec. 3.1). Our 8-bit
  tier uses the same operand formats.
- **SageAttention3**: NVFP4 queries, keys, attention weights and values on Blackwell FP4 tensor
  cores, quantised inside every call. Our 4-bit tier uses the same tensor-core formats.
- **DraftAttention2** (arXiv 2609.32628; code: anemoi-project/anemoi): one kernel that runs NVFP4,
  INT8 and 16-bit phases with shared softmax state, for stateless (non-cached) video attention.
- **VC-Attention** (arXiv 2609.15810): a 4-bit attention kernel for bidirectional video diffusion
  transformers with a block-mean/residual split of the values.
- **ScaleSearchAttention**, "Search Your Block Floating Point Scales!" (arXiv 2605.12464): NVFP4
  attention with a mixed-precision cache in which the first and the most recent block stay at full
  precision and all scores enter one softmax (evaluated in simulation, for language models).

## Quantise once, keep recent tokens at higher precision

- **KIVI** (arXiv 2402.02750), **KVmix** (arXiv 2506.08018): the most recent tokens of a
  language-model KV cache stay at full precision.
- **BitDecoding** (arXiv 2503.18773) and **BitDecoding-FP4** (arXiv 2611.09825): a packed low-bit KV
  cache written once, with recent tokens at higher precision in the same kernel launch;
  BitDecoding-FP4 feeds FP4 pages directly to FP4 tensor cores. **Minima-KV** (arXiv 2608.23834)
  merges FP8 recent pages and 3-bit old pages in one online softmax. These are language-model
  decoding systems; they establish "write-once low-bit cache plus a high-precision recent tier in
  one kernel".
- **Runway Characters** (arXiv 2611.05642): autoregressive video diffusion with a ring cache
  quantised to FP8 once at write time and read by an FP8 attention kernel.
- **LightX2V** (ModelTC), Sage KV ring: a persistent INT8-key / FP8-value cache for streaming video
  models, written once and fed directly to the SageAttention2 kernel, with the key mean of each
  segment kept exactly. This is the 8-bit persistent cache in our comparisons.
- **LongLive 2.0** (arXiv 2605.18739): stores keys and values of finished chunks in NVFP4 and
  converts them back to bf16 before attention.
- **Quant VideoGen** (arXiv 2602.02958), **"KV Cache Quantization for Self-Forcing: A 33-Method
  Empirical Study"** (arXiv 2603.27469, which includes recent-frame and age-tier policies),
  **QuantWM** (arXiv 2609.26425), **TempoKV** (arXiv 2610.15324): low-bit KV caches for streaming
  video models that are de-quantised before attention.

## Mean/residual split of the keys

- **DeltaQuant** (CVPR 2026): block mean plus a 4-bit residual, with the product split into a mean
  term and an FP4 tensor-core term, for linear layers.
- **VC-Attention** (above): block mean plus residual on the values, with the mean recovered inside
  the kernel.
- **Quant VideoGen**, **QuantWM**, **TempoKV**: video keys stored as centroid or predicted anchor
  plus residual (de-quantised before use). **LightX2V**: exact per-segment key mean with exact
  compensation.
- **SageAttention2**: the query-side mean term.

## Scale correction of the quantised inner product

- The correction factor `<x, x>/<x, Q(x)>` is the unbiasing scale of **DRIVE** (arXiv 2105.08339)
  and **EDEN** (arXiv 2108.08842) and the estimator of **RaBitQ** (arXiv 2405.12497; Extended
  RaBitQ, arXiv 2409.09913). It has been applied to attention keys in **RaBitQCache**
  (arXiv 2606.31519), **QJL** (arXiv 2406.03482) and Minima-KV, and folded into NVFP4 scales for
  training in **Quartet II** (arXiv 2601.22813). **TurboQuant** (arXiv 2504.19874) removes the same
  bias by a different construction.
- We apply the factor to both operands without a random rotation, as an empirical slope correction;
  the unbiasedness proofs of the works above do not carry over.

## Variance (Jensen) correction of the scores

- **"Quantized Keys Steal Attention"** (Tuncer et al., arXiv 2605.26266): quantisation noise in
  cached keys raises their expected attention weight; subtracting half the score-noise variance
  removes the bias. **D'Alberto** (arXiv 2605.08114) described the bias earlier.
- Our key term equals theirs. We add the corresponding term for the quantised queries and take both
  variances from the realised quantisation error.

## Rounding of the attention weights

- Computing the denominator from the *rounded* weights: **MXAttention** (arXiv 2607.24377),
  **ZYFA** (arXiv 2611.07496), **EFQ-Softmax** (arXiv 2609.09721); for 8-bit softmax, Pandey et al.,
  "Softmax Bias Correction" (arXiv 2309.01729).
- Stochastic rounding is classical (Gupta et al., 2015). Hash- or table-driven stochastic rounding
  inside GPU kernels: "Lost in Rounding" (arXiv 2611.12127). arXiv 2610.01889 reports stochastic
  rounding performing worse than round-to-nearest on 4-bit attention products of a language model.
- The output of an attention row is a ratio of two rounded sums and is not an unbiased estimate.
- The binary normalises by the rounded sum, as the works above do. In our rollouts this step alone
  had no measurable effect; it is described as what the kernel computes, not as a necessary
  ingredient.

## Per-channel gain on the values

- Per-channel bias and scale correction after quantisation: Banner et al. (arXiv 1810.05723).

## Previous-frame heads and precision by frame age

- Heads that attend to the same position of the previous frame, and "static" heads that read the
  current chunk and the most recent frame, are documented in **Forcing-KV** (arXiv 2605.09681),
  **Head Forcing** (arXiv 2605.14487), **Sparse VideoGen** (arXiv 2502.01776), **HeadCast**
  (arXiv 2607.20125) and arXiv 2609.31654. These works use them for pruning or sparsity and do not
  relate them to quantisation.
- **KVTuner** (arXiv 2502.04420) argues that concentrated heads are robust to low-bit keys in
  language models. Our observation on Wan-family streaming models goes the other way for one class
  of heads, which is why the newest frame is kept at 8 bits.

## What this repository contributes

Within the work listed above we have not found: attention computed directly on a stored 4-bit cache
for autoregressive video diffusion; the link between a near-one-hot previous-frame head and the
4-bit score error, which motivates a one-frame 8-bit tier inside a 4-bit kernel; and a measured
speed comparison against a persistent 8-bit cache. These are the statements this repository makes,
and they are scoped to Wan-family streaming models.
