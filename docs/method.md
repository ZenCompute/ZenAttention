# Method

What one attention call computes, and why the newest cached frame is kept at 8 bits. Back to the
[README](../README.md).

<img src="../assets/overview_architecture.png" alt="Overview of ZenAttention in four panels. (a) A finished chunk is written once as NVFP4 records with the statistics for the corrections. (b) The kernel: an FP4 tier reads the records as stored (FP4 product, corrected score with one fused multiply-add, online softmax with dithered rounding, FP4 product) and an 8-bit tier covers the newest cached frame and the current chunk; both update one online softmax state. (c) Each bias of FP4 attention and its closed-form correction. (d) The 21-frame cache window of a rollout, with 17 older frames in the FP4 tier and 4 frames in the 8-bit tier, and the thread block of the kernel: one producer warp and 11 consumer warps per SM" width="920">

1. **Write once.** When a chunk is finished, its keys and values are quantised to NVFP4 and
   written to a ring cache as records, with a few statistics per key. Sliding the window moves an
   index; nothing is re-quantised.
2. **Bias corrections for the 4-bit tier.** 4-bit attention loses detail because its error is
   biased, and the cache feeds the bias back, so the loss compounds over the rollout (about three
   times the loss of one chunk on Self-Forcing). Four closed-form corrections counter it: a
   mean/residual split of queries and keys, a scale correction of the quantised inner product, a
   variance (Jensen) correction of the scores, and dithered rounding of the 4-bit attention
   weights. They cost one fused multiply-add per score and use the statistics stored with the
   records. Each row is normalised by the sum of its rounded weights.
3. **Two precision tiers, one softmax.** The newest cached frame and the current chunk use 8-bit
   operands; older frames use 4-bit operands. Both tiers update one online softmax state, so one
   normalisation covers all keys.

Why the newest frame needs 8 bits: Wan 2.1 contains a head that copies the same position of the
previous frame almost one-to-one, inherited from the bidirectional model. A 4-bit score error can
overturn its top key, which costs detail in the first frame of each chunk. Keeping the newest
cached frame at 8 bits restores it; frame age alone decides the tier, so no head or layer is
treated specially.

Each ingredient has precedents in the quantisation and KV-cache literature; see
[Related work](related_work.md). The exact operator is implemented in `zen_attention/reference.py`;
the interface and the limits of the binary are documented in `zen_attention/kernel.py`.
