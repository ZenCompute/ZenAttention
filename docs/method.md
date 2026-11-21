# Method

What one attention call computes, and why the newest cached frame is kept at 8 bits. Back to the
[README](../README.md).

<img src="../assets/overview_architecture.png" alt="Four steps of one ZenAttention call: write each chunk once as NVFP4 records with statistics for the corrections; split the cached frames by age into an 8-bit tier (newest frame and current chunk) and an FP4 tier (older frames); correct the FP4 scores inside the matrix product; update one online softmax over both tiers" width="920">

For each attention call, the current chunk reads the cached history:

1. **Write once.** When a chunk is finished, its keys and values are quantised to NVFP4 and
   written to a ring cache. Sliding the window moves an index; nothing is re-quantised.
2. **Two precision tiers, one softmax.** The newest history frame and the current chunk use
   8-bit operands; older frames use 4-bit operands. Scores of all tiers are normalised together.
3. **Bias corrections for the 4-bit tier.** Mean/residual split of the keys, de-shrink of the
   quantised inner product, variance (Jensen) correction of the scores, dithered rounding of the
   small 4-bit attention weights, and a per-channel gain on the values. The normaliser is
   computed from the rounded weights, so each output row is a proper weighted mean.

Why the newest frame needs 8 bits: Wan 2.1 contains a head that copies the same position of the
previous frame almost one-to-one (it is already present in the bidirectional model). The 4-bit
score error on that head is as large as its score margin, and this random error cannot be removed
analytically. On Self-Forcing this one head accounts for the loss of detail in the first frame of
each chunk; on LongLive, whose first-frame queries rely far less on the cached previous frame, the
8-bit newest frame makes no measurable difference and the bias corrections do the work.

Each ingredient has precedents in the quantisation and LLM KV-cache literature; see
[Related work](related_work.md) for attribution.

The exact operator is implemented in `zen_attention/reference.py`; the interface, the slot
contract and the limits of the binary are documented in `zen_attention/kernel.py`.
