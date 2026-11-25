# Method

How ZenAttention computes 4-bit attention directly over a quantized KV cache—and why the newest cached frame stays at 8 bits. Back to the [README](../README.md).

<img src="../assets/overview_architecture.png" alt="Overview of ZenAttention in four panels. (a) A finished chunk is written once as NVFP4 records with the statistics for the corrections. (b) The kernel: an FP4 tier reads the records as stored (FP4 product, corrected score with one fused multiply-add, online softmax with dithered rounding, FP4 product) and an 8-bit tier covers the newest cached frame and the current chunk; both update one online softmax state. (c) Each bias of FP4 attention and its closed-form correction. (d) The 21-frame cache window of a rollout, with 17 older frames in the FP4 tier and 4 frames in the 8-bit tier, and the thread block of the kernel: one producer warp and 11 consumer warps per SM" width="920">

1. **Write-once NVFP4 records.** Once a chunk finishes denoising, its keys and values are quantized once into NVFP4 ring-buffer records together with compact per-key statistics (mean, inverse shrinkage factor, quantized norm, and residual error norm). Advancing the sliding window updates only an index table; cached chunks are never requantized.
2. **Closed-form bias corrections for the 4-bit tier.** Uncorrected FP4 attention loses detail because NVFP4 rounding introduces systematic bias, and feeding quantized outputs back through the KV cache compounds that loss across chunks (roughly **3×** the single-chunk loss on Self-Forcing). ZenAttention counters this with four closed-form terms:
   - **Scale correction** on the quantized inner product (the single largest contributor in ablations);
   - **Variance (Jensen) correction** subtracting half the estimated score-error variance;
   - **Dithered rounding** of the 4-bit attention weights using a fixed lookup table, normalized by the sum of the *rounded* weights;
   - **Mean/residual split** on keys and queries, whose exact mean terms fold into the same precomputed additive vector `C`.

   Together, the score corrections cost **one fused multiply-add (FMA) per score** using statistics already stored with the records.
3. **Two precision tiers, one online softmax.** The current chunk and the newest cached frame run in an 8-bit tier (INT8 `QK^T`, FP8 `PV`), while all older cached frames run in the bias-corrected 4-bit tier. Both tiers update a single online softmax state so normalization covers all keys in one kernel pass.

### Why keep the newest cached frame at 8 bits?

Wan 2.1 contains a previous-frame copy head (inherited from the bidirectional base model) that concentrates nearly all of its attention mass on the same spatial position of the previous frame. Structured 4-bit score errors can disrupt this head and degrade contrast in the first frame of each new chunk. Keeping the newest cached frame in the 8-bit tier eliminates this drop uniformly by frame age—no head- or layer-specific branching is required.

See [Related work](related_work.md) for literature context. The exact operator is implemented in pure PyTorch in [`zen_attention/reference.py`](../zen_attention/reference.py), and the CUDA kernel interface and limits are documented in [`zen_attention/kernel.py`](../zen_attention/kernel.py).
