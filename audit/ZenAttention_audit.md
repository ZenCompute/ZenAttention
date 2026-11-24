# ZenAttention audit (commit 6df6869)

Scope: all docs, `zen_attention/reference.py`, `kernel.py`, the three integrations, examples, and the binary's symbols.
Not done: nothing was run on a GPU (no Blackwell card here), so no speed or quality number in the repo was reproduced.
The ablation below is mine: the repo's PyTorch reference on CPU, synthetic tensors, one attention call.

## 1. Mechanism and ablations

**The repo contains no ablation.** `docs/method.md` lists six ingredients; no table shows what each contributes to quality or what it costs in time. The only statements are prose: the rounded-sum normaliser "had no measurable effect", and the 8-bit newest frame "makes no measurable difference" on LongLive.

**My per-call ablation** (4 synthetic heads, 18 cached frames, 3 seeds; relative L2 error against exact fp32 attention, %; f0 = queries of the chunk's first frame):

| Variant | prev-frame copy head, f0 | old-frame copy head | diffuse head | moderately peaked head, f0 |
|---|---|---|---|---|
| 8-bit everywhere (my Sage2-like code) | 2.42 | 2.41 | 0.12 | 0.35 |
| Full method | 2.42 | 8.83 | 0.38 | 0.86 |
| No 8-bit newest frame | 8.82 | 8.83 | 0.39 | 1.22 |
| No value gain | 2.43 | 8.81 | 0.74 | 1.03 |
| Normalise by unrounded sum | 2.43 | 8.83 | 0.87 | 1.11 |
| No de-shrink | 2.43 | 8.96 | 0.38 | 0.94 |
| No mean/residual split | 2.46 | 8.84 | 0.38 | 0.90 |
| No variance correction | 2.42 | 8.83 | 0.38 | 0.86 |
| No dither | 2.43 | 8.83 | 0.37 | 0.85 |
| No corrections, 8-bit newest kept | 2.46 | 8.96 | 0.74 | 1.09 |
| No corrections, no 8-bit newest | 8.99 | 8.96 | 0.77 | 1.50 |

What this shows, on synthetic data only:

- Two things carry the result: the 8-bit newest frame (copy head 8.8% -> 2.4%) and the two magnitude fixes (value gain, rounded-sum normaliser; diffuse head 0.74-0.87% -> 0.38%).
- Mean/residual split, variance correction and dither change the per-call error by 0.05 points or less. They may matter on real keys or only over a rollout; the repo gives no evidence either way.
- The docs call the rounded-sum normaliser unnecessary. Here it is the largest single correction on diffuse heads, and removing it moves the output norm by -0.6%, the same size as the latent-detail gaps the docs report.
- A sharp head that reads an older frame keeps 3.6x the 8-bit error with every correction on. No correction addresses it; quality depends on the model having no such heads. The MAGI-1 note in `known_issues.md` (50-63% of mass on 4-bit frames, no advantage) fits this.
- The full method has 2x to 3x the per-call error of 8-bit attention on non-copy heads.

Code observations:

- The current chunk's INT8 keys have no mean removed (`reference.py` line 301), unlike the newest-frame tier and SageAttention2. The "8-bit tier" is therefore not the same operator as the 8-bit baseline.
- The dither is a fixed 64x32 table, periodic in the query index, identical at every denoising step of a chunk. Rounding errors of a chunk's steps are correlated, not averaged.
- Current-chunk values are quantised with a scale taken from the previous chunk (8x headroom). A larger jump saturates silently.
- De-shrink is applied to both operands without rotation; `related_work.md` already concedes the unbiasedness proofs do not apply.

Ablations to request, on real tensors and in rollouts: each ingredient off, one at a time; 8-bit tier of 0 / 1 frame / whole chunk; corrections off with the write-once cache kept (isolates speed cost of corrections).

## 2. Apples-to-apples and comparison bugs

- **Nothing is reproducible from the repo.** No baseline harness, no raw logs, no kernel source. `examples/bench.py` compares only against PyTorch SDPA, not FlashAttention2 or SageAttention.
- **Headline baseline re-quantises; the fair one does not.** 1.45x-1.50x is against SageAttention2++, which re-quantises the window per call. Against the write-once 8-bit cache (LightX2V) it is 1.34x, measured on Self-Forcing only. From their numbers: write-once alone gives 1.11x (25.4 -> 22.9 s), 4-bit operands a further 1.34x (22.9 -> 17.1 s).
- **End-to-end gains include integration savings, not only the kernel.** Derived from the docs (whole network minus self-attention, seconds):

| Model | Saved vs SageAttention2++, whole network | Saved in self-attention | Share from kernel |
|---|---|---|---|
| Self-Forcing, 1 min | 10.8 | 8.3 | 77% |
| LongLive-1.3B, 1 min | 8.6 | 3.8 | 44% |
| LongLive-2.0-5B, 64 s | 12.5 | 6.2 | 50% |

  The rest comes from not copying/shifting the bf16 cache, which a persistent 8-bit cache would also avoid. The docs disclose this in prose; the headline ratios do not separate it. No whole-network number exists against the 8-bit persistent cache.
- **1.84x with W4A4 is against bf16 attention**, since LongLive 2.0 as shipped de-quantises and runs bf16. SageAttention2++ with W4A4 is not reported; from their numbers adding back the 6.2-12.5 s that ZenAttention saves over it with bf16 layers gives my estimate of 75-81 s against 68.8 s (1.09x-1.18x).
- **Mixed provenance.** Self-Forcing bf16 and SageAttention3 times come from a separate run and are rescaled; all 1.3B timings use a previous binary; cache writes are excluded on seven models and included on two; LongLive end-to-end is one prompt; Krea is one run.
- **Integrations.** Window and sink semantics match upstream Self-Forcing and LongLive 1.0 at the pinned commits (checked). Unsupported: batch > 1, prompt switch / re-cache (LongLive's interactive mode), multi-shot, relative RoPE.

## 3. End-to-end performance

- Against bf16: 1.89x (Self-Forcing), 1.45x (LongLive-1.3B), 1.53x (LongLive-2.0-5B). Against 8-bit: 1.21x, 1.14x, 1.12x, of which about half to three quarters is the kernel (table above).
- Including VAE decode on Self-Forcing: 1.06x-1.12x over 8-bit.
- Measured on three of nine models; the other six have attention time only.
- Gain shrinks with context: 1.09x in attention at 3 frames (Krea), under 1% of the rollout; 1.8% on MAGI-1.
- Memory: 2.9x-3.0x smaller cache than bf16; larger than LongLive 2.0's own cache (3.23 vs 2.72 GiB), same peak.

## 4. Quality and drift

- **VBench exists for 2 of 9 models.** Self-Forcing at 946 prompts is the one solid result (intervals within +-0.09 points). One run per kernel.
- **The decision rule tests for a difference, not for equivalence.** "No cell separates" on 32 or 8 prompts is weak; the docs admit the 8-prompt sample resolves only 1.6 points.
- **Latent detail measures energy, not fidelity.** Value gain, de-shrink and the normaliser act directly on output magnitude (0.5-0.65% in my ablation). The metric cannot tell kept detail from re-inflated magnitude. No per-call error against bf16 on real tensors is reported.
- **Where resolved, ZenAttention is below 8-bit:** CausVid -0.19, Causal-Forcing -0.25, LingBot-World -0.66 (-1.2 in the last third, 25 of 32 settings).
- **Drift signals, all in the same direction:** 51 of 74 rollouts lose detail with an fp32 first chunk (SageAttention2++ 0 of 8); 14 vs 11 of 128 one-minute drops; ABot-World 5 of 32 large deviations vs 0; Context-Forcing outside the baseline range on 13 vs 9 of 32; rollouts ending up to +27% in detail. The "robust layout" does not lower the drop rate in their own scan.
- **Low power at long horizons.** At one minute two bf16 runs differ by about 6 points per prompt, so the test is weakest where drift matters.
- **Dynamic degree drops** on LongLive-2.0-5B: 56.3 (bf16) to 52.2 (ZenAttention) and 50.6 (8-bit). The subject/background consistency advantage over LongLive's cache coincides with less motion (52.2 vs 55.4).

## 5. Hardware-level explanation

What the repo's own numbers support:

- FP4 arithmetic alone is not the source: SageAttention3 (4-bit, re-quantised per call) is 432 TOPS, SageAttention2++ 433.
- Not re-quantising is a small part: 1.11x.
- De-quantising is cheap (3.5 s of 84.8 s on LongLive 2.0); bf16 attention itself is the cost there.
- The gain scales with the share of 4-bit history per call.

My inference, not verifiable without source: at 4.7K queries x 33K keys the kernel is a streaming workload that re-reads all keys and values per query block; 4-bit operands halve those bytes against 8-bit, FP4 tensor-core instructions cover more elements per instruction, and the corrections cost one fused multiply-add per score from a few stored floats per key.

What is missing: any profile (preparation vs matrix product vs softmax), achieved TOPS against the card's FP4 peak, and the source. The binary's symbols show one attention kernel (bf16 and fp32 output), four per-call preparation variants, one further kernel and four write kernels, compiled with `-arch sm_120a` only.
