# Known issues and scope

Back to the [README](../README.md).

## One-minute stability on Self-Forcing

Long (60-second) Self-Forcing rollouts occasionally turn hazy after the sliding window activates, regardless of the attention kernel—including plain bf16. Across 128 one-minute MovieGen rollouts, latent detail in chunks 10–14 falls more than 3 percentage points below the bf16 reference in 14 rollouts with ZenAttention (10.9%), 11 with SageAttention2++ (8.6%), and 11 with a second bf16 run (8.6%). Paired McNemar tests show no significant difference between ZenAttention and either baseline (`p = 0.65` and `p = 0.66`).

### Single-frame vs. chunk-level 8-bit tier

The kernel released in this repository uses a **single-frame 8-bit tier** (the newest cached frame plus the current chunk). Extending the 8-bit tier to cover the entire newest cached chunk adds 3.6% per-call latency and 12.6% cache memory; because long-rollout stability under standard bf16 inference is already statistically indistinguishable from bf16 and 8-bit attention, the single-frame tier is used here.

## Scope & hardware limits

- **Target models:** Autoregressive/streaming video diffusion models with a multi-frame KV cache (tested across eight Wan 2.1 1.3B and Wan 2.2 5B video and world models). Speedups grow with cache length; models with very short caches or a small self-attention share see smaller end-to-end gains.
- **Context-Forcing:** Context-Forcing reapplies positional rotations to cached keys whenever its context shifts, requiring partial cache rewrites (~4 group writes per chunk, accounting for ~4% of self-attention time).
- **Kernel constraints:** `head_dim = 128`, `batch_size = 1`, at most `7,168` queries per call, at most `8` cached chunk slots, and NVIDIA Blackwell GPUs with compute capability `12.0` (`sm_120a`).

## Non-applicable architectures

- **SANA-Video:** uses linear attention rather than softmax KV-cache attention.
- **SkyReels-V2 & bidirectional Wan:** do not maintain a cross-chunk KV cache.
- **NOVA:** uses `head_dim = 64` and reads its cache only once per frame.
- **Rolling-Forcing:** denoises five chunks jointly (`23,400` queries per call), exceeding the current query limit and leaving only ~25% of keys in the 4-bit tier.
