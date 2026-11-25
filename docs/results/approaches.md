# Where existing approaches fall short

Comparison of KV-cache storage, per-call overhead, memory savings, attention speed, and streaming rollout quality. Back to the [README](../../README.md).

| Approach | Cache storage | Per-call cache work | Saves memory | Faster attention | Streaming rollout quality |
|---|---|---|---|---|---|
| SageAttention2++ (8-bit attention) | bf16 | Requantize full window | No | Yes | Matches bf16 |
| 8-bit persistent cache (LightX2V) | 8-bit, written once | None | Yes | Yes | Matches bf16 |
| SageAttention3 (4-bit attention) | bf16 | Requantize full window | No | ~Same as 8-bit | Loses 4–28% latent detail; flagged in 10/21 VBench cells |
| LongLive 2.0 NVFP4 KV cache | 4-bit, written once | Dequantize full cache to bf16 | Yes | No (as slow as bf16) | VBench-Long: −0.24 points below bf16 in subject consistency |
| **ZenAttention** | 4-bit, written once | None | Yes | **Yes, fastest** | Matches bf16 on VBench (946 prompts); latent detail within 0.7% of bf16 |

Detailed benchmarks: [Speed](speed.md) · [Memory](memory.md) · [Quality](quality.md) · [Head-to-head with LongLive 2.0](longlive2.md). Literature attribution: [Related work](../related_work.md).
