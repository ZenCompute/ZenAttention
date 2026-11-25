# Where existing options fall short

How each approach stores the cache, the work it does before every attention call, and how it
compares in memory, speed and quality. Back to the [README](../../README.md).

| Approach | Cache stored as | Work before each call | Saves memory | Faster attention | Quality in streaming rollouts |
|---|---|---|---|---|---|
| SageAttention2++ (8-bit attention) | bf16 | re-quantise the whole window | no | yes | same as bf16 |
| 8-bit persistent cache (LightX2V) | 8-bit, written once | none | yes | yes | same as bf16 |
| SageAttention3 (4-bit attention) | bf16 | re-quantise the whole window | no | about the same as 8-bit | loses 4% to 28% of latent detail; flagged in 10 of 21 VBench cells |
| LongLive 2.0 NVFP4 KV cache | 4-bit, written once | de-quantise the whole cache | yes | no (whole network as slow as bf16) | VBench-Long: 0.24 points below bf16 in subject consistency |
| **ZenAttention** | 4-bit, written once | none | yes | yes, fastest | VBench cannot separate it from bf16 or 8-bit (946 prompts); latent detail within 0.7% of bf16 |

The measurements behind each cell are on the [Speed](speed.md), [Memory](memory.md),
[Quality](quality.md) and [Head to head with LongLive 2.0](longlive2.md) pages. Where each approach
comes from: [Related work](../related_work.md).
