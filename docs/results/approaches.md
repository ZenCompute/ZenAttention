# Where existing options fall short

How each approach stores the cache, the work it does before every attention call, and how it
compares in memory, speed and quality. Back to the [README](../../README.md).

| Approach | Cache stored as | Work before each call | Saves memory | Faster attention | Quality in streaming rollouts |
|---|---|---|---|---|---|
| SageAttention2++ (8-bit attention) | bf16 | re-quantise the whole window | no | yes | same as baseline |
| 8-bit persistent cache (LightX2V) | 8-bit, written once | none | yes | yes | same as baseline |
| SageAttention3 (4-bit attention) | bf16 | re-quantise the whole window | no | about the same as 8-bit | collapses |
| LongLive 2.0 NVFP4 KV cache | 4-bit, written once | de-quantise the whole cache | yes | no (attention about 8% slower; whole network as slow as bf16) | about 1.6 points below 8-bit |
| **ZenAttention** | 4-bit, written once | none | yes | yes, fastest | close to 8-bit: VBench cannot separate them (946 prompts); latent detail 0.19 to 0.66 points below 8-bit on three of nine models, not resolved on the other six |

The measurements behind each cell are on the [Speed](speed.md), [Memory](memory.md),
[Quality](quality.md) and [Head to head with LongLive 2.0](longlive2.md) pages. Where each approach
comes from: [Related work](../related_work.md).
