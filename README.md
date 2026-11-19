# zen-attention

4-bit attention computed directly on a stored key/value cache, for cached autoregressive
(streaming) video diffusion on NVIDIA Blackwell GPUs.

Streaming video models keep the keys and values of past frames in a cache and attend to it at
every denoising step. This package stores that cache once in NVFP4 (4-bit floating point) and
runs attention on the stored 4-bit data without converting it back, so the cache is smaller and
the attention is faster at the same time. A small set of corrections keeps the output at the
level of 8-bit attention.

> Status: pre-release. Interfaces may change.

## What is in this repository

| Path | Content |
|---|---|
| `zen_attention/kernel.py` | Python interface to the prebuilt CUDA kernel |
| `zen_attention/_bin/` | Prebuilt kernel binary (see *Requirements*) |
| `zen_attention/reference.py` | Readable PyTorch reference of the operator (slow; for study and for checking outputs) |
| `integrations/` | Glue code for Self-Forcing and LongLive |
| `examples/` | Install check and micro-benchmark |

The CUDA kernel is distributed as a prebuilt binary. Its source code is not part of this
repository. The reference implementation defines the operator completely and can be used to
reproduce the quality results without the binary.

## Requirements

- GPU with FP4 tensor-core support (compute capability 12.0: RTX 50 series). Tested on RTX 5090.
- Linux x86-64, Python 3.10, PyTorch and CUDA runtime versions as listed in `zen_attention/_bin/BUILD_INFO.txt`.

## Method in brief

For each attention call, the current chunk reads the cached history:

1. **Write once.** When a chunk is finished, its keys and values are quantised to NVFP4 and
   written to a ring cache. Sliding the window moves an index; nothing is re-quantised.
2. **Two precision tiers, one softmax.** The newest history frame and the current chunk use
   8-bit operands; older frames use 4-bit operands. Scores of all tiers are normalised together.
3. **Bias corrections for the 4-bit tier.** Mean/residual split of the keys, de-shrink of the
   quantised inner product, variance (Jensen) correction of the scores, stochastic rounding of
   the lowest level of the attention weights with a denominator computed from the rounded
   weights, and a per-channel gain on the values.

Why the newest frame needs 8 bits: Wan-family streaming models contain a head that copies the
same position of the previous frame almost one-to-one. The 4-bit score error on that head is as
large as its score margin, and this random error cannot be removed analytically.

Each ingredient has precedents in the quantisation and LLM KV-cache literature; see
`docs/related_work.md` for attribution.

## Results (RTX 5090)

Self-attention time of a one-minute Self-Forcing (Wan 2.1 1.3B) rollout:

| Kernel | Seconds | vs. SageAttention2++ |
|---|---|---|
| SageAttention2++ (8-bit, re-quantises per call) | 25.4 | 1.00x |
| 8-bit persistent cache (LightX2V) | 22.9 | 1.11x |
| zen-attention | 17.1 | 1.49x |

KV-cache size for Self-Forcing (30 layers, 21-frame window): 5.62 GiB in bf16, 2.83 GiB in
8-bit, 1.94 GiB with zen-attention.

Quality, measured as the shift of latent detail energy relative to the bf16 baseline, is within
one point of 8-bit attention on Self-Forcing, LongLive-1.3B and LongLive-2.0-5B; naive 4-bit
attention loses 7 to 15 points on the same runs.

Scope: the method targets Wan-family models with a ring cache. On MAGI-1 it gives no advantage.

## License

To be announced with the public release. See `NOTICE` for third-party attributions.
