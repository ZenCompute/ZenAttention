# Known issues and scope

Back to the [README](../README.md).

## One-minute stability on Self-Forcing

One-minute Self-Forcing rollouts occasionally turn hazy after the window starts to slide, with any
kernel including bf16. On 128 one-minute rollouts, latent detail in chunks 10 to 14 falls more
than 3 points below the bf16 reference in 14 rollouts with ZenAttention, 11 with SageAttention2++
and 11 with a second bf16 run; paired tests do not separate the rates (p = 0.65 and 0.66).

With a first chunk computed in fp32 instead of bf16, which is not how the model is normally run,
one held-out prompt loses about 6 points of detail in most ZenAttention rollouts.

**Optional chunk-level 8-bit tier.** Letting the 8-bit tier cover the whole newest chunk instead
of its last frame is a constructor argument. It costs 3.6% more time per call and a 12.6% larger
cache, for deployments that prefer extra margin over maximum throughput. The single-frame tier is
the default.

## Scope

- The method targets Wan-family streaming models with a key/value cache. The gain grows with the
  length of the cache; with a very short cache, or when attention is a small share of the model,
  it is smaller.
- Context-Forcing re-applies the positional rotation to cached keys when its context shifts, so
  part of the cache is written again (about four group writes per chunk, 4% of the attention
  time).
- This binary: head dimension 128, batch size 1, at most 7168 queries per call and 8 cached
  chunks; GPUs with compute capability 12.0.

## Models it does not apply to

SANA-Video (linear attention), SkyReels-V2 and bidirectional Wan (no key/value cache), NOVA (head
dimension 64, cache read once per frame). Rolling-Forcing denoises five chunks jointly, 23,400
queries per call, so only about a quarter of its keys would be in the 4-bit tier.
