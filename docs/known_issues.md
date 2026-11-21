# Known issues and scope

A failure case observed on Self-Forcing, an optional layout that reduces it, and the models the
method does not apply to. Back to the [README](../README.md).

All measurements on one RTX 5090 with compiled kernels (no emulation).

## Self-Forcing: drops in detail

- **Known failure case.** The Self-Forcing results in [Quality](results/quality.md) are for
  rollouts whose first chunk comes from bf16 attention, the normal way to run the model. Starting
  one of the held-out prompts from an fp32 first chunk instead, ZenAttention loses about 6 points
  of detail once the window starts to slide in two rollouts out of three (51 of 74);
  SageAttention2++ never does (0 of 8). How common such drops are in normal rollouts could not be
  separated from the baseline's own behaviour: on 128 one-minute rollouts (MovieGen prompts 0-127,
  one run per kernel) the same drop rule fires for ZenAttention in 14 (10.9%), for SageAttention2++
  in 11 (8.6%) and for an independent bf16 rerun in 11 (8.6%); paired tests do not separate
  ZenAttention from either (p = 0.65 and 0.66). An earlier 24-prompt scan reported 2 to 4% for the
  baseline; that figure came from a rerun that is part of the reference average and is therefore
  biased low, and is withdrawn. Where we decoded such a drop, it is visible: at the
  start of the last chunk the picture turns hazy and grey within a few frames and stays so (one
  prompt, both rollouts; frame-to-frame change jumps from 2-4 to 13-14 grey levels). VBench does
  not flag it. A chunk-boundary jump metric finds no such event in ZenAttention's 40 standard
  prompts and 5 in SageAttention3's.
- **Rollouts with more detail.** In the same scan some ZenAttention rollouts end with much more
  latent detail than the baseline (up to +27%). Decoded, these are not noise or flicker but a
  different evolution of the scene: one keeps a sharp frontal shot and a detailed street where the
  baseline turns to a blurred back view; another keeps a starry sky the baseline loses. 8-bit
  attention diverges in the same way less often.
- **Optional robust layout.** Letting the 8-bit tier cover the whole newest chunk instead of its
  last frame (a constructor argument, no other change) removes most drops on the failing prompt
  (3 of 21 rollouts) at 3.6% more time per call and a 12.6% larger cache. It does not lower the
  rate in the 24-prompt scan, so it is not the default.

## Scope

The method targets Wan-family models with a ring cache, and the gain grows with the length of
the cache. On MAGI-1 (4.5B) it gives no advantage: the middle layers put 50% to 63% of the
attention mass on frames that ZenAttention keeps in 4 bits, the per-call error falls between
8-bit attention and SageAttention3, and the whole rollout is 1.8% faster.

## Models it does not apply to

Not applicable: SANA-Video (linear attention; its cache is not a set of keys), SkyReels-V2 and
bidirectional Wan (no key/value cache), NOVA (head dimension 64, cache read once per frame).
Rolling-Forcing denoises five chunks jointly, 23,400 queries per call against this kernel's limit
of 5,120, and would keep only about a quarter of its keys in 4 bits.
