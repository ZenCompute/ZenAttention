"""ZenAttention in LongLive (LongLive-1.3B).

Written against https://github.com/NVlabs/LongLive at commit
31c70d9071cd7851d82939806dc9fac645fcabe5 (`LongLive1.0/wan/modules/causal_model.py`).

    # run from LongLive1.0/, with this repository on PYTHONPATH
    from integrations.longlive import install
    install(pipeline.generator.model)          # once, before pipeline.inference(...)

LongLive attends to a "frame sink" (the first chunk of the video, kept for the whole rollout) plus a
local window of the most recent frames.  With the released configuration (`local_attn_size: 12`,
`sink_size: 3`, three latent frames per chunk) a call sees the sink chunk, the two most recent
finished chunks and the current chunk.  In the kernel's ring this is three slots: slot 0 holds the
sink chunk and is never overwritten, slots 1 and 2 form the ring of recent chunks.

The upstream branch clones the whole bf16 cache at every call and shifts it when the window is full.
The replacement does neither: finished chunks are quantised once into their slot, and a call reads
the slots as stored (see `integrations/self_forcing.py`, whose per-layer state is reused here).

Scope: single-prompt inference (`pipeline/causal_inference.py`) with batch size 1.  The KV re-cache
of the interactive pipeline (prompt switch) rewrites chunks that are already cached and is not
supported; the replacement raises if it is asked to recompute.  LongLive-2.0-5B issues 7040 queries
per call, more than this binary accepts (5120).
"""
import math
import types

from .self_forcing import History


def zen_forward(self, x, seq_lens, grid_sizes, freqs, block_mask, kv_cache=None, current_start=0, cache_start=None,
                sink_recache_after_switch=False):
    """Replacement of `CausalWanSelfAttention.forward` (signature and return value of the upstream method)."""
    if kv_cache is None:
        return self._zen_upstream_forward(x, seq_lens, grid_sizes, freqs, block_mask)
    from wan.modules.causal_model import attention, causal_rope_apply

    b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
    if b != 1:
        raise ValueError("the ZenAttention kernel handles batch size 1")
    # projections and positional encoding, as upstream
    q = self.norm_q(self.q(x)).view(b, s, n, d)
    k = self.norm_k(self.k(x)).view(b, s, n, d)
    v = self.v(x).view(b, s, n, d)
    frame_len = math.prod(grid_sizes[0][1:]).item()
    start_frame = current_start // frame_len
    q = causal_rope_apply(q, grid_sizes, freqs, start_frame=start_frame).type_as(v)
    k = causal_rope_apply(k, grid_sizes, freqs, start_frame=start_frame).type_as(v)

    history = kv_cache.get("zen")
    if history is None or (current_start == 0 and history.start != 0):   # a new rollout
        history = kv_cache["zen"] = History(self._zen_layer, current_start)
    if sink_recache_after_switch or current_start < history.start:
        raise NotImplementedError("re-caching of finished chunks is not supported by the write-once cache")
    if current_start != history.start:                               # first forward pass of a new chunk
        history.commit(frame_len, self.max_attention_size, self.sink_size * frame_len)
        history.start = current_start
    history.pending = (k, v)

    if history.written == 0:
        out = attention(q, k, v)                                     # first chunk: nothing cached yet
    else:
        out = history.attend(q, k, v).to(v.dtype)
    # the upstream method returns the cache update for the caller to apply; there is none to apply
    cached_tokens = (min(history.written, history.cache.slots if history.cache else 0) + 1) * s
    return self.o(out.flatten(2)), (current_start + s, cached_tokens, None)


def install(model):
    """Route the cached self-attention of every block of LongLive's `CausalWanModel` through the kernel."""
    for layer, block in enumerate(model.blocks):
        attn = block.self_attn
        if attn.head_dim != 128:
            raise ValueError("the ZenAttention kernel needs head_dim 128")
        if not hasattr(attn, "_zen_upstream_forward"):
            attn._zen_upstream_forward = attn.forward
        attn._zen_layer = layer
        attn.forward = types.MethodType(zen_forward, attn)
    return model


def uninstall(model):
    """Restore the upstream method."""
    for block in model.blocks:
        attn = block.self_attn
        if hasattr(attn, "_zen_upstream_forward"):
            del attn.forward                 # the instance override; the class method is visible again
            del attn._zen_upstream_forward
    return model
