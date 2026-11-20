"""ZenAttention in Self-Forcing.

Written against https://github.com/guandeh17/Self-Forcing at commit
33593df3e81fa3ec10239271dd2c100facac6de1 (`wan/modules/causal_model.py`).

    # run from the Self-Forcing repository root, with this repository on PYTHONPATH
    from integrations.self_forcing import install
    install(pipeline.generator.model)          # once, before pipeline.inference(...)

`install` replaces the KV-cache branch of `CausalWanSelfAttention.forward` in every block.  The
upstream branch stores keys and values of the whole window in bf16, shifts them when the window is
full and runs attention over all of them at every denoising step.  The replacement keeps only

  * the kernel's ring cache (4-bit records of finished chunks), one per block, and
  * the keys and values of the chunk in progress,

and does three things:

  first chunk          no history exists: the upstream attention function runs on the chunk alone.
  chunk completion     a chunk's keys and values are final after its last forward pass (the pass
                       that re-encodes the clean chunk).  They are written to the ring when the first
                       forward pass of the *next* chunk arrives.
  window               the ring has (window chunks - 1) slots: the window of the upstream model minus
                       the current chunk, which needs no slot.  When all slots are in use the new
                       chunk takes the slot of the oldest one.  If the model has sink frames
                       (`sink_size`), the first chunks keep their slots for the whole rollout.

Scope: inference with batch size 1 and chunks of equal length (text-to-video).  The teacher-forcing
path (`kv_cache is None`) is passed to the upstream method unchanged.  The pipeline's own
`kv_cache["k"]` / `kv_cache["v"]` tensors are not read or written any more; only
`kv_cache["global_end_index"]` is still updated.
"""
import math
import types

from zen_attention import MAX_SLOTS, KernelCache


class History:
    """State of one attention layer during a rollout: the ring cache and the chunk in progress."""

    def __init__(self, layer, start):
        self.layer = layer
        self.start = start          # token offset of the chunk in progress
        self.pending = None         # its keys and values, from the most recent forward pass
        self.cache = None
        self.sink_chunks = 0
        self.written = 0            # chunks written so far

    def commit(self, frame_len, window_tokens, sink_tokens):
        """The chunk in progress is finished: quantise it into its slot, once."""
        k, v = self.pending
        chunk_tokens = k.shape[1]
        if self.cache is None:
            slots = window_tokens // chunk_tokens - 1
            if not 1 <= slots <= MAX_SLOTS:
                raise ValueError(f"attention window of {window_tokens // chunk_tokens} chunks is not supported")
            if chunk_tokens % frame_len or sink_tokens % chunk_tokens or sink_tokens // chunk_tokens >= slots:
                raise ValueError("chunks must be whole frames and the sink must be a whole number of chunks")
            self.sink_chunks = sink_tokens // chunk_tokens
            self.cache = KernelCache(k.shape[2], slots, frame_len, chunk_tokens // frame_len, seed=self.layer, device=k.device)
        ring = self.cache.slots - self.sink_chunks
        if self.written < self.sink_chunks:
            slot = self.written                                      # sink chunks: never overwritten
        else:
            slot = self.sink_chunks + (self.written - self.sink_chunks) % ring   # oldest chunk of the ring
        self.cache.write(k, v, slot)
        self.written += 1

    def attend(self, q, k, v):
        return self.cache.attend(q, k, v)


def zen_forward(self, x, seq_lens, grid_sizes, freqs, block_mask, kv_cache=None, current_start=0, cache_start=None):
    """Replacement of `CausalWanSelfAttention.forward` (signature of the upstream method)."""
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
    if history is None or current_start < history.start:             # a new rollout
        history = kv_cache["zen"] = History(self._zen_layer, current_start)
    if current_start != history.start:                               # first forward pass of a new chunk
        history.commit(frame_len, self.max_attention_size, self.sink_size * frame_len)
        history.start = current_start
    history.pending = (k, v)

    if history.written == 0:
        out = attention(q, k, v)                                     # first chunk: nothing cached yet
    else:
        out = history.attend(q, k, v).to(v.dtype)
    kv_cache["global_end_index"].fill_(current_start + s)
    return self.o(out.flatten(2))


def install(model):
    """Route the cached self-attention of every block of a `CausalWanModel` through the kernel."""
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
