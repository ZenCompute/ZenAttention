# Copyright (c) 2026 by ZenAttention team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ZenAttention in LongLive 2.0 (LongLive-2.0-5B).

Written against https://github.com/NVlabs/LongLive at commit
31c70d9071cd7851d82939806dc9fac645fcabe5 (`LongLive2.0/wan_5b/modules/causal_model.py`,
`LongLive2.0/pipeline/causal_diffusion_inference.py`).

    # run from LongLive2.0/, with this repository on PYTHONPATH
    from integrations.longlive2 import install
    install(pipeline.generator.model, pipeline)    # once, before pipeline.inference(...)

LongLive-2.0-5B (Wan2.2-TI2V-5B backbone, 704x1280) attends to a sink (the first chunk of the video,
kept for the whole rollout) plus a local window of the most recent frames.  With the released
configuration (`local_attn_size: 32`, `sink_size: 8`, eight latent frames of 880 tokens per chunk,
24 heads) a call has 7040 queries and sees the sink chunk, the two most recent finished chunks and
the current chunk.  In the kernel's ring this is three slots: slot 0 holds the sink chunk and is
never overwritten, slots 1 and 2 form the ring of recent chunks.  The per-layer state is the one of
`integrations/self_forcing.py` and `integrations/longlive.py`.

The upstream branch clones the whole bf16 window at every call and shifts it when the window is
full (with `kv_quant` it de-quantises its NVFP4 cache to bf16 at every call instead).  The
replacement does neither: finished chunks are quantised once into their slot, and a call reads the
slots as stored.  It is itself a 4-bit cache, so it is used with `kv_quant: false`.

The replacement returns no cache update, so `_apply_cache_updates` only sets the two index entries
and `kv_cache["k"]` / `kv_cache["v"]` are never read.  Given the pipeline, `install` also replaces
`pipeline._initialize_kv_cache`, which `inference` calls whenever the pipeline has no cache, so that
these two tensors are created with length zero for both the conditional and the unconditional
branch instead of as the bf16 window (per branch 2 x 30 blocks x 28160 tokens x 24 heads x 128,
9.67 GiB with the released configuration; upstream allocates both branches); the index entries and
the cross-attention cache are created as upstream creates them.  `install(model)` alone leaves the
pipeline's allocation of the window in place, unused.

Scope: text-to-video inference through `pipeline/causal_diffusion_inference.py` with batch size 1,
chunks of equal length and `kv_quant: false`.  Classifier-free guidance (`guidance_scale` != 1)
gives each branch its own cache.  Not supported, and refused: scene cuts of multi-shot prompts (the
pinned shot sink of `multi_shot_sink` and the cache reset of `shot_clean_recache` rewrite chunks
that are already cached; given the pipeline, `install` makes `_pin_current_chunk` and
`_zero_kv_data` raise), `use_relative_rope`, and re-caching of finished chunks.  Needs a binary that
accepts 7040 queries per call (`zen_attention.MAX_QUERIES` >= 7040).
"""
import math
import types

import torch

from zen_attention import MAX_QUERIES

from .self_forcing import History


def zen_forward(self, x, seq_lens, grid_sizes, freqs, block_mask, kv_cache=None, current_start=0, cache_start=None,
                t_scale=1.0, use_relative_rope=False, method="linear", original_seq_len=None, temporal_offset=0.0):
    """Replacement of `CausalWanSelfAttention.forward` (signature and return value of the upstream method)."""
    if kv_cache is None:
        return self._zen_upstream_forward(x, seq_lens, grid_sizes, freqs, block_mask, kv_cache, current_start, cache_start,
                                          t_scale=t_scale, use_relative_rope=use_relative_rope, method=method,
                                          original_seq_len=original_seq_len, temporal_offset=temporal_offset)
    from wan_5b.modules.causal_model import _CURRENT_GRID_META, attention, causal_rope_apply

    b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
    if b != 1:
        raise ValueError("the ZenAttention kernel handles batch size 1")
    if use_relative_rope:
        raise NotImplementedError("use_relative_rope is not supported (the cache stores keys after positional encoding)")
    if kv_cache.get("quantized", False):
        raise ValueError("kv_quant must be false: ZenAttention replaces LongLive 2.0's NVFP4 KV cache")
    if s > MAX_QUERIES:
        raise ValueError(f"{s} queries per call, the binary accepts at most {MAX_QUERIES}")
    # projections and positional encoding, as upstream
    q = self.norm_q(self.q(x)).view(b, s, n, d)
    k = self.norm_k(self.k(x)).view(b, s, n, d)
    v = self.v(x).view(b, s, n, d)
    if _CURRENT_GRID_META:
        frame_len, frames = _CURRENT_GRID_META["frame_seqlen"], _CURRENT_GRID_META["num_new_frames"]
        h, w = _CURRENT_GRID_META["h"], _CURRENT_GRID_META["w"]
    else:
        frame_len, frames = math.prod(grid_sizes[0][1:]).item(), grid_sizes[0][0].item()
        h, w = grid_sizes[0][1].item(), grid_sizes[0][2].item()
    if _CURRENT_GRID_META.get("pinned_start", -1) >= 0 and _CURRENT_GRID_META.get("pinned_len", 0) > 0:
        raise NotImplementedError("scene cuts (pinned multi-shot sink) are not supported by the write-once cache")
    rope = lambda t: causal_rope_apply(t, [(frames, h, w)] * b, freqs, start_frame=current_start // frame_len, t_scale=t_scale,
                                       method=method, original_seq_len=original_seq_len,
                                       temporal_offset=temporal_offset).type_as(v)
    q, k = rope(q), rope(k)

    history = kv_cache.get("zen")
    if history is None or (current_start == 0 and history.start != 0):   # a new rollout
        history = kv_cache["zen"] = History(self._zen_layer, current_start)
    if current_start < history.start:
        raise NotImplementedError("re-caching of finished chunks is not supported by the write-once cache")
    if current_start != history.start:                               # first forward pass of a new chunk
        if self.local_attn_size == -1 or self.max_attention_size % s:
            raise ValueError("the attention window must be a whole number of chunks (local_attn_size set)")
        sink_frames = max(getattr(self, "global_sink_size", 0), self.sink_size)
        history.commit(frame_len, self.max_attention_size, sink_frames * frame_len)
        history.start = current_start
    history.pending = (k, v)

    if history.written == 0:
        out = attention(q, k, v)                                     # first chunk: nothing cached yet
    else:
        if k.shape[1] != history.cache.frame_len * history.cache.frames_per_chunk:
            raise ValueError("chunks of unequal length are not supported")
        out = history.attend(q, k, v).to(v.dtype)
    # the upstream method returns the cache update for the caller to apply; there is none to apply
    cached_tokens = (min(history.written, history.cache.slots if history.cache else 0) + 1) * s
    return self.o(out.flatten(2)), (current_start + s, cached_tokens, None)


def _initialize_kv_cache(self, batch_size, dtype, device):
    """Replacement of the pipeline's `_initialize_kv_cache`.  Per block and branch it creates the
    entries upstream creates, with the self-attention keys and values of length zero."""
    attn = self._dit_model.blocks[0].self_attn
    heads, head_dim = attn.num_heads, attn.head_dim
    if self.local_attn_size != -1:
        cache_tokens = self.local_attn_size * self.frame_seq_length
    else:
        cache_tokens = 3 * self.num_frame_per_block * self.frame_seq_length
    block_tokens = self.num_frame_per_block * self.frame_seq_length

    def entry():
        return {
            "k": torch.zeros([batch_size, 0, heads, head_dim], dtype=dtype, device=device),
            "v": torch.zeros([batch_size, 0, heads, head_dim], dtype=dtype, device=device),
            "quantized": False,
            "block_token_size": block_tokens,
            "max_blocks": cache_tokens // block_tokens,
            "num_heads": heads,
            "num_filled_blocks": 0,
            "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
            "local_end_index": torch.tensor([0], dtype=torch.long, device=device),
            "pinned_start": torch.tensor([-1], dtype=torch.long, device=device),
            "pinned_len": torch.tensor([0], dtype=torch.long, device=device),
        }

    self.kv_cache_pos = [entry() for _ in range(self.num_transformer_blocks)]
    self.kv_cache_neg = [entry() for _ in range(self.num_transformer_blocks)]


def _refuse_scene_cut(self, *args, **kwargs):
    raise NotImplementedError("scene cuts of multi-shot prompts are not supported by the write-once cache "
                              "(the pinned shot sink and shot_clean_recache rewrite cached chunks)")


def install(model, pipeline=None):
    """Route the cached self-attention of every block of LongLive 2.0's `CausalWanModel` through the kernel.

    `pipeline`: the `CausalDiffusionInferencePipeline` that runs `model`.  When given, the pipeline
    creates its key/value cache without the bf16 self-attention window (see the module docstring)."""
    if pipeline is not None:
        if not hasattr(pipeline, "kv_cache_pos"):
            raise ValueError("expected the pipeline of pipeline/causal_diffusion_inference.py (cache attribute kv_cache_pos)")
        if getattr(pipeline, "quantize_kv", False):
            raise ValueError("set inference.kv_quant: false; ZenAttention replaces LongLive 2.0's NVFP4 KV cache")
    for layer, block in enumerate(model.blocks):
        attn = block.self_attn
        if attn.head_dim != 128:
            raise ValueError("the ZenAttention kernel needs head_dim 128")
        if not hasattr(attn, "_zen_upstream_forward"):
            attn._zen_upstream_forward = attn.forward
        attn._zen_layer = layer
        attn.forward = types.MethodType(zen_forward, attn)
    if pipeline is not None:
        pipeline._initialize_kv_cache = types.MethodType(_initialize_kv_cache, pipeline)
        pipeline._pin_current_chunk = types.MethodType(_refuse_scene_cut, pipeline)
        pipeline._zero_kv_data = types.MethodType(_refuse_scene_cut, pipeline)
        pipeline.kv_cache_pos = pipeline.kv_cache_neg = None       # an earlier cache is released; the next inference creates one
    return model


def uninstall(model, pipeline=None):
    """Restore the upstream method and, given the pipeline passed to `install`, its cache methods."""
    for block in model.blocks:
        attn = block.self_attn
        if hasattr(attn, "_zen_upstream_forward"):
            del attn.forward                 # the instance override; the class method is visible again
            del attn._zen_upstream_forward
    if pipeline is not None:
        for name in ("_initialize_kv_cache", "_pin_current_chunk", "_zero_kv_data"):
            if name in vars(pipeline):
                delattr(pipeline, name)
        pipeline.kv_cache_pos = pipeline.kv_cache_neg = None
    return model
