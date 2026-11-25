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

"""Python interface to the ZenAttention kernel (sources in `csrc/`, prebuilt binary in `_bin/`).

    from zen_attention import KernelCache

    cache = KernelCache(heads=12, slots=6, frame_len=1560, frames_per_chunk=3, seed=layer_index)
    cache.write(k_chunk, v_chunk, slot)       # once, when a chunk is finished
    out = cache.attend(q, k_cur, v_cur)       # every denoising step of the current chunk
    cache.drop(slot)                          # only if a slot must leave the history without being reused

What one call computes
----------------------
`attend` returns softmax attention of the current chunk's queries over the current chunk's own keys
and every cached frame:

  * current chunk (passed in at each call) and the last frame of the chunk written most recently:
    8-bit operands (INT8 queries and keys, FP8 attention weights and values);
  * all other cached frames: 4-bit operands (NVFP4 queries, keys, attention weights and values),
    read from the cache as stored.

All scores are normalised together.  The cache holds, per chunk, the NVFP4 keys and values, a few
floats of statistics per key, and for the newest frame an additional 8-bit copy.  `write` quantises
with statistics of that chunk only, so cached chunks never change when the window moves.  The exact
operator is documented and implemented in `zen_attention.reference`.

Tensors
-------
Model layout `[tokens, heads, 128]`, optionally with a leading batch dimension of size 1.  Any
floating dtype is accepted and converted to bfloat16, which is what the kernel reads; the result is
bfloat16 by default, float32 with `out_dtype=torch.float32`.  All tensors must live on the cache's
CUDA device.

  write   k, v          [frames_per_chunk * frame_len, heads, 128]   exactly one chunk
  attend  q             [n_queries, heads, 128]                       1 <= n_queries <= MAX_QUERIES
          k_cur, v_cur  [n_current, heads, 128]                       current chunk, any length >= 1
          result        [n_queries, heads, 128]

Slots (the ring contract)
-------------------------
The cache has `slots` chunk slots, numbered from 0.  The caller owns the mapping from chunks to slots:

  * `write(k, v, slot)` stores a chunk in a slot and makes it part of the history.  Writing to an
    occupied slot replaces its content: a sliding window is a ring in which the new chunk takes the
    slot of the oldest one.  Nothing else is touched.
  * `drop(slot)` removes a slot from the history.  The slot written last cannot be dropped.
  * A call attends to every occupied slot.  The slot written last is the "newest" chunk: its last
    frame is the 8-bit tier.  Slots that must stay forever (a "sink" chunk) are simply never
    overwritten.
  * A call needs at least one written chunk.  The first chunk of a rollout has no history and goes
    through an ordinary attention function (see `integrations/`).

Limits of the kernel
--------------------
  head_dim        128
  queries/call    at most MAX_QUERIES = 7168 (56 groups of 128; LongLive-2.0-5B issues 7040)
  slots           at most MAX_SLOTS = 8 (history of up to 8 chunks; the current chunk needs no slot)
  batch           1
  frame_len       any positive number of tokens (frames are padded internally to a multiple of 64)
  device          compute capability 12.0; versions in `_bin/BUILD_INFO.txt`
  threads         one call at a time per process (the per-call scratch memory is shared by all caches)

The geometries exercised in model rollouts are 12 heads with chunks of 3 frames of 1560 tokens
(Self-Forcing, LongLive-1.3B) and 24 heads with chunks of 8 frames of 880 tokens, 7040 queries per
call (LongLive-2.0-5B).  Other geometries (frame lengths from 37 to 1560 tokens, 1 to 5 frames per
chunk, 2 to 16 heads, current chunks and query counts that change between calls) were checked call
by call against the reference.

The rounding of the 4-bit attention weights is dithered with a fixed pseudo-random table derived from
`seed`.  Calls are deterministic: the same inputs and seed give the same bits.  Use a different seed
per layer so that layers do not share one pattern.
"""
import importlib.util
import os
import sys
import sysconfig

import torch

from .reference import dither_table

MAX_QUERIES = 7168
MAX_SLOTS = 8
HEAD_DIM = 128

_BIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_bin")
_binary = None


def load_binary():
    """Import the extension module (once): the one built for this Python by `build.sh`, else the prebuilt one.
    For the prebuilt module PyTorch must be the build listed in `_bin/BUILD_INFO.txt`; `import torch` has
    already loaded the libraries it links against."""
    global _binary
    if _binary is None:
        names = sorted(n for n in os.listdir(_BIN_DIR) if n.startswith("_zen_fp4.") and n.endswith(".so"))
        if not names:
            raise ImportError(f"no kernel module in {_BIN_DIR}; build it with build.sh")
        own = "_zen_fp4" + sysconfig.get_config_var("EXT_SUFFIX")
        if own in names:
            names = [own]
        spec = importlib.util.spec_from_file_location("_zen_fp4", os.path.join(_BIN_DIR, names[0]))
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except ImportError as error:
            raise ImportError(
                f"the ZenAttention kernel module could not be loaded with Python {sys.version.split()[0]} and "
                f"PyTorch {torch.__version__}; the prebuilt one needs the versions listed in "
                f"{_BIN_DIR}/BUILD_INFO.txt, for other versions run build.sh"
            ) from error
        assert (module.MAX_QUERIES, module.MAX_SLOTS, module.HEAD_DIM) == (MAX_QUERIES, MAX_SLOTS, HEAD_DIM)
        _binary = module
    return _binary


def _tokens(x, name):
    """-> contiguous bfloat16 [1, tokens, heads, 128] (the kernel's input format)"""
    if x.dim() == 3:
        x = x[None]
    if x.dim() != 4 or x.shape[0] != 1 or x.shape[-1] != HEAD_DIM:
        raise ValueError(f"{name}: expected [tokens, heads, {HEAD_DIM}] (batch size 1), got {tuple(x.shape)}")
    return x.to(torch.bfloat16).contiguous()


class KernelCache:
    """Ring cache of quantised chunks and the attention kernel that reads it.

    heads             attention heads
    slots             chunk slots (see the module docstring); at most MAX_SLOTS
    frame_len         tokens per latent frame
    frames_per_chunk  latent frames per chunk
    seed              seed of the dither table; use the layer index
    device            CUDA device
    """

    def __init__(self, heads, slots, frame_len, frames_per_chunk=3, seed=0, device="cuda"):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("the kernel runs on CUDA devices only")
        index = device.index if device.index is not None else torch.cuda.current_device()
        self.device = torch.device("cuda", index)
        self.heads, self.slots, self.frame_len, self.frames_per_chunk = heads, slots, frame_len, frames_per_chunk
        self.seed = seed
        self._cache = load_binary().Cache(heads, slots, frame_len, frames_per_chunk, index)
        self._dither = dither_table(seed, self.device)

    def write(self, k, v, slot):
        """Quantise one finished chunk into `slot` (keys and values after positional encoding, as
        the attention sees them).  Call once per chunk."""
        self._cache.write(_tokens(k, "k"), _tokens(v, "v"), slot)

    def drop(self, slot):
        """Remove `slot` from the history."""
        self._cache.drop(slot)

    def history_frames(self):
        """Number of cached frames a call attends to."""
        return self._cache.history_frames()

    def attend(self, q, k_cur, v_cur, out_dtype=torch.bfloat16):
        """Attention of the current chunk over itself and the cached history; same leading shape as `q`."""
        if out_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("out_dtype must be torch.bfloat16 or torch.float32")
        out = self._cache.attend(_tokens(q, "q"), _tokens(k_cur, "k_cur"), _tokens(v_cur, "v_cur"), self._dither,
                                 out_dtype == torch.bfloat16)
        return out if q.dim() == 4 else out[0]
