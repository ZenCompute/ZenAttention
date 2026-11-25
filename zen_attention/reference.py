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

"""Readable PyTorch reference of the ZenAttention operator.

The reference states, in ordinary float tensors, what the prebuilt kernel computes: which numbers are
quantised, to what format, and which corrections are applied.  It is slow (it materialises every score;
a few seconds per call on a GPU at Self-Forcing's size) and is meant for study and for checking the
kernel's output.

Agreement with the kernel: with the default `dither="table"` the reference makes the same rounding
decisions as the binary, and the two outputs differ by about 1e-4 in relative L2 norm on tensors
captured from Self-Forcing (`examples/quickstart.py` prints the same comparison on synthetic tensors).
The remainder comes from float rounding, which occasionally moves a value across a rounding boundary.

Layout convention, as in the models: tensors are `[tokens, heads, head_dim]` (a leading batch
dimension of size 1 is accepted).  A *chunk* is `frames_per_chunk` latent frames of `frame_len`
tokens each.

The operator
------------
One call computes softmax attention of the current chunk's queries over three groups of keys that share
one normalisation:

  8-bit tier   the current chunk and the newest cached frame.  Queries and keys are INT8, attention
               weights and values are FP8 (E4M3).
  4-bit tier   every older cached frame.  Queries, keys, attention weights and values are NVFP4:
               4-bit E2M1 codes with one E4M3 scale per block of 16 elements.

Cached chunks are quantised once, when they are written (`ReferenceCache.write`), with statistics of
that chunk only.  A call never re-quantises history.

Corrections of the 4-bit tier
-----------------------------
  mean/residual split   only the residual k - mean(chunk) is quantised; the product with the mean is
                        added back exactly, and the queries are centred by the mean of their group of
                        128 with the same exact compensation.
  de-shrink             a quantised vector x4 is on average shorter than x along x.  Scores are divided
                        by the slopes <q4, q>/<q, q> and <k4, k>/<k, k>.
  variance correction   quantisation noise of variance s^2 in a score raises exp(score) by exp(s^2/2)
                        on average; s^2/2 is subtracted, with s^2 taken from the realised error norms.
  dithered weights      before the 4-bit weights are rounded, a pseudo-random offset of up to half the
                        smallest code step is added.  For weights below 2 code units (of at most 6)
                        this is stochastic rounding: small weights survive in expectation instead of
                        all rounding to zero.
  value gain            one factor per channel and chunk, sum(v^2)/sum(v*Q(v)) with Q(v) the quantised
                        values, undoes their shrinkage.

The kernel also normalises each row by the sum of the *rounded* weights, in both tiers, and the
reference does the same because the binary does.  It is not listed as a correction: using the sum of
the unrounded weights instead rescales an output row by a factor within about half a percent of one,
and in our rollouts that change alone had no measurable effect.
"""
import math

import torch

LOG2E = 1.4426950408889634
# largest E2M1 magnitude times largest E4M3 scale: the tensor-level scale of an NVFP4 operand maps
# its largest magnitude onto this number
NVFP4_RANGE = 6.0 * 448.0
E4M3_MAX = 448.0
# Scales are formed by multiplying with the reciprocal constant, as the kernel does: dividing instead
# changes the last bit of some scales, and with it the rounding of elements that sit exactly between
# two codes.
INV_NVFP4_RANGE = 1.0 / NVFP4_RANGE
QUERY_GROUP = 128      # queries are centred by the mean of their group of 128
STAT_BLOCK = 64        # query statistics of the variance correction are averaged over 64 queries
KEY_BLOCK = 64         # keys are processed in blocks of 64; the softmax maximum is updated per block
INT8_QUERY_BLOCK = 16  # one INT8 scale per 16 queries


# ----------------------------------------------------------------------------------------------
# number formats

def round_e2m1(x):
    """Nearest value of the 4-bit float E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6} (signed, ties to the
    even code, saturating)."""
    a = x.abs()
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    return torch.sign(x) * (torch.round(a / step) * step).clamp(max=6.0)


def round_e4m3(x):
    """Nearest value of the 8-bit float E4M3 grid (3 mantissa bits, exponents 2^-6 .. 2^8,
    subnormal step 2^-9, saturating at 448)."""
    a = x.abs()
    exponent = (torch.frexp(a).exponent - 1).clamp(-6, 8)
    step = torch.ldexp(torch.ones_like(a), exponent - 3)
    return torch.sign(x) * (torch.round(a / step) * step).clamp(max=E4M3_MAX)


def quantize_nvfp4(x, tensor_scale):
    """NVFP4 along the last dimension, which must hold one block of 16 elements: an E4M3 block scale
    (relative to `tensor_scale`) and sixteen E2M1 codes.  Returns the dequantised values."""
    amax = x.abs().amax(-1, keepdim=True)
    # (tensor / tensor is an exactly rounded division on every device; tensor / python number is not)
    step = round_e4m3(amax / torch.full_like(amax, 6.0) / tensor_scale) * tensor_scale
    safe = torch.where(step > 0, step, torch.ones_like(step))
    return torch.where(step > 0, round_e2m1(x / safe) * step, torch.zeros_like(x))


# INT8 ties.  An element equal to exactly half the maximum of its block has the code 63.5.  The kernel
# multiplies by a fast reciprocal of the scale, and whether such a tie becomes 63 or 64 depends only on
# the mantissa of the block maximum.  Bit i of this constant records the kernel's result on compute
# capability 12.0 for the mantissa (128 + i) / 128 (bf16 maxima have 128 possible mantissas): set
# means 64.  Round-to-even would give 64 for all of them; the kernel does for 112.
INT8_TIE_TO_64 = 0xffecffff7f5dfffffffcfffdfe33fff7


def quantize_int8(x, dims):
    """Symmetric INT8 with one scale for the elements spanned by `dims`: codes round(127 x / max|x|).
    Returns dequantised values."""
    amax = x.abs().amax(dims, keepdim=True)
    safe = torch.where(amax > 0, amax, torch.ones_like(amax))
    codes = torch.round(x.double() * 127.0 / safe.double()).to(x.dtype)        # exact quotient
    to_64 = torch.tensor([(INT8_TIE_TO_64 >> i) & 1 for i in range(128)], dtype=torch.bool, device=x.device)
    mantissa = ((torch.frexp(safe).mantissa * 256).long() - 128).clamp(0, 127)
    tie = (x.abs() * 2 == amax) & (amax > 0)
    codes = torch.where(tie & ~to_64[mantissa], torch.sign(x) * 63, codes)
    return codes * (safe * (1.0 / 127.0))


def _blocks(x, size, dim):
    """Split dimension `dim` into blocks of `size` (zero padded): [..., n, ...] -> [..., n/size, size, ...]."""
    n = x.shape[dim]
    pad = (-n) % size
    if pad:
        shape = list(x.shape)
        shape[dim] = pad
        x = torch.cat([x, x.new_zeros(shape)], dim)
    return x.unflatten(dim, (-1, size))


def _block_mean(x, size):
    """Mean over consecutive blocks of `size` along the last dimension (the last block may be short)."""
    n = x.shape[-1]
    count = _blocks(torch.ones(n, device=x.device), size, 0).sum(-1)
    return _blocks(x, size, -1).sum(-1) / count


# ----------------------------------------------------------------------------------------------
# dither

def dither_table(seed=0, device="cpu"):
    """The 64 x 34 table of offsets handed to the kernel: d = 1/4 - u/2 with u uniform in [0, 1)
    (32 columns are used, two pad the row)."""
    u = torch.rand(64, 32, generator=torch.Generator().manual_seed(1234 + seed))
    return (0.25 - torch.cat([u / 2, torch.zeros(64, 2)], 1)).to(device).contiguous()


def dither_offsets(table, rows, n_keys, head):
    """Offsets the kernel adds for queries `rows` (absolute indices), the first `n_keys` positions of
    the 4-bit tier and head `head`: a fixed pattern over the table that repeats with period 64 in
    the query index and shifts with the key block and the head.  -> [len(rows), n_keys]"""
    i = rows.long()[:, None]
    j = torch.arange(n_keys, device=rows.device)[None]
    block, pos = j // KEY_BLOCK, j % KEY_BLOCK
    row = (32 * ((i // 16) % 4) + 4 * (i % 8) + (pos // 8) % 4 + 7 * block + 13 * head) % 64
    col = 16 * (pos // 32) + 4 * ((pos // 2) % 4) + 2 * ((i // 8) % 2) + pos % 2
    return table[row, col]


# ----------------------------------------------------------------------------------------------
# exact attention, for comparison

@torch.no_grad()
def exact_attention(q, k, v):
    """fp32 softmax attention.  q [Lq, H, D], k, v [Lk, H, D] -> [Lq, H, D]."""
    q, k, v = _tokens(q), _tokens(k), _tokens(v)
    out = []
    for h in range(q.shape[1]):                                  # one head at a time: the scores are large
        scores = q[:, h].float() @ k[:, h].float().T / math.sqrt(q.shape[-1])
        out.append(torch.softmax(scores, -1) @ v[:, h].float())
    return torch.stack(out, 1)


def _tokens(x):
    """[1, tokens, H, D] or [tokens, H, D] -> [tokens, H, D]"""
    if x.dim() == 4:
        assert x.shape[0] == 1, "batch size 1 only"
        x = x[0]
    assert x.dim() == 3, "expected [tokens, heads, head_dim]"
    return x


def _bf16(x):
    """The kernel reads bfloat16: inputs are rounded to bfloat16 and then handled as fp32."""
    return _tokens(x).to(torch.bfloat16).float()


# ----------------------------------------------------------------------------------------------
class ReferenceCache:
    """Reference of the ring cache: same methods as the kernel object (`write`, `drop`, `attend`,
    `history_frames`), state kept as float tensors.

    slots             number of chunk slots.  A slot is written once per chunk and read until it is
                      dropped or overwritten; the caller decides which slot a chunk goes to.
    frame_len         tokens per latent frame
    frames_per_chunk  latent frames per chunk
    seed              seed of the dither table (one per layer in the integrations)
    dither            "table": the kernel's table and pattern (same rounding decisions as the binary);
                      "iid": independent uniform offsets (the plain statement of the method);
                      "none": round to nearest.
    """

    def __init__(self, heads, slots, frame_len, frames_per_chunk=3, seed=0, dither="table"):
        assert dither in ("table", "iid", "none")
        self.heads, self.slots, self.frame_len, self.frames_per_chunk = heads, slots, frame_len, frames_per_chunk
        self.seed, self.dither = seed, dither
        self._chunks = {}        # slot -> quantised chunk
        self._newest = None      # slot written last: its last frame is the 8-bit tier
        self._tier8 = None       # 8-bit state of that frame
        self._table = None
        self._generator = None

    # -- write: once per finished chunk ---------------------------------------------------------
    @torch.no_grad()
    def write(self, k, v, slot):
        """Quantise the keys and values of one finished chunk, [frames_per_chunk * frame_len, H, D]."""
        assert 0 <= slot < self.slots
        k, v = _bf16(k).transpose(0, 1), _bf16(v).transpose(0, 1)                             # [H, T, D]
        H, T, D = k.shape
        F, L = self.frames_per_chunk, self.frame_len
        assert H == self.heads and T == F * L and D % 16 == 0

        # keys: mean/residual split, NVFP4 on the residual with blocks of 16 channels
        k_mean = k.mean(1)                                                     # [H, D]
        k_res = k - k_mean[:, None]
        k_scale = (2 * k.abs().amax((1, 2)) * INV_NVFP4_RANGE).clamp_min(1e-12)   # bound of |k - mean|
        k4 = quantize_nvfp4(k_res.unflatten(-1, (-1, 16)), k_scale[:, None, None, None]).flatten(-2)
        dot, norm = (k4 * k_res).sum(-1), k_res.pow(2).sum(-1)                 # [H, T]
        ok = (dot > 0) & (norm > 1e-20)
        k_deshrink = torch.where(ok, norm / torch.where(ok, dot, torch.ones_like(dot)), torch.ones_like(dot))
        k4_sq = k4.pow(2).sum(-1) / D ** 2                                     # |k4|^2 / D^2
        k_err_sq = (k4 - k_res).pow(2).sum(-1) / D ** 2                        # |k4 - k|^2 / D^2

        # values: NVFP4 with blocks of 16 consecutive tokens of one channel (blocks restart at each
        # frame), then one gain per channel for the whole chunk
        v_scale = (v.abs().amax((1, 2)) * INV_NVFP4_RANGE).clamp_min(1e-12)
        v_blocks = _blocks(v.unflatten(1, (F, L)), 16, 2)                      # [H, F, L/16, 16, D]
        values4 = quantize_nvfp4(v_blocks.transpose(-1, -2), v_scale[:, None, None, None, None]).transpose(-1, -2)
        values4 = values4.flatten(2, 3)[:, :, :L].flatten(1, 2)                          # [H, T, D]
        vv, vq = v.pow(2).sum(1), (v * values4).sum(1)                              # [H, D]
        gain = torch.where(vq > 1e-30, vv / vq.clamp_min(1e-30), torch.ones_like(vv))

        self._chunks[slot] = dict(k_mean=k_mean, k4=k4, k_deshrink=k_deshrink, k4_sq=k4_sq, k_err_sq=k_err_sq,
                                  values4=values4 * gain[:, None])

        # 8-bit tier of the chunk's last frame: INT8 keys (minus that frame's mean, one scale per
        # block of 64 keys), E4M3 values with one scale per channel.  The value scale leaves a factor
        # 8 of headroom because the next current chunk is quantised with it as well.
        k_last, v_last = k[:, -L:], v[:, -L:]
        k_mean8 = k_last.mean(1)
        v_max = v.abs().amax(1)                                                # [H, D]
        v_scale8 = 8.0 * torch.maximum(v_max, v_max.amax(-1, keepdim=True) / 16).clamp_min(1e-20) * (1.0 / E4M3_MAX)
        k8 = quantize_int8(_blocks(k_last - k_mean8[:, None], KEY_BLOCK, 1), (2, 3)).flatten(1, 2)[:, :L]
        values8 = round_e4m3(v_last / v_scale8[:, None]) * v_scale8[:, None]
        self._tier8 = dict(k_mean=k_mean8, k8=k8, values8=values8, v_scale=v_scale8)
        self._newest = slot

    def drop(self, slot):
        """Remove a slot from the history (the slot written last cannot be dropped)."""
        assert 0 <= slot < self.slots and slot != self._newest
        self._chunks.pop(slot, None)

    def history_frames(self):
        return len(self._chunks) * self.frames_per_chunk

    def _segments(self):
        """Cached chunks in the order the kernel visits them (round the ring, ending with the slot
        written last) and the number of leading frames each contributes to the 4-bit tier."""
        order = [(self._newest + i) % self.slots for i in range(1, self.slots + 1)]
        segments = [(s, self.frames_per_chunk - (s == self._newest)) for s in order if s in self._chunks]
        return [(s, frames) for s, frames in segments if frames > 0]

    def _dither(self, rows, n_keys, head, device):
        if self.dither == "none":
            return 0.0
        if self.dither == "iid":
            if self._generator is None:
                self._generator = torch.Generator().manual_seed(1234 + self.seed)
            return (0.25 - torch.rand(len(rows), n_keys, generator=self._generator) / 2).to(device)
        if self._table is None or self._table.device != device:
            self._table = dither_table(self.seed, device)
        return dither_offsets(self._table, rows, n_keys, head)

    # -- attend: one call -------------------------------------------------------------------------
    @torch.no_grad()
    def attend(self, q, k_cur, v_cur, rows_per_step=512):
        """Attention of the current chunk's queries over [current chunk, cached history].
        q [Lq, H, D], k_cur, v_cur [Lc, H, D] -> [Lq, H, D] fp32."""
        assert self._newest is not None, "no history: write a chunk first"
        batched = q.dim() == 4
        q = _bf16(q).transpose(0, 1)                                           # [H, Lq, D]
        kc, vc = _bf16(k_cur).transpose(0, 1), _bf16(v_cur).transpose(0, 1)
        H, Lq, D = q.shape
        L, t8 = self.frame_len, self._tier8
        sm = D ** -0.5
        pad_keys = (-L) % KEY_BLOCK

        # ---- 8-bit tier operands ----
        q8 = quantize_int8(_blocks(q, INT8_QUERY_BLOCK, 1), (2, 3)).flatten(1, 2)[:, :Lq]
        kc8 = quantize_int8(_blocks(kc, KEY_BLOCK, 1), (2, 3)).flatten(1, 2)      # current chunk: no mean removed
        vc8 = round_e4m3(_blocks(vc, KEY_BLOCK, 1).flatten(1, 2) / t8["v_scale"][:, None]) * t8["v_scale"][:, None]
        cur_valid = torch.arange(kc8.shape[1], device=q.device) < kc.shape[1]

        # ---- 4-bit tier query operands ----
        # centring by the mean of each group of 128 queries.  The mean itself is represented by four
        # NVFP4 terms (residual quantisation), so that centring and compensation use the same vector.
        groups = _blocks(q, QUERY_GROUP, 1)                                    # [H, G, 128, D]
        count = _blocks(torch.ones(Lq, device=q.device), QUERY_GROUP, 0).sum(-1)
        mean = groups.sum(2) / count[None, :, None]                            # [H, G, D]
        mean_scale = mean.abs().amax(-1).clamp_min(1e-30) * INV_NVFP4_RANGE        # [H, G]
        q_mean, rest = torch.zeros_like(mean), mean
        for _ in range(4):
            term = quantize_nvfp4(rest.unflatten(-1, (-1, 16)), mean_scale[..., None, None]).flatten(-2)
            q_mean, rest = q_mean + term, rest - term
        group_of = torch.arange(Lq, device=q.device) // QUERY_GROUP
        q_res = q - q_mean[:, group_of]
        q_scale = _blocks(q_res.abs().amax(-1), QUERY_GROUP, 1).amax(-1).clamp_min(1e-30) * INV_NVFP4_RANGE   # [H, G]
        q4 = quantize_nvfp4(q_res.unflatten(-1, (-1, 16)), q_scale[:, group_of, None, None]).flatten(-2)
        dot, norm = (q4 * q_res).sum(-1), q_res.pow(2).sum(-1)
        ok = (dot > 0) & (norm > 1e-20)
        q_slope = torch.where(ok, dot / norm.clamp_min(1e-20), torch.ones_like(dot))          # [H, Lq]
        # statistics of the variance correction, averaged over blocks of 64 queries
        block_of = torch.arange(Lq, device=q.device) // STAT_BLOCK
        slope_blk = _block_mean(q_slope, STAT_BLOCK)[:, block_of]
        q_err_sq = _block_mean((q4 - q_res).pow(2).sum(-1), STAT_BLOCK)[:, block_of]
        q_sq = _block_mean(q.pow(2).sum(-1), STAT_BLOCK)[:, block_of]

        segments = self._segments()
        out = torch.empty(H, Lq, D, device=q.device)
        for h in range(H):
            # keys and values of the 4-bit tier in visiting order, each frame padded to whole blocks
            k4, values4, k_deshrink, k4_sq, k_err_sq, mean_term, valid4 = [], [], [], [], [], [], []
            for slot, frames in segments:
                c = self._chunks[slot]
                n = frames * L
                pad = lambda x: _blocks(x[h, :n].unflatten(0, (frames, L)), KEY_BLOCK, 1).flatten(0, 2)
                k4.append(pad(c["k4"])); values4.append(pad(c["values4"]))
                k_deshrink.append(pad(c["k_deshrink"])); k4_sq.append(pad(c["k4_sq"])); k_err_sq.append(pad(c["k_err_sq"]))
                valid4.append(pad(torch.ones_like(c["k4_sq"])) > 0)
                mean_term.append((sm * (q[h] @ c["k_mean"][h]))[:, None].expand(-1, k4[-1].shape[0]))
            n4 = sum(x.shape[0] for x in k4)
            if n4:
                k4, values4, k_deshrink, k4_sq, k_err_sq, valid4 = (torch.cat(x) for x in (k4, values4, k_deshrink, k4_sq, k_err_sq, valid4))
                mean_term = torch.cat(mean_term, 1)
                # compensation of the query centring, <group mean, k4>, kept in half precision
                centre = (sm * k_deshrink * (q_mean[h] @ k4.T)).half().float()             # [G, n4]
            # keys and values of the 8-bit tier: current chunk, then the newest cached frame
            new_valid = torch.arange(L + pad_keys, device=q.device) < L
            k8 = torch.cat([kc8[h], _blocks(t8["k8"][h], KEY_BLOCK, 0).flatten(0, 1)])
            values8 = torch.cat([vc8[h], _blocks(t8["values8"][h], KEY_BLOCK, 0).flatten(0, 1)])
            valid8 = torch.cat([cur_valid, new_valid])
            n_cur = kc8.shape[1]

            for r0 in range(0, Lq, rows_per_step):
                rows = torch.arange(r0, min(r0 + rows_per_step, Lq), device=q.device)
                # scores in base-2 logarithm units
                s8 = sm * (q8[h, rows] @ k8.T)
                s8[:, n_cur:] += sm * (q[h, rows] @ t8["k_mean"][h])[:, None]              # newest frame: + <q, mean>
                s8 = (LOG2E * s8).masked_fill(~valid8, -math.inf)
                scores = [s8]
                if n4:
                    slope = q_slope[h, rows, None]
                    s4 = sm * k_deshrink * (q4[h, rows] @ k4.T) / slope                    # de-shrunk <q4, k4>
                    variance = q_err_sq[h, rows, None] * k4_sq + q_sq[h, rows, None] * k_err_sq
                    s4 = s4 + (slope_blk[h, rows, None] / slope) * (centre[group_of[rows]] - 0.5 * variance)
                    s4 = s4 + mean_term[rows]                                              # + <q, chunk key mean>
                    scores.append((LOG2E * s4).masked_fill(~valid4, -math.inf))
                scores = torch.cat(scores, 1).unflatten(1, (-1, KEY_BLOCK))                 # [rows, blocks, 64]

                # joint normalisation: weights of a block are taken relative to the running maximum
                # of the row over the blocks visited so far, and rescaled to the final maximum
                running_max = scores.amax(-1).cummax(1).values
                p = torch.exp2(scores - running_max[..., None])
                rescale = torch.exp2(running_max - running_max[:, -1:])[..., None]
                n8_blocks = k8.shape[0] // KEY_BLOCK
                w8 = round_e4m3(p[:, :n8_blocks] * E4M3_MAX) / E4M3_MAX                    # 8-bit weights: E4M3
                weights = [(w8 * rescale[:, :n8_blocks]).flatten(1)]
                if n4:
                    # 4-bit weights: NVFP4 with blocks of 16 keys, dither before rounding
                    p4 = p[:, n8_blocks:].unflatten(-1, (-1, 16))                          # [rows, blocks, 4, 16]
                    step = round_e4m3(p4.amax(-1, keepdim=True) * E4M3_MAX) / NVFP4_RANGE
                    y = torch.where(step > 0, p4 / torch.where(step > 0, step, torch.ones_like(step)), torch.zeros_like(p4))
                    y = y.flatten(1) + self._dither(rows, n4, h, q.device)
                    w4 = round_e2m1(y).clamp_min(0).view_as(p4) * step
                    weights.append((w4.flatten(2) * rescale[:, n8_blocks:]).flatten(1))
                weights = torch.cat(weights, 1)
                values = torch.cat([values8, values4]) if n4 else values8
                # numerator and denominator both from the rounded weights, as in the kernel
                out[h, rows] = (weights @ values) / weights.sum(-1, keepdim=True)
        out = out.transpose(0, 1)
        return out[None] if batched else out
