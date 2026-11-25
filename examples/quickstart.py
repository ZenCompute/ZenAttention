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

"""Install check: write chunks, attend, and compare kernel, reference and exact attention.

    python examples/quickstart.py

Synthetic tensors in the geometry of Wan 2.1 1.3B streaming models (12 heads, head_dim 128, 1560
tokens per latent frame, 3 frames per chunk, window of 7 chunks).  Nine chunks are generated, so the
ring wraps: from chunk 7 on, the new chunk overwrites the oldest slot.  For some calls the script
also runs the PyTorch reference and exact fp32 attention over the same keys and prints

    kernel vs reference   relative L2 distance; small: both implement the same operator
    kernel vs exact       the quantisation error of the operator on this data
    ms / call             median time of one kernel call
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from zen_attention import KernelCache, ReferenceCache, exact_attention  # noqa: E402

HEADS, DIM, FRAME_LEN, FRAMES_PER_CHUNK, HISTORY_CHUNKS, CHUNKS = 12, 128, 1560, 3, 6, 9
TOKENS = FRAME_LEN * FRAMES_PER_CHUNK
COMPARE_AT = (1, 3, 6, 8)        # chunks at which reference and exact attention are evaluated


def synthetic_chunk(index, generator, device):
    """Queries, keys and values of one chunk: keys and values with a common mean per head and channel,
    queries correlated with the key at their own position (and, for every second chunk, with the key at
    the same position of the previous chunk), so that attention is moderately peaked."""
    shape = (TOKENS, HEADS, DIM)
    base = torch.randn(shape, generator=generator, device=device)
    drift = torch.randn(shape, generator=torch.Generator(device=device).manual_seed(1000 + index // 2), device=device)
    mean = torch.randn((1, HEADS, DIM), generator=torch.Generator(device=device).manual_seed(7), device=device)
    k = 0.6 * base + 0.6 * drift + 0.5 * mean + 0.5 * torch.randn(shape, generator=generator, device=device)
    q = 0.45 * base + 0.45 * drift + torch.randn(shape, generator=generator, device=device)
    v = torch.randn(shape, generator=generator, device=device) * (0.5 + torch.rand((1, HEADS, DIM), generator=generator, device=device))
    v = v + torch.randn((1, HEADS, DIM), generator=torch.Generator(device=device).manual_seed(8), device=device)
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def rel(x, ref):
    return ((x.float() - ref.float()).norm() / ref.float().norm()).item()


def main():
    device = torch.device("cuda")
    print(f"ZenAttention quickstart on {torch.cuda.get_device_name(device)}, PyTorch {torch.__version__}")
    generator = torch.Generator(device=device).manual_seed(0)
    kernel = KernelCache(HEADS, HISTORY_CHUNKS, FRAME_LEN, FRAMES_PER_CHUNK, seed=0, device=device)
    reference = ReferenceCache(HEADS, HISTORY_CHUNKS, FRAME_LEN, FRAMES_PER_CHUNK, seed=0)
    finished = []                # (k, v) of finished chunks, bf16: only needed for the exact comparison
    q, k, v = synthetic_chunk(0, generator, device)
    print(f"{'chunk':>5} {'history frames':>14} {'slot written':>12} {'kernel vs reference':>20} {'kernel vs exact':>16} "
          f"{'reference vs exact':>19} {'ms / call':>10}")
    for chunk in range(1, CHUNKS):
        # the previous chunk is finished: it enters the ring, taking the oldest slot once the ring is full
        slot = (chunk - 1) % HISTORY_CHUNKS
        kernel.write(k, v, slot)
        reference.write(k, v, slot)
        finished.append((k, v))
        q, k, v = synthetic_chunk(chunk, generator, device)

        out = kernel.attend(q, k, v, out_dtype=torch.float32)
        times = []
        for _ in range(20):
            torch.cuda.synchronize()
            start = time.perf_counter()
            kernel.attend(q, k, v)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1e3)
        ms = sorted(times)[len(times) // 2]
        assert kernel.history_frames() == reference.history_frames() == min(chunk, HISTORY_CHUNKS) * FRAMES_PER_CHUNK
        if chunk in COMPARE_AT:
            ref = reference.attend(q, k, v)
            window = finished[-HISTORY_CHUNKS:]
            exact = exact_attention(q, torch.cat([kk for kk, _ in window] + [k]), torch.cat([vv for _, vv in window] + [v]))
            cells = f"{rel(out, ref):>20.2e} {rel(out, exact):>16.2e} {rel(ref, exact):>19.2e}"
        else:
            cells = f"{'':>20} {'':>16} {'':>19}"
        print(f"{chunk:>5} {kernel.history_frames():>14} {slot:>12} {cells} {ms:>10.3f}")
    again = kernel.attend(q, k, v, out_dtype=torch.float32)
    print("deterministic (same inputs, same bits):", bool(torch.equal(out, again)))


if __name__ == "__main__":
    main()
