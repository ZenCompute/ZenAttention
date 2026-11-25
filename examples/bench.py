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

"""Micro-benchmark: time of one attention call against the number of cached frames.

    python examples/bench.py [--frame-len 1560] [--frames-per-chunk 3] [--heads 12] [--calls 50]

Random bf16 tensors (timing does not depend on the values).  For each history length the script
prints the median time of `KernelCache.attend` and, for orientation, of PyTorch's
`scaled_dot_product_attention` in bf16 over the same number of keys, and the time of one
`KernelCache.write` (paid once per chunk).  Run it on an otherwise idle GPU.
"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from zen_attention import MAX_SLOTS, KernelCache  # noqa: E402


def median_ms(fn, calls):
    for _ in range(5):
        fn()
    times = []
    for _ in range(calls):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return sorted(times)[len(times) // 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame-len", type=int, default=1560)
    parser.add_argument("--frames-per-chunk", type=int, default=3)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--calls", type=int, default=50)
    args = parser.parse_args()
    device = torch.device("cuda")
    tokens = args.frame_len * args.frames_per_chunk
    generator = torch.Generator(device=device).manual_seed(0)
    rand = lambda n: torch.randn((n, args.heads, 128), generator=generator, device=device).bfloat16()
    q, k, v = rand(tokens), rand(tokens), rand(tokens)
    print(f"ZenAttention bench on {torch.cuda.get_device_name(device)}, PyTorch {torch.__version__}: {tokens} queries, "
          f"{args.heads} heads, {args.frame_len} tokens per frame")
    print(f"{'history frames':>14} {'keys':>8} {'ZenAttention ms':>16} {'PyTorch bf16 SDPA ms':>21} {'ratio':>6} {'write ms':>9}")
    warm = KernelCache(args.heads, 1, args.frame_len, args.frames_per_chunk, device=device)   # first-call set-up
    warm.write(k, v, 0)
    warm.attend(q, k, v)
    del warm
    cache = KernelCache(args.heads, MAX_SLOTS, args.frame_len, args.frames_per_chunk, device=device)
    history_k, history_v = [], []
    for chunks in range(1, MAX_SLOTS + 1):
        hk, hv = rand(tokens), rand(tokens)
        torch.cuda.synchronize()
        start = time.perf_counter()
        cache.write(hk, hv, chunks - 1)
        torch.cuda.synchronize()
        write_ms = (time.perf_counter() - start) * 1e3
        history_k.append(hk)
        history_v.append(hv)
        zen = median_ms(lambda: cache.attend(q, k, v), args.calls)
        # the same attention in bf16: [1, heads, tokens, 128]
        qa = q.transpose(0, 1)[None]
        ka = torch.cat(history_k + [k]).transpose(0, 1)[None].contiguous()
        va = torch.cat(history_v + [v]).transpose(0, 1)[None].contiguous()
        sdpa = median_ms(lambda: F.scaled_dot_product_attention(qa, ka, va), max(5, args.calls // 5))
        print(f"{cache.history_frames():>14} {ka.shape[2]:>8} {zen:>16.3f} {sdpa:>21.3f} {sdpa / zen:>6.2f} {write_ms:>9.3f}")
        del ka, va


if __name__ == "__main__":
    main()
