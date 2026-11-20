"""ZenAttention: 4-bit attention computed directly on a stored key/value cache.

    KernelCache       the prebuilt CUDA kernel (zen_attention.kernel)
    ReferenceCache    readable PyTorch reference of the same operator (zen_attention.reference)
    exact_attention   fp32 softmax attention, for comparisons

`ReferenceCache` needs PyTorch only.  `KernelCache` loads the binary in `zen_attention/_bin` on first
use; see `_bin/BUILD_INFO.txt` for the versions it requires.
"""
from .kernel import MAX_QUERIES, MAX_SLOTS, KernelCache
from .reference import ReferenceCache, exact_attention

__all__ = ["KernelCache", "ReferenceCache", "exact_attention", "MAX_QUERIES", "MAX_SLOTS"]
