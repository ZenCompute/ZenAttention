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

"""ZenAttention: 4-bit attention computed directly on a stored key/value cache.

    KernelCache       the CUDA kernel (zen_attention.kernel; sources in csrc/)
    ReferenceCache    readable PyTorch reference of the same operator (zen_attention.reference)
    exact_attention   fp32 softmax attention, for comparisons

`ReferenceCache` needs PyTorch only.  `KernelCache` loads the binary in `zen_attention/_bin` on first
use; see `_bin/BUILD_INFO.txt` for the versions it requires.
"""
from .kernel import MAX_QUERIES, MAX_SLOTS, KernelCache
from .reference import ReferenceCache, exact_attention

__all__ = ["KernelCache", "ReferenceCache", "exact_attention", "MAX_QUERIES", "MAX_SLOTS"]
