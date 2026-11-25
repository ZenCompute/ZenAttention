#!/bin/bash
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

# Build the kernel module zen_attention/_bin/_zen_fp4<suffix>.so from csrc/.
#
#   bash build.sh
#
#   PYTHON          interpreter with the PyTorch build to link against          (default: python)
#   CUDA_HOME       CUDA toolkit 12.8 or newer: nvcc with sm_120a, cuda_fp4.h   (default: /usr/local/cuda)
#   CUDA_HOME_ATTN  toolkit for the attention kernel object                     (default: $CUDA_HOME)
#
# The prebuilt binary in this repository was built with CUDA 12.8 (CUDA_HOME) and the nvcc / ptxas of CUDA 13.5
# for the attention kernel (CUDA_HOME_ATTN), against the PyTorch build named in zen_attention/_bin/BUILD_INFO.txt.
# The module uses PyTorch's C++ interface and has to be rebuilt for every other PyTorch or Python version.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=${PYTHON:-python}
CUDA=${CUDA_HOME:-/usr/local/cuda}
CUDA_ATTN=${CUDA_HOME_ATTN:-$CUDA}
NAME=_zen_fp4
SRC=$HERE/csrc
B=$HERE/build
OUT=$HERE/zen_attention/_bin

SITE=$($PY -c "import torch, os; print(os.path.dirname(os.path.dirname(torch.__file__)))")
PYINC=$($PY -c "import sysconfig; print(sysconfig.get_paths()['include'])")
PYLIB=$($PY -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))")
SUFFIX=$($PY -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
ABI=$($PY -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")

rm -rf "$B"; mkdir -p "$B" "$OUT"
cd "$SRC"
# keep absolute paths of this machine out of the module
MAPS="-ffile-prefix-map=$HERE/= -ffile-prefix-map=$SITE/= -ffile-prefix-map=$CUDA/=cuda/ -ffile-prefix-map=$CUDA_ATTN/=cuda/ -ffile-prefix-map=$PYINC/=python/"
XMAPS=""; for m in $MAPS; do XMAPS="$XMAPS -Xcompiler $m"; done
HALF="-U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ -U__CUDA_NO_BFLOAT16_CONVERSIONS__"
NVFLAGS="-O3 -std=c++17 --use_fast_math -Xcompiler -fPIC -Xcompiler -fvisibility=hidden -Xcompiler -g0 --threads=2 -Xptxas=-v -diag-suppress=174,177,550 -gencode arch=compute_120a,code=sm_120a"

# attention kernel
"$CUDA_ATTN/bin/nvcc" $NVFLAGS $XMAPS $HALF -I. -I"$CUDA_ATTN/include" -Xcompiler -idirafter -Xcompiler "$CUDA/include" \
  -c attention.cu -o "$B/attention.o" > "$B/nvcc_attention.log" 2>&1 || { grep -n -E "rror" "$B/nvcc_attention.log" | head -20; exit 1; }

# query preparation and cache-write kernels
"$CUDA/bin/nvcc" $NVFLAGS $XMAPS $HALF --expt-relaxed-constexpr -D_GLIBCXX_USE_CXX11_ABI=$ABI -I. -I"$CUDA/include" \
  -c prepare.cu -o "$B/prepare.o" > "$B/nvcc_prepare.log" 2>&1 || { grep -n -E "rror" "$B/nvcc_prepare.log" | head -20; exit 1; }

# Python binding
c++ -pthread -DNDEBUG -g0 -fwrapv -O3 -Wall -Wno-attributes -fPIC -fvisibility=hidden -std=c++17 $MAPS \
  -I. -I"$SITE/torch/include" -I"$SITE/torch/include/torch/csrc/api/include" -I"$CUDA/include" -I"$PYINC" \
  -D_GLIBCXX_USE_CXX11_ABI=$ABI -DTORCH_API_INCLUDE_EXTENSION_H -DTORCH_EXTENSION_NAME=$NAME \
  -c bindings.cpp -o "$B/bindings.o" > "$B/cxx_bindings.log" 2>&1 || { grep -n -E "rror" "$B/cxx_bindings.log" | head -20; exit 1; }

cd "$B"
c++ -pthread -shared -Wl,--as-needed -Wl,--exclude-libs,ALL bindings.o prepare.o attention.o \
  -L"$SITE/torch/lib" -L"$CUDA/lib64" -L"$PYLIB" -lc10 -ltorch -ltorch_cpu -ltorch_python -lcudart -lc10_cuda -ltorch_cuda \
  -o "$NAME$SUFFIX"
strip --strip-unneeded -R .comment "$NAME$SUFFIX"
cp "$NAME$SUFFIX" "$OUT/"
ls -la "$OUT/$NAME$SUFFIX"
sha256sum "$OUT/$NAME$SUFFIX"
