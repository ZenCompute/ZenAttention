/*
 * Copyright (c) 2026 by ZenAttention team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// ZenAttention, preparation kernels (NVIDIA Blackwell, sm_120a).
//
//   per call   prepare_kernel      ONE launch: every query-side operand (centring by the query-group mean, per-group
//                                  scale, NVFP4 and INT8 quantisation, shrinkage slope alpha_i, block statistics
//                                  for the variance correction, the rank-1 offsets q . kmean of the newest frame and
//                                  of every cached chunk) and the 8-bit tiles of the current chunk's keys and values.
//              group_mean_kernel   ONE launch: G[g][j] = sm * qm_g . k4_j / beta_j for the FP4 stages, on the
//                                  NVFP4 tensor core, straight from the cached FP4 key records (the group means
//                                  are four FP4 limbs).
//   per chunk  write_stats / write_scales / write_records / write_gains (+ prepare_kernel for the newest frame's
//                                  8-bit record): the cache records of one finished chunk, written once into the
//                                  preallocated ring.
//
// NVFP4 quantisation: E4M3 block scale = nearest(amax16 / 6 / g) for a tensor scale g, E2M1 codes rounded to
// nearest even.  The rule and the record layouts follow Anemoi's microscaling preparation and SageAttention3
// (Apache-2.0); see NOTICE at the repository root.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cstdint>

#include "zen_attention.h"

namespace zen {
namespace {

constexpr float kLog2e = 1.44269504088896340736f;
constexpr float kPGlobal = 6.0f * 448.0f;
using bf16 = __nv_bfloat16;

__device__ __forceinline__ float2 ld2(const bf16* p) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
}
__device__ __forceinline__ uint8_t encode_e2m1_pair(float low, float high, float dequant) {
  if (dequant == 0.0f) return 0U;
  return __nv_cvt_float2_to_fp4x2(make_float2(__fdiv_rn(low, dequant), __fdiv_rn(high, dequant)), __NV_E2M1,
                                  cudaRoundNearest);
}
__device__ __forceinline__ float decode_e4m3(uint8_t bits) {
  __nv_fp8_e4m3 value;
  value.__x = bits;
  return static_cast<float>(value);
}
__device__ __forceinline__ uint8_t nv_scale_bits(float amax, float global_scale) {
  return __nv_cvt_float_to_fp8(__fdiv_rn(__fdiv_rn(amax, 6.0f), global_scale), __NV_SATFINITE, __NV_E4M3);
}
// E2M1 nibble -> value: magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6}, bit 3 = sign
__device__ __forceinline__ float e2m1_val(uint32_t nib) {
  const float m = 0.5f * static_cast<float>((0xC8643210u >> ((nib & 7u) * 4u)) & 15u);
  return (nib & 8u) ? -m : m;
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffU, v, d);
  return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, d));
  return v;
}

// ------------------------------------------------------------------------------------------
// Per call.  grid (ngrp + ncs, H), 512 threads.
//   x < ngrp : one group of 128 queries.  Warp w owns rows 8w..8w+7 (kept in registers), lane l
//              owns channels 4l..4l+3.
//   x >= ngrp: one 64-key stage of the 8-bit key/value block.  Thread = (key, 16-channel chunk).
__global__ __launch_bounds__(512, 2) void prepare_kernel(const PrepArgs a) {
  __shared__ __align__(16) uint8_t sh[8192];  // q: per-warp column sums [16][128]; cur: the V8 tile
  __shared__ float sh_mean[128];
  __shared__ float sh_w[16][2];
  __shared__ float sh_b[16][4];
  __shared__ float sh_g[4];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int head = blockIdx.y, H = a.heads;
  if (static_cast<int>(blockIdx.x) < a.ngrp) {
    const int grp = blockIdx.x, row0 = grp * 128, lq_pad = a.lq_pad, nrowf = 2 + a.nslots;
    const int nvalid = max(0, min(128, a.qo_len - row0));
    const bf16* q = reinterpret_cast<const bf16*>(a.q);
    float (*part)[128] = reinterpret_cast<float (*)[128]>(sh);
    float x[8][4];
    float sum[4] = {0.f, 0.f, 0.f, 0.f};
    float rawmax = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int r = warp * 8 + k;
      float2 lo = make_float2(0.f, 0.f), hi = lo;
      if (r < nvalid) {
        const bf16* p = q + (static_cast<int64_t>(row0 + r) * H + head) * 128 + lane * 4;
        lo = ld2(p);
        hi = ld2(p + 2);
      }
      x[k][0] = lo.x; x[k][1] = lo.y; x[k][2] = hi.x; x[k][3] = hi.y;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        sum[c] += x[k][c];
        rawmax = fmaxf(rawmax, fabsf(x[k][c]));
      }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) part[warp][lane * 4 + c] = sum[c];
    rawmax = wmax(rawmax);
    if (lane == 0) sh_w[warp][1] = rawmax;
    __syncthreads();
    // Group mean (fixed summation order) as four NVFP4 limbs: residual quantisation with one tensor
    // scale per group, so that G = qm . k4 runs on the FP4 tensor core straight from the cached K
    // records.  The centring subtracts exactly the sum of the limbs (relative residual ~1e-4).
    float gm = 0.f;
    if (tid < 128) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) s += part[w][tid];
      gm = nvalid > 0 ? s / static_cast<float>(nvalid) : 0.f;
      const float am = wmax(fabsf(gm));
      if (lane == 0) sh_g[warp] = am;
    }
    __syncthreads();
    if (a.center != nullptr) {
      if (tid < 128) sh_mean[tid] = a.center[head * 128 + tid];  // optional: one fixed centring vector per head
    } else if (tid < 128) {
      const float qgm = fmaxf(fmaxf(fmaxf(sh_g[0], sh_g[1]), fmaxf(sh_g[2], sh_g[3])), 1e-30f) / kPGlobal;
      if (tid == 0) a.qgm[head * kQmGroups + grp] = qgm;
      float res = gm;
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        float a16 = fabsf(res);
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) a16 = fmaxf(a16, __shfl_xor_sync(0xffffffffU, a16, d));
        const uint8_t sc = nv_scale_bits(a16, qgm);
        const float dq = decode_e4m3(sc) * qgm;
        const float other = __shfl_xor_sync(0xffffffffU, res, 1);
        const uint32_t byte = (lane & 1) ? encode_e2m1_pair(other, res, dq) : encode_e2m1_pair(res, other, dq);
        const int64_t row = static_cast<int64_t>(head) * kQmRows + ((l / 2) * kQmTiles + grp / 8) * 16 + grp % 8 + 8 * (l % 2);
        if ((lane & 1) == 0) a.qml[row * 64 + tid / 2] = static_cast<uint8_t>(byte);
        if ((tid & 15) == 0) a.qmls[row * 8 + tid / 16] = sc;
        res -= e2m1_val((lane & 1) ? byte >> 4 : byte & 15u) * dq;
      }
      sh_mean[tid] = gm - res;
    }
    __syncthreads();
    float mu[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) mu[c] = sh_mean[lane * 4 + c];
    float amax = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (warp * 8 + k < nvalid)
#pragma unroll
        for (int c = 0; c < 4; ++c) amax = fmaxf(amax, fabsf(x[k][c] - mu[c]));
    amax = wmax(amax);
    if (lane == 0) sh_w[warp][0] = amax;
    __syncthreads();
    float gmax = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) gmax = fmaxf(gmax, sh_w[w][0]);
    const float qg = fmaxf(gmax, 1e-30f) / kPGlobal;
    if (tid == 0) a.qg[head * a.ngrp + grp] = qg;
    const float tmax = fmaxf(sh_w[warp & ~1][1], sh_w[warp | 1][1]);  // int8 scale per 16-row tile
    const float qs = tmax > 0.f ? tmax / 127.f : 1.f;
    const float qinv = 1.f / qs;
    const float sml = a.sm_scale * kLog2e;
    if (lane == 0 && (warp & 1) == 0) a.ss8[head * (lq_pad / 16) + row0 / 16 + warp / 2] = qs * sml;

    float bs[4] = {0.f, 0.f, 0.f, 0.f};
    const int64_t obase = static_cast<int64_t>(head) * lq_pad + row0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int r = warp * 8 + k;
      const bool valid = r < nvalid;
      float xc[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) xc[c] = valid ? x[k][c] - mu[c] : 0.f;
      float am = fmaxf(fmaxf(fabsf(xc[0]), fabsf(xc[1])), fmaxf(fabsf(xc[2]), fabsf(xc[3])));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffU, am, 1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffU, am, 2));
      const uint8_t sc = nv_scale_bits(am, qg);
      const float dq = decode_e4m3(sc) * qg;
      const uint32_t b0 = encode_e2m1_pair(xc[0], xc[1], dq), b1 = encode_e2m1_pair(xc[2], xc[3], dq);
      *reinterpret_cast<uint16_t*>(a.q4 + (obase + r) * 64 + lane * 2) = static_cast<uint16_t>(b0 | (b1 << 8));
      if ((lane & 3) == 0) a.q4s[(obase + r) * 8 + lane / 4] = sc;
      const float v4[4] = {e2m1_val(b0 & 15u) * dq, e2m1_val(b0 >> 4) * dq, e2m1_val(b1 & 15u) * dq,
                           e2m1_val(b1 >> 4) * dq};
      float s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s1 += v4[c] * xc[c];
        s2 += xc[c] * xc[c];
        s3 += (v4[c] - xc[c]) * (v4[c] - xc[c]);
        s4 += x[k][c] * x[k][c];
      }
      s1 = wsum(s1); s2 = wsum(s2); s3 = wsum(s3); s4 = wsum(s4);
      const float alpha = (s2 > 1e-20f && s1 > 0.f) ? s1 / s2 : 1.f;
      if (lane == 0) a.rowf[static_cast<int64_t>(head) * nrowf * lq_pad + row0 + r] = valid ? sml * qg / alpha : 0.f;
      if (valid) {
        bs[0] += alpha; bs[1] += s3; bs[2] += s4; bs[3] += 1.f;
      }
      *reinterpret_cast<char4*>(a.q8 + (obase + r) * 128 + lane * 4) =
          make_char4(static_cast<signed char>(__float2int_rn(x[k][0] * qinv)),
                     static_cast<signed char>(__float2int_rn(x[k][1] * qinv)),
                     static_cast<signed char>(__float2int_rn(x[k][2] * qinv)),
                     static_cast<signed char>(__float2int_rn(x[k][3] * qinv)));
    }
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) sh_b[warp][i] = bs[i];
    }
    // rank-1 offsets: sm * log2e * q_i . mean, for the newest frame's mean (si = -1) and every
    // active chunk slot (raw q; pad rows are zero)
    for (int si = -1; si < a.nslots; ++si) {
      if (si >= 0 && !((a.slot_mask >> si) & 1u)) continue;
      const float* mv = si < 0 ? a.kmean_n + head * 128 : a.kmean + (static_cast<int64_t>(si) * H + head) * 128;
      const float4 km = reinterpret_cast<const float4*>(mv)[lane];
      float* dst = a.rowf + (static_cast<int64_t>(head) * nrowf + (si < 0 ? 1 : 2 + si)) * lq_pad + row0;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float dot = wsum(x[k][0] * km.x + x[k][1] * km.y + x[k][2] * km.z + x[k][3] * km.w);
        if (lane == 0) dst[warp * 8 + k] = dot * sml;
      }
    }
    __syncthreads();
    if (tid < 2) {  // the two 64-query blocks of the group
      float t[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < 8; ++w)
#pragma unroll
        for (int i = 0; i < 4; ++i) t[i] += sh_b[tid * 8 + w][i];
      float* o = a.blk + (static_cast<int64_t>(head) * (lq_pad / 64) + grp * 2 + tid) * 4;
      const float n = fmaxf(t[3], 1.f);
      o[0] = (t[3] > 0.f ? t[0] / n : 1.f) / (a.sm_scale * qg);
      o[1] = -0.5f * t[1] / n;
      o[2] = -0.5f * t[2] / n;
      o[3] = t[3];
    }
  } else {
    const int s = blockIdx.x - a.ngrp;
    const int r = tid >> 3, cc = tid & 7;
    const int row = s * 64 + r;
    const bool valid = row < a.lc;
    const int64_t src = (static_cast<int64_t>(row) * H + head) * 128 + cc * 16;
    const bf16* kp = reinterpret_cast<const bf16*>(a.k) + src;
    const bf16* vp = reinterpret_cast<const bf16*>(a.v) + src;
    const float* kmn = a.c_kmean != nullptr ? a.c_kmean + head * 128 + cc * 16 : nullptr;
    const float* vsc = a.c_vs8 + head * 128 + cc * 16;
    float xk[16];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float2 f = make_float2(0.f, 0.f);
      if (valid) {
        f = ld2(kp + 2 * i);
        if (kmn != nullptr) {  // key smoothing mean (newest frame); the current chunk is not smoothed
          const float2 m = *reinterpret_cast<const float2*>(kmn + 2 * i);
          f.x -= m.x;
          f.y -= m.y;
        }
      }
      xk[2 * i] = f.x;
      xk[2 * i + 1] = f.y;
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    amax = wmax(amax);
    if (lane == 0) sh_w[warp][0] = amax;
    __syncthreads();
    amax = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) amax = fmaxf(amax, sh_w[w][0]);
    const float ks = amax > 0.f ? amax / 127.f : 1.f;
    if (tid == 0) a.c_ks8[head * a.ncs + s] = ks;
    const float inv = 1.f / ks;
    uint8_t* rec = a.c_rec + (static_cast<int64_t>(head) * a.ncs + s) * kRec8;
    uint32_t w4[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t w = 0;
#pragma unroll
      for (int b = 0; b < 4; ++b)
        w |= (static_cast<uint32_t>(__float2int_rn(xk[j * 4 + b] * inv)) & 255u) << (8 * b);
      w4[j] = w;
    }
    *reinterpret_cast<uint4*>(rec + (r * 8 + (cc ^ (r & 7))) * 16) = make_uint4(w4[0], w4[1], w4[2], w4[3]);
    // V8 = e4m3(v / vs8): transposed tile, tokens permuted within 16 (stored 4a+2b+c <- natural 2a+8b+c)
    const int m16 = r & 15;
    const int pp = (r & ~15) + ((m16 % 8) / 2) * 4 + (m16 / 8) * 2 + (m16 % 2);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float2 f = make_float2(0.f, 0.f);
      if (valid) {
        f = ld2(vp + 2 * i);
        const float2 sc = *reinterpret_cast<const float2*>(vsc + 2 * i);
        f.x *= 1.f / sc.x;
        f.y *= 1.f / sc.y;
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int ch = cc * 16 + 2 * i + j;
        sh[(ch * 4 + ((pp / 16) ^ ((ch / 2) % 4))) * 16 + pp % 16] =
            __nv_cvt_float_to_fp8(j == 0 ? f.x : f.y, __NV_SATFINITE, __NV_E4M3);
      }
    }
    __syncthreads();
    reinterpret_cast<uint4*>(rec + 8192)[tid] = reinterpret_cast<const uint4*>(sh)[tid];
  }
}

// ------------------------------------------------------------------------------------------
// G[g][j] = sm * qgm_g * kgb * (qm_g . k4_j) (x w_j with exact beta), -inf on pad keys.
// grid (nst4, H), kQmTiles warps.  The stage's K tile is copied to shared memory in the cache layout and
// used directly as the B operand of the NVFP4 mma (no dequantisation); the A operand is the group
// means as FP4 limbs.  Warp w handles groups 8w..8w+7: a 16-row tile holds limbs (0, 1) of the
// eight groups, a second one limbs (2, 3), chained through the accumulator; a thread owns both
// rows of a group and adds them.  32 mmas per warp and stage.
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mma_fp4(const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sa,
                                        uint32_t sb, float c0, float c1, float c2, float c3,
                                        float (&d)[4]) {
  const uint16_t zero = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
      ".f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%10, %11, %12, %13}, {%14}, {%15, %16}, {%17}, {%15, %16};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c0), "f"(c1),
        "f"(c2), "f"(c3), "r"(sa), "h"(zero), "h"(zero), "r"(sb));
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__global__ void group_mean_kernel(const GArgs a) {
  __shared__ __align__(1024) uint8_t ksm[4096];   // K tile, pre-swizzled as cached
  __shared__ __align__(16) uint8_t kss[512];      // K block scales
  __shared__ __align__(16) float wsm[64];         // w_j = 1 / beta_j, natural key order
  const int lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane, head = blockIdx.y;
  const uint32_t s = blockIdx.x;
  uint32_t si = 0;
  while (s >= a.segs.start[si + 1]) ++si;
  const uint32_t phys = a.segs.phys[si] + s - a.segs.start[si];
  const uint8_t* rec = a.rec + (static_cast<int64_t>(head) * a.ring_st + phys) * kRecStride;
#pragma unroll
  for (int c = tid; c < 304; c += 32 * kQmTiles) {  // 256 K chunks, 32 scale chunks, 16 w chunks of 16 B
    if (c < 256) reinterpret_cast<uint4*>(ksm)[c] = reinterpret_cast<const uint4*>(rec)[c];
    else if (c < 288) reinterpret_cast<uint4*>(kss)[c - 256] = reinterpret_cast<const uint4*>(rec + 8192)[c - 256];
    else reinterpret_cast<uint4*>(wsm)[c - 288] = reinterpret_cast<const uint4*>(rec + 9728)[c - 288];
  }
  __syncthreads();
  const int g = lane >> 2, t = lane & 3, group = warp * 8 + g;
  const uint32_t ka = smem_u32(ksm) + (lane % 8) * 64 + ((lane / 8) % 4) * 16;
  const uint32_t k_base = ka ^ ((((ka / 64) % 8)) << 4);  // nvfp4_swizzle<64>
  float sc[8][4];
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int64_t row0 = static_cast<int64_t>(head) * kQmRows + (pass * kQmTiles + warp) * 16;
    const uint8_t* q = a.qml + row0 * 64;
    const uint8_t* qs = a.qmls + row0 * 8;
    uint32_t qd[2][4], qsc[2];
#pragma unroll
    for (int d64 = 0; d64 < 2; ++d64) {
      const int bc = d64 * 32 + t * 4;
      qd[d64][0] = *reinterpret_cast<const uint32_t*>(q + g * 64 + bc);
      qd[d64][1] = *reinterpret_cast<const uint32_t*>(q + (g + 8) * 64 + bc);
      qd[d64][2] = *reinterpret_cast<const uint32_t*>(q + g * 64 + bc + 16);
      qd[d64][3] = *reinterpret_cast<const uint32_t*>(q + (g + 8) * 64 + bc + 16);
      qsc[d64] = t == 0 ? *reinterpret_cast<const uint32_t*>(qs + g * 8 + d64 * 4)
               : t == 1 ? *reinterpret_cast<const uint32_t*>(qs + (g + 8) * 8 + d64 * 4) : 0U;
    }
#pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
      uint32_t kf[4];
      ldsm_x4(k_base + tile * 8 * 64, kf);
      const uint2 sk = *reinterpret_cast<const uint2*>(kss + (tile * 8 + g) * 8);
      const uint32_t b0[2] = {kf[0], kf[1]}, b1[2] = {kf[2], kf[3]};
      if (pass == 0) mma_fp4(qd[0], b0, qsc[0], sk.x, 0.f, 0.f, 0.f, 0.f, sc[tile]);
      else mma_fp4(qd[0], b0, qsc[0], sk.x, sc[tile][0], sc[tile][1], sc[tile][2], sc[tile][3], sc[tile]);
      mma_fp4(qd[1], b1, qsc[1], sk.y, sc[tile][0], sc[tile][1], sc[tile][2], sc[tile][3], sc[tile]);
    }
  }
  if (group >= a.ngrp) return;
  const float scale = a.sm_scale * a.qgm[head * kQmGroups + group] * a.kgb[a.segs.slot[si] * a.heads + head];
  const int valid = (phys % a.spf == static_cast<uint32_t>(a.spf - 1)) ? a.last_valid : 64;
  __half* gout = reinterpret_cast<__half*>(a.g16) + (static_cast<int64_t>(head) * a.ngrp + group) * a.g_stride +
                 static_cast<int64_t>(s) * 64;
#pragma unroll
  for (int tile = 0; tile < 8; ++tile) {
    const int n0 = 32 * (tile / 4) + 4 * ((tile / 2) % 2) + 2 * (tile % 2) + 8 * t;  // tile_nat
    float2 w = make_float2(1.f, 1.f);
    if (a.exact_beta) w = *reinterpret_cast<const float2*>(wsm + n0);
    const float o0 = n0 < valid ? (sc[tile][0] + sc[tile][2]) * scale * w.x : -INFINITY;
    const float o1 = n0 + 1 < valid ? (sc[tile][1] + sc[tile][3]) * scale * w.y : -INFINITY;
    *reinterpret_cast<__half2*>(gout + n0) = __floats2half2_rn(o0, o1);
  }
}

// ------------------------------------------------------------------------------------------
// Write path (once per chunk).
// Pass 1: per (frame-aligned 64-key stage, head), thread = channel: sum k, max|k|, max|v|.
__global__ void write_stats_kernel(const WriteArgs a) {
  const int st = blockIdx.x, head = blockIdx.y, ch = threadIdx.x, H = a.heads;
  const int f = st / a.spf, si = st % a.spf, nst = a.fpc * a.spf;
  const bf16* k = reinterpret_cast<const bf16*>(a.k);
  const bf16* v = reinterpret_cast<const bf16*>(a.v);
  float sum = 0.f, kmx = 0.f, vmx = 0.f;
#pragma unroll 8
  for (int j = 0; j < 64; ++j) {
    const int kin = si * 64 + j;
    if (kin < a.frame_len) {
      const int64_t o = (static_cast<int64_t>(f * a.frame_len + kin) * H + head) * 128 + ch;
      const float kv = __bfloat162float(k[o]), vv = __bfloat162float(v[o]);
      sum += kv;
      kmx = fmaxf(kmx, fabsf(kv));
      vmx = fmaxf(vmx, fabsf(vv));
    }
  }
  float* o = a.part_stat + (static_cast<int64_t>(head) * nst + st) * 3 * 128;
  o[ch] = sum;
  o[128 + ch] = kmx;
  o[256 + ch] = vmx;
}

// Pass 2: per head, thread = channel: chunk mean, newest-frame mean, tensor scales, 8-bit V scale.
__global__ void write_scales_kernel(const WriteArgs a) {
  __shared__ float sm_[4][2];
  const int head = blockIdx.x, ch = threadIdx.x, nst = a.fpc * a.spf;
  const float* p = a.part_stat + static_cast<int64_t>(head) * nst * 3 * 128;
  float tot = 0.f, last = 0.f, kmx = 0.f, vmx = 0.f;
  for (int st = 0; st < nst; ++st) {
    const float s = p[st * 384 + ch];
    tot += s;
    if (st >= (a.fpc - 1) * a.spf) last += s;
    kmx = fmaxf(kmx, p[st * 384 + 128 + ch]);
    vmx = fmaxf(vmx, p[st * 384 + 256 + ch]);
  }
  a.kmean[head * 128 + ch] = tot / static_cast<float>(a.fpc * a.frame_len);
  a.kmean_n[head * 128 + ch] = last / static_cast<float>(a.frame_len);
  const float kh0 = wmax(kmx), vh0 = wmax(vmx);
  if ((ch & 31) == 0) {
    sm_[ch >> 5][0] = kh0;
    sm_[ch >> 5][1] = vh0;
  }
  __syncthreads();
  const float kh = fmaxf(fmaxf(sm_[0][0], sm_[1][0]), fmaxf(sm_[2][0], sm_[3][0]));
  const float vh = fmaxf(fmaxf(sm_[0][1], sm_[1][1]), fmaxf(sm_[2][1], sm_[3][1]));
  if (ch == 0) {
    // |k - kmean| <= 2 max|k|: a bound is enough for a tensor scale (the E4M3 block scales are
    // floating point), so no second pass over the residual is needed
    a.kg[head] = fmaxf(2.f * kh / kPGlobal, 1e-12f);
    a.vg[head] = fmaxf(vh / kPGlobal, 1e-12f);
  }
  const float vs = a.headroom * fmaxf(fmaxf(vmx, a.vfloor * vh), 1e-20f) / 448.f;
  a.vs8[head * 128 + ch] = vs;
  a.u8[head * 128 + ch] = 6.f * vs;
}

// Pass 3: the FP4 stage records.  grid (fpc*spf, H), 512 threads.
//   K unit: thread = (physical row r, 16-channel block): codes (8 B), scale, per-key statistics.
//   V unit: thread = (channel, 16-token group): codes (8 B), scale, per-channel gain sums.
__global__ void write_records_kernel(const WriteArgs a) {
  __shared__ float sh_k[64][2];
  const int tid = threadIdx.x, st = blockIdx.x, head = blockIdx.y, H = a.heads;
  const int f = st / a.spf, si = st % a.spf, nst = a.fpc * a.spf;
  const bf16* k = reinterpret_cast<const bf16*>(a.k);
  const bf16* v = reinterpret_cast<const bf16*>(a.v);
  uint8_t* rec = a.rec + (static_cast<int64_t>(head) * a.ring_st + st) * kRecStride;
  const float kg = a.kg[head], vg = a.vg[head];
  {
    const int r = tid >> 3, blk = tid & 7, l = r & 31;
    const int n = r - l + (l / 8) * 2 + ((l % 8) / 2) * 8 + l % 2;
    const int kin = si * 64 + n;
    const bool valid = kin < a.frame_len;
    const bf16* kp = k + (static_cast<int64_t>(f * a.frame_len + kin) * H + head) * 128 + blk * 16;
    const float* km = a.kmean + head * 128 + blk * 16;
    const float* cen = a.center != nullptr ? a.center + head * 128 + blk * 16 : nullptr;
    float xc[16];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float2 x = make_float2(0.f, 0.f);
      if (valid) {
        x = ld2(kp + 2 * i);
        const float2 m = *reinterpret_cast<const float2*>(km + 2 * i);
        x.x -= m.x;
        x.y -= m.y;
      }
      xc[2 * i] = x.x;
      xc[2 * i + 1] = x.y;
      amax = fmaxf(amax, fmaxf(fabsf(x.x), fabsf(x.y)));
    }
    const uint8_t sc = nv_scale_bits(amax, kg);
    const float dq = decode_e4m3(sc) * kg;
    uint32_t w0 = 0, w1 = 0;
    float s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t b = encode_e2m1_pair(xc[2 * i], xc[2 * i + 1], dq);
      if (i < 4) w0 |= b << (8 * i); else w1 |= b << (8 * (i - 4));
      const float q0 = e2m1_val(b & 15u) * dq, q1 = e2m1_val(b >> 4) * dq;
      if (cen != nullptr) {
        const float2 c2 = *reinterpret_cast<const float2*>(cen + 2 * i);
        s5 += q0 * c2.x + q1 * c2.y;
      }
      s1 += q0 * xc[2 * i] + q1 * xc[2 * i + 1];
      s2 += xc[2 * i] * xc[2 * i] + xc[2 * i + 1] * xc[2 * i + 1];
      s3 += q0 * q0 + q1 * q1;
      s4 += (q0 - xc[2 * i]) * (q0 - xc[2 * i]) + (q1 - xc[2 * i + 1]) * (q1 - xc[2 * i + 1]);
    }
    *reinterpret_cast<uint2*>(rec + ((r * 4 + blk / 2) ^ (r & 7)) * 16 + (blk & 1) * 8) = make_uint2(w0, w1);
    rec[8192 + r * 8 + blk] = sc;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      s1 += __shfl_xor_sync(0xffffffffU, s1, d);
      s2 += __shfl_xor_sync(0xffffffffU, s2, d);
      s3 += __shfl_xor_sync(0xffffffffU, s3, d);
      s4 += __shfl_xor_sync(0xffffffffU, s4, d);
      s5 += __shfl_xor_sync(0xffffffffU, s5, d);
    }
    if (blk == 0) {
      const float inv_d2 = 1.f / (128.f * 128.f);
      reinterpret_cast<float*>(rec + 9216)[n] = s3 * inv_d2;
      reinterpret_cast<float*>(rec + 9472)[n] = s4 * inv_d2;
      const float wj = (valid && s1 > 0.f && s2 > 1e-20f) ? s2 / s1 : 1.f;
      reinterpret_cast<float*>(rec + 9728)[n] = wj;
      reinterpret_cast<float*>(rec + 9984)[n] = valid ? a.sm_scale * s5 * wj : -INFINITY;
      sh_k[n][0] = valid ? s1 : 0.f;
      sh_k[n][1] = valid ? s2 : 0.f;
    }
  }
  {
    const int ch = tid >> 2, grp = tid & 3;
    float x[16];
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int kin = si * 64 + grp * 16 + j;
      x[j] = kin < a.frame_len
                 ? __bfloat162float(v[(static_cast<int64_t>(f * a.frame_len + kin) * H + head) * 128 + ch]) : 0.f;
      amax = fmaxf(amax, fabsf(x[j]));
    }
    const uint8_t sc = nv_scale_bits(amax, vg);
    const float dq = decode_e4m3(sc) * vg;
    uint32_t w0 = 0, w1 = 0;
    float s1 = 0.f, s2 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t b = encode_e2m1_pair(x[2 * i], x[2 * i + 1], dq);
      if (i < 4) w0 |= b << (8 * i); else w1 |= b << (8 * (i - 4));
      const float q0 = e2m1_val(b & 15u) * dq, q1 = e2m1_val(b >> 4) * dq;
      s1 += x[2 * i] * x[2 * i] + x[2 * i + 1] * x[2 * i + 1];
      s2 += x[2 * i] * q0 + x[2 * i + 1] * q1;
    }
    *reinterpret_cast<uint2*>(rec + 4096 + ((ch * 2 + grp / 2) ^ ((ch % 8) / 2)) * 16 + (grp & 1) * 8) =
        make_uint2(w0, w1);
    rec[8704 + (((ch / 16) * 8 + ch % 8) * 2 + (ch / 8) % 2) * 4 + grp] = sc;
    s1 += __shfl_xor_sync(0xffffffffU, s1, 1);
    s1 += __shfl_xor_sync(0xffffffffU, s1, 2);
    s2 += __shfl_xor_sync(0xffffffffU, s2, 1);
    s2 += __shfl_xor_sync(0xffffffffU, s2, 2);
    if (grp == 0) {
      float* o = a.part_v + ((static_cast<int64_t>(head) * nst + st) * 128 + ch) * 2;
      o[0] = s1;
      o[1] = s2;
    }
  }
  __syncthreads();
  if (tid == 0) {
    float t1 = 0.f, t2 = 0.f;
    for (int n = 0; n < 64; ++n) {
      t1 += sh_k[n][0];
      t2 += sh_k[n][1];
    }
    float* o = a.part_b + (static_cast<int64_t>(head) * nst + st) * 2;
    o[0] = t1;
    o[1] = t2;
  }
}

// Pass 4: per head: U = vg * gain_c (gain_c = sum v^2 / sum v v4 over the chunk) and
// kgb = kg / beta (beta = pooled slope sum <k4,kcen> / sum <kcen,kcen>), or kg with exact beta.
__global__ void write_gains_kernel(const WriteArgs a) {
  const int head = blockIdx.x, ch = threadIdx.x, nst = a.fpc * a.spf;
  const float* p = a.part_v + static_cast<int64_t>(head) * nst * 256;
  float svv = 0.f, svq = 0.f;
  for (int st = 0; st < nst; ++st) {
    svv += p[(st * 128 + ch) * 2];
    svq += p[(st * 128 + ch) * 2 + 1];
  }
  a.U[head * 128 + ch] = a.vg[head] * (svq > 1e-30f ? svv / svq : 1.f);
  if (ch == 0) {
    const float* b = a.part_b + static_cast<int64_t>(head) * nst * 2;
    float t1 = 0.f, t2 = 0.f;
    for (int st = 0; st < nst; ++st) {
      t1 += b[st * 2];
      t2 += b[st * 2 + 1];
    }
    const float beta = (t1 > 0.f && t2 > 1e-20f) ? t1 / t2 : 1.f;
    a.kgb[head] = a.exact_beta ? a.kg[head] : a.kg[head] / beta;
  }
}

}  // namespace

void launch_prepare(const PrepArgs& a, cudaStream_t stream) {
  prepare_kernel<<<dim3(a.ngrp + a.ncs, a.heads), 512, 0, stream>>>(a);
}

void launch_group_means(const GArgs& a, uint32_t nst4, cudaStream_t stream) {
  group_mean_kernel<<<dim3(nst4, a.heads), dim3(32, kQmTiles), 0, stream>>>(a);
}

void launch_write(const WriteArgs& a, cudaStream_t stream) {
  const int nst = a.fpc * a.spf;
  write_stats_kernel<<<dim3(nst, a.heads), 128, 0, stream>>>(a);
  write_scales_kernel<<<a.heads, 128, 0, stream>>>(a);
  write_records_kernel<<<dim3(nst, a.heads), 512, 0, stream>>>(a);
  write_gains_kernel<<<a.heads, 128, 0, stream>>>(a);
}

}  // namespace zen
