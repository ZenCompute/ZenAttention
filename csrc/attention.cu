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

// ZenAttention, attention kernel (NVIDIA Blackwell, sm_120a).
//
// One launch computes softmax attention of the current chunk's queries over
//   8-bit tier : the current chunk (quantised per call, keys not mean-centred) and the NEWEST cached frame (8-bit
//                record, keys minus that frame's mean, which returns as the per-row offset sm * q . kmean_n).  INT8
//                Q.K, E4M3 P.V, one E4M3 value scale for the whole tier.
//   FP4 tier   : all older cached frames, read from the ring as written (NVFP4 records, one segment per chunk).
//                Score of query i and key j of chunk c:
//                  x_ij = (sm * qg * log2e / alpha_i) * (kg_c * w_j) * <q4_i, k4_j> + h_ij + sm * log2e * q_i . kmean_c
//                with the shrinkage slopes alpha_i (per query) and beta_j = 1 / w_j (per key), the additive term
//                  h_ij = G_gj - (abar * b_j + cbar * d_j) / 2
//                (product with the query-group mean, and the variance correction), applied with one fused
//                multiply-add per score after the FP4 product.  The weights are rounded to E2M1 with dither.
// Both tiers update one online-softmax state per row: running maximum m, sum of the ROUNDED weights dsum, output
// accumulators ro.  The output is ro / dsum in the units U of the last chunk read.
//
// The mma, ldmatrix and packing primitives follow the SageAttention3 Blackwell kernel and Anemoi (Apache-2.0); see
// NOTICE at the repository root.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <type_traits>

#include "zen_attention.h"
#include "third_party/math.cuh"

namespace zen {
namespace {

constexpr uint32_t kD = 128;                         // head dimension
constexpr uint32_t kCtaK = 64;                       // keys per stage
constexpr uint32_t kWc = 11;                         // consumer warps per thread block
constexpr uint32_t kThreads = (kWc + 1) * 32;        // + one producer warp
constexpr uint32_t kTilesV = kD / 16;
constexpr float kPGlobal = 6.0f * 448.0f;
constexpr float kLog2PGlobal = 11.392317422778762f;  // log2(2688)
constexpr float kLog2P8 = 8.807354922057604f;        // log2(448)
constexpr float kMaskValue = -5000000.0f;

__device__ __forceinline__ uint32_t lane_id() { return threadIdx.x; }

// ----------------------------------------------------------------- mbarrier and bulk copies
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tWAIT_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// Bulk copy global -> shared memory, completion counted on an mbarrier.  The destination state space is
// .shared::cta: on sm_120a the .shared::cluster form compiles to a driver call in front of the copy, and a
// kernel containing that call makes the driver reserve a larger stack for every thread of the context
// (about 3.3 GiB of device memory).  The kernel is launched without clusters, so both forms copy the same bytes.
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
          smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}
// -------------------------------------------------------------------------------- mma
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
__device__ __forceinline__ void mma_s8(const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int32_t* c) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_e4m3(const uint32_t (&a)[4], uint32_t b0, uint32_t b1, float* c) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ uint32_t pack_e4m3x4(float b0, float b1, float b2, float b3) {
  uint32_t out;
  asm volatile(
      "{\n\t.reg .b16 lo, hi;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n\t"
      "mov.b32 %0, {lo, hi};\n\t}"
      : "=r"(out)
      : "f"(b0), "f"(b1), "f"(b2), "f"(b3));
  return out;
}

// ----------------------------------------------------------------------- FP4 tier pieces
// Natural key index (within the 64 keys of a stage) of the first of the two keys that lane t holds in
// the mma output fragment of `tile`.
__device__ __forceinline__ uint32_t tile_nat(uint32_t tile, uint32_t t) {
  return 32 * (tile / 4) + 4 * ((tile / 2) % 2) + 2 * (tile % 2) + 8 * t;
}

__device__ __forceinline__ uint32_t pack_e2m1x8(float f0, float f1, float f2, float f3, float f4,
                                                float f5, float f6, float f7) {
  uint32_t packed;
  asm volatile(
      "{\n\t.reg .b8 a0, a1, a2, a3;\n\t.reg .b16 lo, hi;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 a0, %1, %2;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 a1, %3, %4;\n\t"
      "mov.b16 lo, {a0, a1};\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 a2, %5, %6;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 a3, %7, %8;\n\t"
      "mov.b16 hi, {a2, a3};\n\t"
      "mov.b32 %0, {lo, hi};\n\t}"
      : "=r"(packed)
      : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
  return packed;
}

template <uint32_t TileBase, uint32_t Component>
__device__ __forceinline__ uint32_t pack_p(float (&s)[8][4]) {
  return pack_e2m1x8(s[TileBase + 0][Component + 1], s[TileBase + 0][Component + 0],
                     s[TileBase + 1][Component + 1], s[TileBase + 1][Component + 0],
                     s[TileBase + 2][Component + 1], s[TileBase + 2][Component + 0],
                     s[TileBase + 3][Component + 1], s[TileBase + 3][Component + 0]);
}

struct ProbFragment {
  uint32_t data[4];
  uint32_t scale;
};

// One stage of the FP4 tier after the scores: online softmax over all tiers and the attention weights of this
// stage as an NVFP4 operand.  scores -> x = score * ss[row] + row_off[row] (log2 units); m is the running row
// maximum, dsum the sum of the rounded weights, ro the output accumulators (rescaled when m grows).  The
// weights 2^(x - m) are scaled per 16 keys by an E4M3 block scale and rounded to E2M1 with dither.
__device__ __forceinline__ ProbFragment prepare_probability4(float (&scores)[8][4], float (&ro)[kTilesV][8],
                                                             float (&m)[2], float (&dsum)[4],
                                                             const float (&ss)[2], const float (&row_off)[2],
                                                             const float* dither_row) {
  ProbFragment result;
  uint32_t scales[2];
#pragma unroll
  for (uint32_t row = 0; row < 2; ++row) {
    float group_max[2];
#pragma unroll
    for (uint32_t half = 0; half < 2; ++half) {
      float mx = kMaskValue;
#pragma unroll
      for (uint32_t tile = half * 4; tile < half * 4 + 4; ++tile)
        mx = fmaxf(mx, fmaxf(scores[tile][row * 2], scores[tile][row * 2 + 1]));
      group_max[half] = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, 1));
    }
    float row_max = fmaxf(group_max[0], group_max[1]);
    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffU, row_max, 2));
    const float previous = m[row];
    m[row] = fmaxf(previous, fmaf(row_max, ss[row], row_off[row]));
    const float neg = row_off[row] - m[row];
    const float rescale = math::ptx_exp2(previous - m[row]);
    dsum[row * 2] *= rescale;
    dsum[row * 2 + 1] *= rescale;
    if (__any_sync(0xffffffffU, rescale != 1.0f)) {
#pragma unroll
      for (uint32_t fv = 0; fv < kTilesV; ++fv) {
        ro[fv][row * 2] *= rescale;
        ro[fv][row * 2 + 1] *= rescale;
        ro[fv][row * 2 + 4] *= rescale;
        ro[fv][row * 2 + 5] *= rescale;
      }
    }
    __nv_fp8x2_e4m3 encoded;
    encoded.__x = __nv_cvt_float2_to_fp8x2(
        make_float2(math::ptx_exp2(fmaf(group_max[0], ss[row], neg)) * 448.0f,
                    math::ptx_exp2(fmaf(group_max[1], ss[row], neg)) * 448.0f),
        __NV_SATFINITE, __NV_E4M3);
    const float2 decoded = static_cast<float2>(encoded);
    const uint32_t bits = encoded.__x;
    scales[row] = __byte_perm(bits, __shfl_xor_sync(0xffffffffU, bits, 2), 0x5140);
#pragma unroll
    for (uint32_t half = 0; half < 2; ++half) {
      const float sc = half == 0 ? decoded.x : decoded.y;
      const float arg_off = sc == 0.0f ? -INFINITY : neg + (kLog2PGlobal - math::ptx_log2(sc));
#pragma unroll
      for (uint32_t tile = half * 4; tile < half * 4 + 4; ++tile) {
        scores[tile][row * 2] = math::ptx_exp2(fmaf(scores[tile][row * 2], ss[row], arg_off));
        scores[tile][row * 2 + 1] = math::ptx_exp2(fmaf(scores[tile][row * 2 + 1], ss[row], arg_off));
      }
      // dithered rounding: the table holds d = 0.25 - u / 2 (u uniform, fixed pattern), added before the
      // conversion to E2M1 rounds to nearest
#pragma unroll
      for (uint32_t tile = half * 4; tile < half * 4 + 4; ++tile) {
        const float2 hh = *reinterpret_cast<const float2*>(dither_row + (tile * 2 + row) * 2);
        float& y0 = scores[tile][row * 2];
        float& y1 = scores[tile][row * 2 + 1];
        y0 += hh.x;
        y1 += hh.y;
      }
      if (half == 0) {
        if (row == 0) result.data[0] = pack_p<0, 0>(scores);
        else result.data[1] = pack_p<0, 2>(scores);
      } else {
        if (row == 0) result.data[2] = pack_p<4, 0>(scores);
        else result.data[3] = pack_p<4, 2>(scores);
      }
    }
  }
  result.scale = (lane_id() & 3U) == 0 ? scales[0] : scales[1];
  return result;
}

template <typename OutT>
__device__ __forceinline__ void store2(OutT* p, float x, float y);
template <>
__device__ __forceinline__ void store2<float>(float* p, float x, float y) {
  *reinterpret_cast<float2*>(p) = make_float2(x, y);
}
template <>
__device__ __forceinline__ void store2<__nv_bfloat16>(__nv_bfloat16* p, float x, float y) {
  *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(x, y);
}

// ------------------------------------------------------------------------------- kernel
// One thread block per SM: kWc consumer warps of 16 query rows each, plus one producer warp.  The launch table
// (host) gives every block a head and a run of 16-row query tiles.  The producer's lane 0 streams the stage records
// into ring buffers in shared memory with bulk copies: one copy set per stage into buffer s % NB, issued when every
// consumer has released that buffer's previous use (empty barrier, one arrival per lane of every active consumer
// warp, so each thread's reads are ordered before the refill by its own arrival).  Consumers wait on the buffer's
// full barrier.  There is no block-wide barrier in the stage loops.
constexpr uint32_t kHBuf = 10240;                  // shared-memory stride of an FP4 stage record
constexpr uint32_t kRec = 9984;                    // bytes of the record a stage reads (all but the g field)
constexpr uint32_t kTabBytes = 8704;               // dither table: [64][34] floats
constexpr uint32_t kNB4 = 6, kNB8 = 4;             // ring buffers of the FP4 tier and of the 8-bit tier
constexpr uint32_t kBufBytes = kNB4 * kHBuf > kNB8 * static_cast<uint32_t>(kRec8) ? kNB4 * kHBuf : kNB8 * static_cast<uint32_t>(kRec8);
constexpr uint32_t kHOff = kBufBytes;                       // per-warp additive terms h: [kWc][32] float2, 512 B reserved per warp
constexpr uint32_t kGOff = kHOff + kWc * 512;               // G16 rows: [kNB4][3 groups][128 B]
constexpr uint32_t kTabOff = kGOff + kNB4 * 384;            // dither table
constexpr uint32_t kBarOff = kTabOff + kTabBytes;           // full4[kNB4] empty4[kNB4] full8[kNB8] empty8[kNB8]
constexpr uint32_t kArena = kBarOff + (2 * kNB4 + 2 * kNB8) * 8;
static_assert(kArena <= 99 * 1024);

// consumer wait with a suspend-time hint (ns) for try_wait: a warp that is ahead of the stream then sleeps
// instead of spinning through SYNCS / YIELD / BRA (hint 0: the plain form)
__device__ __forceinline__ void mbar_wait_h(uint64_t* bar, uint32_t parity, uint32_t hint) {
  if (hint == 0) {
    mbar_wait(bar, parity);
  } else {
    asm volatile(
        "{\n\t.reg .pred p;\n\tWAITH_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n\t"
        "@!p bra WAITH_%=;\n\t}" ::"r"(smem_u32(bar)),
        "r"(parity), "r"(hint)
        : "memory");
  }
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

// q4 / q4s point at the warp's first row
__device__ __forceinline__ void load_query4(const uint8_t* q, const uint8_t* q_scale,
                                             uint32_t (&q_data)[2][4], uint32_t (&scale_data)[2]) {
  const uint32_t lane = lane_id();
  const uint32_t upper = lane >> 2, tq = lane & 3, lower = upper + 8;
#pragma unroll
  for (uint32_t d64 = 0; d64 < 2; ++d64) {
    const uint32_t byte_col = d64 * 32 + tq * 4;
    q_data[d64][0] = *reinterpret_cast<const uint32_t*>(q + upper * 64 + byte_col);
    q_data[d64][1] = *reinterpret_cast<const uint32_t*>(q + lower * 64 + byte_col);
    q_data[d64][2] = *reinterpret_cast<const uint32_t*>(q + upper * 64 + byte_col + 16);
    q_data[d64][3] = *reinterpret_cast<const uint32_t*>(q + lower * 64 + byte_col + 16);
    scale_data[d64] = tq == 0 ? *reinterpret_cast<const uint32_t*>(q_scale + upper * 8 + d64 * 4)
                    : tq == 1 ? *reinterpret_cast<const uint32_t*>(q_scale + lower * 8 + d64 * 4)
                              : 0U;
  }
}

// FP4 products of a stage.  The operand addresses of a thread are base + a constant fixed before the stage loop
// (the record buffers are 1024-byte aligned, so the swizzle does not depend on the buffer), and the loads of the
// next mma pair sit between the two mmas of the current pair.
__device__ __forceinline__ void compute_qk4(const uint32_t (&q_data)[2][4], const uint32_t (&q_scale)[2],
                                             uint32_t kaddr, const uint8_t* k_scale, float (&scores)[8][4]) {
  const uint32_t group = lane_id() >> 2;
  uint32_t kf[4];
  ldsm_x4(kaddr, kf);
  uint2 sk = *reinterpret_cast<const uint2*>(k_scale + group * (kD / 16));
#pragma unroll
  for (uint32_t tile = 0; tile < 8; ++tile) {
    const uint32_t b0[2] = {kf[0], kf[1]}, b1[2] = {kf[2], kf[3]};
    const uint2 s0 = sk;
    mma_fp4(q_data[0], b0, q_scale[0], s0.x, 0.f, 0.f, 0.f, 0.f, scores[tile]);
    if (tile < 7) {
      ldsm_x4(kaddr + (tile + 1) * 8 * (kD / 2), kf);
      sk = *reinterpret_cast<const uint2*>(k_scale + ((tile + 1) * 8 + group) * (kD / 16));
    }
    mma_fp4(q_data[1], b1, q_scale[1], s0.y, scores[tile][0], scores[tile][1], scores[tile][2],
            scores[tile][3], scores[tile]);
  }
}
__device__ __forceinline__ void accumulate_pv4(float (&current_ro)[kTilesV][8], const ProbFragment& p,
                                                uint32_t vaddr, const uint8_t* v_scale) {
  float(&ro)[kD / 8][4] = *reinterpret_cast<float(*)[kD / 8][4]>(current_ro);
  const uint32_t group = lane_id() >> 2;
  uint32_t vf[4];
  ldsm_x4(vaddr, vf);
  uint2 sv = *reinterpret_cast<const uint2*>(v_scale + group * 8);
#pragma unroll
  for (uint32_t d = 0; d < kD / 8; d += 2) {
    const uint32_t vd0[2] = {vf[0], vf[1]}, vd1[2] = {vf[2], vf[3]};
    const uint2 s0 = sv;
    mma_fp4(p.data, vd0, p.scale, s0.x, ro[d][0], ro[d][1], ro[d][2], ro[d][3], ro[d]);
    if (d + 2 < kD / 8) {
      ldsm_x4(vaddr + (d + 2) * 8 * (kCtaK / 2), vf);
      sv = *reinterpret_cast<const uint2*>(v_scale + ((d / 2 + 1) * 8 + group) * 8);
    }
    mma_fp4(p.data, vd1, p.scale, s0.y, ro[d + 1][0], ro[d + 1][1], ro[d + 1][2], ro[d + 1][3], ro[d + 1]);
  }
}

template <typename OutT>
__global__ __launch_bounds__(kThreads, 1) void attention_kernel(const AttnArgs p) {
  extern __shared__ __align__(1024) uint8_t arena[];
  uint64_t* const full4 = reinterpret_cast<uint64_t*>(arena + kBarOff);
  uint64_t* const empty4 = full4 + kNB4;
  uint64_t* const full8 = empty4 + kNB4;
  uint64_t* const empty8 = full8 + kNB8;

  const uint32_t lane = lane_id(), warp = threadIdx.y;
  const uint32_t g = lane >> 2, t = lane & 3;
  const CtaEnt ent = p.ctab[blockIdx.x];
  const uint32_t head = ent.head, H = p.heads, ntl = ent.ntiles;
  const uint32_t num_stages = p.nst4, ncs = p.ncs, n8 = p.n8;
  const uint32_t grp0 = ent.tile0 / 8;                              // first 128-query group of this CTA
  const uint32_t ngr = (ent.tile0 + ntl - 1) / 8 - grp0 + 1;        // 1 ... 3 groups

  if (warp == 0 && lane == 0) {
    for (uint32_t i = 0; i < kNB4; ++i) {
      mbar_init(&full4[i], 1);
      mbar_init(&empty4[i], ntl * 32);   // every lane of every active consumer warp arrives
    }
    for (uint32_t i = 0; i < kNB8; ++i) {
      mbar_init(&full8[i], 1);
      mbar_init(&empty8[i], ntl * 32);
    }
    fence_proxy_async();
  }
  __syncthreads();

  // ====================================================================== producer warp (lane 0)
  if (warp == kWc) {
    if (lane != 0) return;
    const uint8_t* cur_head = p.cur_rec + static_cast<uint64_t>(head) * ncs * kRec8;
    const uint8_t* new_head = p.rec8 + static_cast<uint64_t>(head) * (n8 - ncs) * kRec8;
    for (uint32_t s = 0; s < n8; ++s) {
      const uint32_t b = s % kNB8;
      if (s >= kNB8) mbar_wait(&empty8[b], (s / kNB8 - 1) & 1);
      fence_proxy_async();
      mbar_expect_tx(&full8[b], kRec8);
      bulk_g2s(arena + b * kRec8, s < ncs ? cur_head + static_cast<uint64_t>(s) * kRec8
                                          : new_head + static_cast<uint64_t>(s - ncs) * kRec8, kRec8, &full8[b]);
    }
    // the arena changes layout: every 8-bit buffer must have been released for the last time
    for (uint32_t b = 0; b < kNB8 && b < n8; ++b) mbar_wait(&empty8[b], ((n8 - b + kNB8 - 1) / kNB8 - 1) & 1);
    const uint8_t* rec_head = p.rec + static_cast<uint64_t>(head) * p.ring_st * kRecStride;
    const uint8_t* g_base = reinterpret_cast<const uint8_t*>(
        reinterpret_cast<const __half*>(p.g16) + (static_cast<uint64_t>(head) * p.ngrp + grp0) * p.g_stride);
    uint32_t rsi = 0;
    for (uint32_t s = 0; s < num_stages; ++s) {
      const uint32_t b = s % kNB4;
      if (s >= kNB4) mbar_wait(&empty4[b], (s / kNB4 - 1) & 1);
      while (s >= p.segs.start[rsi + 1]) ++rsi;
      const uint32_t phys = p.segs.phys[rsi] + s - p.segs.start[rsi];
      const bool tab = s == 0;  // the dither table rides with the first record
      fence_proxy_async();
      mbar_expect_tx(&full4[b], kRec + (tab ? kTabBytes : 0u) + ngr * 128u);
      if (tab) bulk_g2s(arena + kTabOff, p.dither, kTabBytes, &full4[b]);
      for (uint32_t gi = 0; gi < ngr; ++gi)
        bulk_g2s(arena + kGOff + (b * 3 + gi) * 128,
                 g_base + (static_cast<uint64_t>(gi) * p.g_stride + static_cast<uint64_t>(s) * 64) * 2, 128, &full4[b]);
      bulk_g2s(arena + b * kHBuf, rec_head + static_cast<uint64_t>(phys) * kRecStride, kRec, &full4[b]);
    }
    return;
  }
  if (warp >= ntl) return;

  // ============================================================================ consumer warp
  const uint32_t tile = ent.tile0 + warp;                 // 16-row tile of this warp
  const uint32_t tid64 = (tile & 3) * 32 + lane;           // thread index within a 64-query block (dither table row)
  const uint32_t row_base = tile * 16 + g;
  const uint64_t qrow_w = static_cast<uint64_t>(head) * p.lq_pad + tile * 16;  // this warp's first row
  uint8_t* const hw = arena + kHOff + warp * 512;

  float ro[kTilesV][8];
#pragma unroll
  for (uint32_t fv = 0; fv < kTilesV; ++fv)
#pragma unroll
    for (uint32_t e = 0; e < 8; ++e) ro[fv][e] = 0.0f;
  float m[2] = {kMaskValue, kMaskValue};
  float dsum[4] = {0.f, 0.f, 0.f, 0.f};

  // ============================================ phase 1: current chunk + newest frame (8-bit)
  {
    uint32_t qa[4][4];
    {
      const int8_t* q8 = p.q8 + qrow_w * kD;
#pragma unroll
      for (uint32_t kc = 0; kc < 4; ++kc) {
        qa[kc][0] = *reinterpret_cast<const uint32_t*>(q8 + g * kD + kc * 32 + 4 * t);
        qa[kc][1] = *reinterpret_cast<const uint32_t*>(q8 + (g + 8) * kD + kc * 32 + 4 * t);
        qa[kc][2] = *reinterpret_cast<const uint32_t*>(q8 + g * kD + kc * 32 + 16 + 4 * t);
        qa[kc][3] = *reinterpret_cast<const uint32_t*>(q8 + (g + 8) * kD + kc * 32 + 16 + 4 * t);
      }
    }
    const float ss_q = p.ss8[qrow_w / 16];  // qs * sm * log2e
    const float* off8 = p.rowf + (static_cast<uint64_t>(head) * p.nrowf + 1) * p.lq_pad;
    float off_c[2] = {0.f, 0.f};  // current chunk: raw keys, no offset; newest frame: sm * q . kmean_n
    const float* ksc = p.ks8c + head * ncs;
    const float* ksn = p.ks8n + head * (n8 - ncs);
    const uint32_t k_row = lane % 8 + (lane / 16) * 8, k_col = (lane / 8) % 2;

    // unmasked runs [0, ncs-1) and [ncs, n8-1); the last stage of each block masks its pad keys
    const uint32_t cur_tail = p.cur_len - (ncs - 1) * kCtaK;
    // The 8-bit tier runs as a two-stage software pipeline: the INT8 Q.K products of stage s + 1 alternate with
    // the E4M3 P.V products of stage s inside the warp.
    int32_t acc[4][8];
    const auto qk8 = [&](uint32_t kbase) {          // stage 0 only
#pragma unroll
      for (uint32_t fk = 0; fk < 4; ++fk)
#pragma unroll
        for (uint32_t e = 0; e < 8; ++e) acc[fk][e] = 0;
#pragma unroll
      for (uint32_t fk = 0; fk < 4; ++fk) {
        const uint32_t r = fk * 16 + k_row;
#pragma unroll
        for (uint32_t kc = 0; kc < 4; ++kc) {
          uint32_t rk[4];
          ldsm_x4(kbase + (r * 8 + ((kc * 2 + k_col) ^ (r % 8))) * 16, rk);
          mma_s8(qa[kc], rk[0], rk[1], &acc[fk][0]);
          mma_s8(qa[kc], rk[2], rk[3], &acc[fk][4]);
        }
      }
    };
    // scores of stage s (in acc) -> online softmax -> E4M3 weights of the stage
    const auto soft8 = [&](uint32_t s, auto mask_c, uint32_t valid, uint32_t (&pa)[2][4]) {
      constexpr bool kMask = decltype(mask_c)::value;
      const float ss_c = ss_q * (s < ncs ? __ldg(ksc + s) : __ldg(ksn + (s - ncs)));
      float sc[4][8];
#pragma unroll
      for (uint32_t fk = 0; fk < 4; ++fk)
#pragma unroll
        for (uint32_t e = 0; e < 8; ++e) {
          sc[fk][e] = static_cast<float>(acc[fk][e]);
          if constexpr (kMask)
            if (fk * 16 + 8 * (e / 4) + 2 * t + (e % 2) >= valid) sc[fk][e] = -INFINITY;
        }
#pragma unroll
      for (uint32_t row = 0; row < 2; ++row) {
        float mx = kMaskValue;
#pragma unroll
        for (uint32_t fk = 0; fk < 4; ++fk)
          mx = fmaxf(mx, fmaxf(fmaxf(sc[fk][row * 2], sc[fk][row * 2 + 1]),
                               fmaxf(sc[fk][row * 2 + 4], sc[fk][row * 2 + 5])));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, 2));
        const float previous = m[row];
        m[row] = fmaxf(previous, fmaf(mx, ss_c, off_c[row]));
        const float rescale = math::ptx_exp2(previous - m[row]);
        dsum[row * 2] *= rescale;
        dsum[row * 2 + 1] *= rescale;
        if (__any_sync(0xffffffffU, rescale != 1.0f)) {
#pragma unroll
          for (uint32_t fv = 0; fv < kTilesV; ++fv) {
            ro[fv][row * 2] *= rescale;
            ro[fv][row * 2 + 1] *= rescale;
            ro[fv][row * 2 + 4] *= rescale;
            ro[fv][row * 2 + 5] *= rescale;
          }
        }
        const float arg_off = off_c[row] - m[row] + kLog2P8;
#pragma unroll
        for (uint32_t fk = 0; fk < 4; ++fk)
#pragma unroll
          for (uint32_t j = 0; j < 2; ++j) {
            sc[fk][row * 2 + j] = math::ptx_exp2(fmaf(sc[fk][row * 2 + j], ss_c, arg_off));
            sc[fk][row * 2 + 4 + j] = math::ptx_exp2(fmaf(sc[fk][row * 2 + 4 + j], ss_c, arg_off));
          }
      }
#pragma unroll
      for (uint32_t kc2 = 0; kc2 < 2; ++kc2) {
        const float* a0 = sc[kc2 * 2];
        const float* a1 = sc[kc2 * 2 + 1];
        pa[kc2][0] = pack_e4m3x4(a0[0], a0[1], a0[4], a0[5]);
        pa[kc2][1] = pack_e4m3x4(a0[2], a0[3], a0[6], a0[7]);
        pa[kc2][2] = pack_e4m3x4(a1[0], a1[1], a1[4], a1[5]);
        pa[kc2][3] = pack_e4m3x4(a1[2], a1[3], a1[6], a1[7]);
      }
    };
    // P.V of stage s (buffer at vbase - 8192) alternating with QK of stage s + 1 (buffer at kbase_next)
    const auto pv8 = [&](uint32_t vbase, const uint32_t (&pa)[2][4], bool next, uint32_t kbase_next) {
      if (next) {
#pragma unroll
        for (uint32_t fk = 0; fk < 4; ++fk)
#pragma unroll
          for (uint32_t e = 0; e < 8; ++e) acc[fk][e] = 0;
#pragma unroll
        for (uint32_t i = 0; i < 16; ++i) {
          const uint32_t fk = i / 4, kc = i % 4, kc2 = i / 8, fv = i % 8;
          const uint32_t rq = fk * 16 + k_row, r = fv * 16 + k_row;
          uint32_t rk[4], rv[4];
          ldsm_x4(kbase_next + (rq * 8 + ((kc * 2 + k_col) ^ (rq % 8))) * 16, rk);
          ldsm_x4(vbase + (r * 4 + ((kc2 * 2 + k_col) ^ ((r / 2) % 4))) * 16, rv);
          mma_s8(qa[kc], rk[0], rk[1], &acc[fk][0]);
          mma_e4m3(pa[kc2], rv[0], rv[1], &ro[fv][0]);
          mma_s8(qa[kc], rk[2], rk[3], &acc[fk][4]);
          mma_e4m3(pa[kc2], rv[2], rv[3], &ro[fv][4]);
          if (fv == 7) mma_e4m3(pa[kc2], 0x38383838U, 0x38383838U, dsum);  // rounded-P8 row sums
        }
      } else {
#pragma unroll
        for (uint32_t kc2 = 0; kc2 < 2; ++kc2) {
#pragma unroll
          for (uint32_t fv = 0; fv < kTilesV; ++fv) {
            const uint32_t r = fv * 16 + k_row;
            uint32_t rv[4];
            ldsm_x4(vbase + (r * 4 + ((kc2 * 2 + k_col) ^ ((r / 2) % 4))) * 16, rv);
            mma_e4m3(pa[kc2], rv[0], rv[1], &ro[fv][0]);
            mma_e4m3(pa[kc2], rv[2], rv[3], &ro[fv][4]);
          }
          mma_e4m3(pa[kc2], 0x38383838U, 0x38383838U, dsum);
        }
      }
    };
    const uint32_t arena8 = smem_u32(arena);
    uint32_t b8 = 0;
    mbar_wait_h(&full8[0], 0, p.whint);
    qk8(arena8);
    for (uint32_t s = 0; s < n8; ++s) {
      if (s == ncs) {
        off_c[0] = off8[row_base];
        off_c[1] = off8[row_base + 8];
      }
      const bool tail = (s + 1 == ncs) || (s + 1 == n8);
      const uint32_t valid = (s + 1 == ncs) ? cur_tail : p.last8_valid;
      uint32_t pa[2][4];
      if (!tail || valid >= kCtaK) soft8(s, std::false_type{}, kCtaK, pa);
      else soft8(s, std::true_type{}, valid, pa);
      const uint32_t bn = b8 + 1 == kNB8 ? 0 : b8 + 1;
      const bool next = s + 1 < n8;
      if (next) mbar_wait_h(&full8[bn], ((s + 1) / kNB8) & 1, p.whint);
      pv8(arena8 + b8 * kRec8 + 8192, pa, next, arena8 + bn * kRec8);
      mbar_arrive(&empty8[b8]);
      b8 = bn;
    }
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) dsum[i] *= 6.0f;  // sums of P8 (x448) -> FP4 units (x2688)
  }

  // ================================================== phase 2: older frames (FP4), per segment
  uint32_t q_data[2][4], q_scale[2];
  load_query4(p.q4 + qrow_w * (kD / 2), p.q4s + qrow_w * (kD / 16), q_data, q_scale);
  const float* rowf0 = p.rowf + static_cast<uint64_t>(head) * p.nrowf * p.lq_pad;
  const float qsc[2] = {rowf0[row_base], rowf0[row_base + 8]};  // sm * qg * log2e / alpha_i
  const float* blk = p.blk + (static_cast<uint64_t>(head) * (p.lq_pad / 64) + tile / 4) * 4;
  const float hsc = blk[0], ab = blk[1], cb = blk[2];
  const uint32_t gi = tile / 8 - grp0;                    // this warp's group among the CTA's G rows
  float ss[2] = {0.f, 0.f}, row_off[2] = {0.f, 0.f}, hconv = 0.f;
  const float* u_cur = p.u8 + head * kD;  // output units of the accumulators
  uint32_t si = 0;                        // next segment
  const auto seg_update = [&]() {
    const uint32_t slot = p.segs.slot[si];
    const float kgb = p.kgb[slot * H + head];
    ss[0] = qsc[0] * kgb;
    ss[1] = qsc[1] * kgb;
    const float* off = rowf0 + static_cast<uint64_t>(2 + slot) * p.lq_pad;
    row_off[0] = off[row_base];
    row_off[1] = off[row_base + 8];
    hconv = hsc / kgb;
    const float* u_new = p.U + (static_cast<uint64_t>(slot) * H + head) * kD;
#pragma unroll
    for (uint32_t fv = 0; fv < kTilesV; ++fv)
#pragma unroll
      for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t col = fv * 16 + 8 * h + 2 * t;
        const float2 uo = *reinterpret_cast<const float2*>(u_cur + col);
        const float2 un = *reinterpret_cast<const float2*>(u_new + col);
        const float fx = uo.x / un.x, fy = uo.y / un.y;
#pragma unroll
        for (uint32_t rh = 0; rh < 2; ++rh) {
          ro[fv][h * 4 + rh * 2] *= fx;
          ro[fv][h * 4 + rh * 2 + 1] *= fy;
        }
      }
    u_cur = u_new;
    ++si;
  };
  // Additive term of a score, h = G - (abar b + cbar d) / 2, for the lane's two keys of one tile: the group-mean
  // product G and the variance correction from the statistics b, d stored with the record.
  const auto convert_h = [&](const uint8_t* buf, uint32_t b) {
    __syncwarp();  // the previous stage's reads of this warp's h area (other lanes) come before this stage's writes
    const uint32_t n0 = tile_nat(lane / 4, lane % 4);
    const float2 gv = __half22float2(*reinterpret_cast<const __half2*>(arena + kGOff + (b * 3 + gi) * 128 + n0 * 2));
    const float2 bv = *reinterpret_cast<const float2*>(buf + 9216 + n0 * 4);
    const float2 dv = *reinterpret_cast<const float2*>(buf + 9472 + n0 * 4);
    const float h0 = fmaf(cb, dv.x, fmaf(ab, bv.x, gv.x)) * hconv;
    const float h1 = fmaf(cb, dv.y, fmaf(ab, bv.y, gv.y)) * hconv;
    reinterpret_cast<float2*>(hw)[lane] = make_float2(h0, h1);
    __syncwarp();
  };
  // per-thread operand offsets inside a record buffer (K tile at 0, V tile at 4096), swizzle included
  const uint32_t k_rel = ((lane % 8) * (kD / 2) + ((lane / 8) % 4) * 16) ^ ((lane % 8) << 4);
  const uint32_t v_rel = 4096 + ((((lane / 16) * 8 + (lane % 8)) * (kCtaK / 2) + ((lane % 16) / 8) * 16) ^ (((lane % 8) / 2) << 4));
  const uint32_t arena_u32 = smem_u32(arena);
  uint32_t b4 = 0;
  for (uint32_t stage = 0; stage < num_stages; ++stage) {
    mbar_wait_h(&full4[b4], (stage / kNB4) & 1, p.whint);
    if (stage == p.segs.start[si]) seg_update();
    const uint8_t* buf = arena + b4 * kHBuf;
    convert_h(buf, b4);
    float scores[8][4];
    compute_qk4(q_data, q_scale, arena_u32 + b4 * kHBuf + k_rel, buf + 8192, scores);
    // corrected score: one fused multiply-add per score, x = acc * w_j + h_j (w_j = 1 / beta_j)
    const float2* hp = reinterpret_cast<const float2*>(hw);
#pragma unroll
    for (uint32_t tl = 0; tl < 8; ++tl) {
      const float2 w = *reinterpret_cast<const float2*>(buf + 9728 + tile_nat(tl, t) * 4);
      const float2 hh = hp[tl * 4 + t];
      scores[tl][0] = fmaf(scores[tl][0], w.x, hh.x);
      scores[tl][1] = fmaf(scores[tl][1], w.y, hh.y);
      scores[tl][2] = fmaf(scores[tl][2], w.x, hh.x);
      scores[tl][3] = fmaf(scores[tl][3], w.y, hh.y);
    }
    const float* dither_row = reinterpret_cast<const float*>(arena + kTabOff) + ((tid64 + 7 * stage + 13 * head) & 63) * 34;
    const ProbFragment prob = prepare_probability4(scores, ro, m, dsum, ss, row_off, dither_row);
    accumulate_pv4(ro, prob, arena_u32 + b4 * kHBuf + v_rel, buf + 8704);
    const uint32_t ones[2] = {0x22222222U, 0x22222222U};
    mma_fp4(prob.data, ones, prob.scale, 0x38383838U, dsum[0], dsum[1], dsum[2], dsum[3], dsum);
    mbar_arrive(&empty4[b4]);  // all 32 lanes: each lane's reads of the buffer come before its refill
    b4 = b4 + 1 == kNB4 ? 0 : b4 + 1;
  }

  // ------------------------------------------------------------------------- epilogue
  const bool row_valid[2] = {row_base < p.qo_len, row_base + 8 < p.qo_len};
  float row_scale[2];
#pragma unroll
  for (uint32_t rh = 0; rh < 2; ++rh) {
    const float den = dsum[rh * 2];
    row_scale[rh] = math::ptx_rcp(den);
    const float lse_out = (m[rh] + math::ptx_log2(den * (1.0f / kPGlobal))) * math::log2e_recp;
    if (p.lse != nullptr && t == 0 && row_valid[rh])
      p.lse[static_cast<uint64_t>(head) * p.qo_len + row_base + rh * 8] = lse_out;
  }
  OutT* out = reinterpret_cast<OutT*>(p.out);
#pragma unroll
  for (uint32_t fv = 0; fv < kTilesV; ++fv) {
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
      const uint32_t col = fv * 16 + 8 * h + 2 * t;
      const float2 uc = *reinterpret_cast<const float2*>(u_cur + col);
#pragma unroll
      for (uint32_t rh = 0; rh < 2; ++rh) {
        if (!row_valid[rh]) continue;
        const uint32_t e = h * 4 + rh * 2;
        store2<OutT>(out + (static_cast<uint64_t>(row_base + rh * 8) * H + head) * kD + col,
                     ro[fv][e] * row_scale[rh] * uc.x, ro[fv][e + 1] * row_scale[rh] * uc.y);
      }
    }
  }
}

}  // namespace

uint32_t consumer_warps() { return kWc; }

namespace {
template <typename OutT>
void launch(const AttnArgs& a, cudaStream_t stream) {
  void (*fn)(const AttnArgs) = &attention_kernel<OutT>;
  static bool attr_set = false;  // one flag per output type
  if (!attr_set) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kArena));
    attr_set = true;
  }
  const dim3 grid(a.nct), block(32, kWc + 1);
  fn<<<grid, block, kArena, stream>>>(a);
}
}  // namespace

void launch_attention(const AttnArgs& a, bool out_bf16, cudaStream_t stream) {
  if (out_bf16) launch<__nv_bfloat16>(a, stream); else launch<float>(a, stream);
}

}  // namespace zen
