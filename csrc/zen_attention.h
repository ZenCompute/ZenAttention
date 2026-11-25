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

// ZenAttention: shared declarations (cache layouts, kernel arguments, launch entry points).
//
// Shapes are for one batch element.  Inputs are in the model's layout [tokens][H][128] bf16.
//
// Ring cache (written once per chunk of `fpc` frames; a frame of `frame_len` keys is padded to
// spf = ceil(frame_len / 64) stages, pad keys carry zero codes and are masked through G = -inf):
//   rec     [H][nslots*fpc*spf][10240]  FP4 stage record: K tile 4096 | V tile 4096 | K scales 512
//                                        | V scales 512 | b 256 | d 256 | w 256 | g 256
//                                        b_j = |k4_j|^2 / D^2, d_j = |k4_j - kcen_j|^2 / D^2, w_j = 1 / beta_j
//                                        (k4: quantised centred key, kcen: centred key, beta_j: shrinkage slope)
//                                        g_j: per-key term of the optional fixed centring vector; the attention
//                                        kernel does not read it (it centres by the query-group mean)
//   kmean   [nslots][H][128]            chunk key mean (the FP4 residual is k - kmean)
//   kg, vg  [nslots][H]                 NVFP4 tensor scales of keys and values
//   kgb     [nslots][H]                 kg (or kg / beta_chunk with a pooled slope)
//   U       [nslots][H][128]            vg * gain_c: FP4 P.V accumulator -> output units, with the per-channel gain
//   rec8    [H][spf][16384]             newest frame, 8-bit record K8 | V8
//   ks8n    [H][spf], kmean_n [H][128]  its INT8 key scales and the newest frame's key mean
//   vs8     [H][128]                    E4M3 value scale of the whole 8-bit tier; u8 = 6 * vs8
//
// Per-call workspace (shared by every cache; one prepare launch and one group-mean launch fill it):
//   q4 [H][lq_pad][64], q4s [H][lq_pad][8], q8 [H][lq_pad][128]     queries as NVFP4 codes, block scales, INT8
//   rowf [H][2+nslots][lq_pad]  0: sm*qg*log2e/alpha_i   1: sm*log2e*q.kmean_n   2+slot: sm*log2e*q.kmean[slot]
//   ss8  [H][lq_pad/16]         INT8 query scale of the 16-row tile * sm * log2e
//   blk  [H][lq_pad/64][4]      alpha_blk/(sm*qg), -0.5*mean|q4-qc|^2, -0.5*mean|q|^2, number of valid rows
//   qml [H][kQmRows][64], qmls [H][kQmRows][8], qgm [H][kQmGroups]
//                               the query-group means as FOUR NVFP4 limbs (residual quantisation, one tensor
//                               scale qgm per group; the centring subtracts exactly their sum).  Row = tile*16 +
//                               g%8 + 8*(limb%2), tile = (limb/2)*kQmTiles + g/8: a 16-row mma tile holds two
//                               limbs of eight groups.
//   g16  [H][ngrp][g_stride] fp16   G[g][j] = sm * qm_g . k4_j / beta_j  (-inf on pad keys)
//   cur_rec [H][ncs][16384], ks8c [H][ncs]   current chunk, 8-bit
#pragma once
#include <cstdint>

#include <cuda_runtime.h>

namespace zen {

constexpr int kRecStride = 10240;
constexpr int kRec8 = 16384;
constexpr int kMaxSeg = 8;
constexpr int kQmTiles = 7;    // tiles of 8 query groups: 56 groups of 128 = at most 7168 queries per call
constexpr int kQmRows = 32 * kQmTiles;   // limb rows of the group means (2 * kQmTiles tiles of 16)
constexpr int kQmGroups = 8 * kQmTiles;

struct Segs {
  uint32_t nseg;
  uint32_t start[kMaxSeg + 1];  // logical first stage of each segment; start[nseg] = total
  uint32_t phys[kMaxSeg];       // physical (ring) first stage
  uint32_t slot[kMaxSeg];       // chunk slot (per-chunk scales)
};

struct PrepArgs {
  // queries
  const void* q;          // [qo_len][H][128] bf16
  uint8_t *q4, *q4s;
  int8_t* q8;
  float *rowf, *ss8, *blk, *qg;
  uint8_t *qml, *qmls;
  float* qgm;
  const float *kmean_n, *kmean;
  const float* center;    // [H][128] fixed centring vector, or null: centre by the query-group mean (default)
  uint32_t slot_mask;
  int nslots, heads, qo_len, lq_pad, ngrp;
  float sm_scale;
  // 8-bit tiles of a key/value block (current chunk per call, newest frame at write time)
  const void *k, *v;      // [lc][H][128] bf16
  const float *c_kmean, *c_vs8;   // [H][128]
  uint8_t* c_rec;         // [H][ncs][16384]
  float* c_ks8;           // [H][ncs]
  int lc, ncs;
};

struct GArgs {
  const uint8_t* rec;
  const uint8_t *qml, *qmls;
  const float* qgm;
  void* g16;
  const float* kgb;       // [nslots][H]
  Segs segs;
  int heads, ngrp, g_stride, spf, last_valid, ring_st;
  float sm_scale;
  int exact_beta;         // 1: beta per key (default); 0: one pooled beta per chunk and head
};

struct WriteArgs {
  const void *k, *v;      // [fpc*frame_len][H][128] bf16
  uint8_t* rec;           // record of this chunk's first stage, head 0; head stride = ring_st*kRecStride
  float *part_stat;       // [H][fpc*spf][3][128]  ksum, kmax, vmax
  float *part_v;          // [H][fpc*spf][128][2]  sum v^2, sum v*v4
  float *part_b;          // [H][fpc*spf][2]       sum <k4,kcen>, sum <kcen,kcen>
  float *kmean, *kg, *vg, *kgb, *U;  // this slot's rows: [H][128], [H], [H], [H], [H][128]
  float *kmean_n, *vs8, *u8;         // [H][128] each
  const float* center;               // [H][128] or null
  float sm_scale;
  int heads, frame_len, fpc, spf, ring_st;
  float headroom, vfloor;
  int exact_beta;
};

// Launch table of the attention kernel: one entry per thread block (a head and a run of 16-row query tiles)
struct CtaEnt {
  uint32_t head, tile0, ntiles, pad;
};

struct AttnArgs {
  const CtaEnt* ctab;     // [nct]
  uint32_t nct;
  uint32_t whint;         // suspend-time hint (ns) of the consumers' mbarrier waits, 0 = none
  const uint8_t *q4, *q4s;
  const int8_t* q8;
  const float *rowf, *ss8, *blk;
  const void* g16;
  const uint8_t* rec;
  const float *kgb, *U;
  const uint8_t *cur_rec, *rec8;
  const float *ks8c, *ks8n, *u8;
  const float* dither;    // [64][34] dither table
  void* out;              // [qo_len][H][128]
  float* lse;             // [H][qo_len] log-sum-exp of every row, or null
  Segs segs;
  uint32_t qo_len, lq_pad, heads, ncs, cur_len, n8, last8_valid, nst4, ring_st, g_stride, nrowf, ngrp;
  float sm_scale;
};

void launch_prepare(const PrepArgs& a, cudaStream_t stream);
void launch_group_means(const GArgs& a, uint32_t nst4, cudaStream_t stream);
void launch_write(const WriteArgs& a, cudaStream_t stream);
void launch_attention(const AttnArgs& a, bool out_bf16, cudaStream_t stream);
uint32_t consumer_warps();   // consumer warps per thread block of the attention kernel

}  // namespace zen
