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

// Python binding: the ring cache object.
//
//   cache = Cache(heads, slots, frame_len, frames_per_chunk, device_index=0)
//   cache.write(k, v, slot)            once per finished chunk: k, v [1, frames_per_chunk*frame_len, H, 128] bf16
//   cache.drop(slot)                   the slot leaves the history
//   out = cache.attend(q, kc, vc, dither, out_bf16=True)   q [1, s, H, 128], kc, vc [1, lc, H, 128] bf16
//   cache.history_frames()
//
// The Python interface with input checks and the dither table is zen_attention/kernel.py.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <vector>

#include "zen_attention.h"

namespace zen {
namespace {

struct Workspace {
  torch::Tensor q4, q4s, q8, rowf, ss8, blk, qg, qml, qmls, qgm, g16, cur_rec, ks8c, ctab;
  int64_t H = 0, lq_pad = 0, nslots = 0, g_stride = 0, ncs = 0, dev = -1;
  int64_t ct_lq = -1, ct_H = -1, ct_dev = -1, nct = 0;
};
Workspace WS;

// Launch table of the attention kernel: the T = ceil(Lq / 16) query tiles of every head are cut into runs so
// that the number of blocks is a whole number of waves (one block per SM) and the runs are as equal as possible.
void ensure_ctab(int64_t Lq, int64_t H, const torch::Device& dev) {
  if (WS.ct_lq == Lq && WS.ct_H == H && WS.ct_dev == dev.index()) return;
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, dev.index());
  const int64_t nsm = prop.multiProcessorCount;
  const int64_t wc = consumer_warps(), T = (Lq + 15) / 16, total = T * H;
  int64_t nct = ((total + nsm * wc - 1) / (nsm * wc)) * nsm;
  while (true) {
    const int64_t lo = nct / H;
    if (lo * wc >= T) break;
    nct += nsm;
  }
  if (nct > total) nct = total;
  std::vector<int32_t> tab;
  tab.reserve(nct * 4);
  for (int64_t h = 0; h < H; ++h) {
    const int64_t n_h = nct / H + (h < nct % H ? 1 : 0), base = T / n_h, rem = T % n_h;
    int64_t t0 = 0;
    for (int64_t i = 0; i < n_h; ++i) {
      const int64_t nt = base + (i < rem ? 1 : 0);
      tab.push_back(static_cast<int32_t>(h)); tab.push_back(static_cast<int32_t>(t0));
      tab.push_back(static_cast<int32_t>(nt)); tab.push_back(0);
      t0 += nt;
    }
  }
  WS.ctab = torch::tensor(tab, torch::TensorOptions().dtype(at::kInt)).view({nct, 4}).to(dev);
  WS.ct_lq = Lq; WS.ct_H = H; WS.ct_dev = dev.index(); WS.nct = nct;
}

// Per-call scratch tensors, shared by every cache object of the process.  The current-chunk part is indexed
// with the call's own length, so it is reallocated whenever that length changes.
void ensure_ws(int64_t H, int64_t lq_pad, int64_t nslots, int64_t g_stride, int64_t ncs, const torch::Device& dev) {
  if (WS.H == H && WS.lq_pad == lq_pad && WS.ncs == ncs && WS.dev == dev.index() && WS.nslots >= nslots &&
      WS.g_stride >= g_stride)
    return;
  if (WS.dev == dev.index()) {
    nslots = std::max(nslots, WS.nslots);
    g_stride = std::max(g_stride, WS.g_stride);
  }
  auto o = [&](at::ScalarType t) { return torch::TensorOptions().dtype(t).device(dev); };
  const int64_t ngrp = lq_pad / 128;
  WS.q4 = torch::zeros({H, lq_pad, 64}, o(at::kByte));
  WS.q4s = torch::zeros({H, lq_pad, 8}, o(at::kByte));
  WS.q8 = torch::zeros({H, lq_pad, 128}, o(at::kChar));
  WS.rowf = torch::zeros({H, 2 + nslots, lq_pad}, o(at::kFloat));
  WS.ss8 = torch::zeros({H, lq_pad / 16}, o(at::kFloat));
  WS.blk = torch::zeros({H, lq_pad / 64, 4}, o(at::kFloat));
  WS.qg = torch::zeros({H, ngrp}, o(at::kFloat));
  WS.qml = torch::zeros({H, kQmRows, 64}, o(at::kByte));
  WS.qmls = torch::zeros({H, kQmRows, 8}, o(at::kByte));
  WS.qgm = torch::zeros({H, kQmGroups}, o(at::kFloat));
  WS.g16 = torch::zeros({H, ngrp, g_stride}, o(at::kHalf));
  WS.cur_rec = torch::zeros({H, ncs, kRec8}, o(at::kByte));
  WS.ks8c = torch::zeros({H, ncs}, o(at::kFloat));
  WS.H = H; WS.lq_pad = lq_pad; WS.nslots = nslots; WS.g_stride = g_stride; WS.ncs = ncs; WS.dev = dev.index();
}

void check_in(const torch::Tensor& t, int64_t tokens, int64_t H, const torch::Device& dev, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.device() == dev && t.is_contiguous() && t.scalar_type() == at::kBFloat16, name,
              " must be a contiguous bf16 tensor on the cache's CUDA device");
  TORCH_CHECK(t.dim() == 4 && t.size(0) == 1 && t.size(1) == tokens && t.size(2) == H && t.size(3) == 128, name,
              " must have shape [1, ", tokens, ", ", H, ", 128]");
}

}  // namespace

struct Cache {
  int64_t H, nslots, frame_len, fpc, spf, cst, ring_st;
  torch::Tensor rec, kmean, kg, vg, kgb, U, rec8, ks8n, kmean_n, vs8, u8, part_stat, part_v, part_b;
  std::vector<char> valid;
  int newest = -1;
  torch::Device dev;

  Cache(int64_t heads, int64_t nslots_, int64_t frame_len_, int64_t fpc_, int64_t device_index)
      : H(heads), nslots(nslots_), frame_len(frame_len_), fpc(fpc_),
        dev(torch::kCUDA, static_cast<c10::DeviceIndex>(device_index)) {
    TORCH_CHECK(heads >= 1, "heads must be positive");
    TORCH_CHECK(nslots >= 1 && nslots <= kMaxSeg, "slots must be in [1, ", kMaxSeg, "]");
    TORCH_CHECK(frame_len >= 1 && fpc >= 1, "frame_len and frames_per_chunk must be positive");
    spf = (frame_len + 63) / 64;
    cst = fpc * spf;
    ring_st = nslots * cst;
    auto o = [&](at::ScalarType t) { return torch::TensorOptions().dtype(t).device(dev); };
    rec = torch::zeros({H, ring_st, kRecStride}, o(at::kByte));
    kmean = torch::zeros({nslots, H, 128}, o(at::kFloat));
    kg = torch::ones({nslots, H}, o(at::kFloat));
    vg = torch::ones({nslots, H}, o(at::kFloat));
    kgb = torch::ones({nslots, H}, o(at::kFloat));
    U = torch::ones({nslots, H, 128}, o(at::kFloat));
    rec8 = torch::zeros({H, spf, kRec8}, o(at::kByte));
    ks8n = torch::ones({H, spf}, o(at::kFloat));
    kmean_n = torch::zeros({H, 128}, o(at::kFloat));
    vs8 = torch::ones({H, 128}, o(at::kFloat));
    u8 = torch::ones({H, 128}, o(at::kFloat));
    part_stat = torch::zeros({H, cst, 3, 128}, o(at::kFloat));
    part_v = torch::zeros({H, cst, 128, 2}, o(at::kFloat));
    part_b = torch::zeros({H, cst, 2}, o(at::kFloat));
    valid.assign(nslots, 0);
  }

  void write(torch::Tensor k, torch::Tensor v, int64_t slot) {
    check_in(k, fpc * frame_len, H, dev, "k");
    check_in(v, fpc * frame_len, H, dev, "v");
    TORCH_CHECK(slot >= 0 && slot < nslots, "slot must be in [0, ", nslots, ")");
    c10::cuda::CUDAGuard guard(dev);
    auto stream = at::cuda::getCurrentCUDAStream();
    WriteArgs a{};
    a.k = k.data_ptr(); a.v = v.data_ptr();
    a.rec = rec.data_ptr<uint8_t>() + slot * cst * kRecStride;
    a.part_stat = part_stat.data_ptr<float>(); a.part_v = part_v.data_ptr<float>(); a.part_b = part_b.data_ptr<float>();
    a.kmean = kmean.data_ptr<float>() + slot * H * 128;
    a.kg = kg.data_ptr<float>() + slot * H; a.vg = vg.data_ptr<float>() + slot * H;
    a.kgb = kgb.data_ptr<float>() + slot * H; a.U = U.data_ptr<float>() + slot * H * 128;
    a.kmean_n = kmean_n.data_ptr<float>(); a.vs8 = vs8.data_ptr<float>(); a.u8 = u8.data_ptr<float>();
    a.heads = H; a.frame_len = frame_len; a.fpc = fpc; a.spf = spf; a.ring_st = ring_st;
    a.headroom = 8.0f; a.vfloor = 0.0625f; a.exact_beta = 1;
    a.center = nullptr; a.sm_scale = 0.088388347648318440550f;
    launch_write(a, stream);
    PrepArgs p{};  // the 8-bit record of the chunk's last frame
    p.ngrp = 0; p.heads = H;
    p.k = static_cast<const char*>(k.data_ptr()) + (fpc - 1) * frame_len * H * 128 * 2;
    p.v = static_cast<const char*>(v.data_ptr()) + (fpc - 1) * frame_len * H * 128 * 2;
    p.c_kmean = kmean_n.data_ptr<float>(); p.c_vs8 = vs8.data_ptr<float>();
    p.c_rec = rec8.data_ptr<uint8_t>(); p.c_ks8 = ks8n.data_ptr<float>();
    p.lc = frame_len; p.ncs = spf;
    launch_prepare(p, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    valid[slot] = 1;
    newest = static_cast<int>(slot);
  }

  void drop(int64_t slot) {
    TORCH_CHECK(slot >= 0 && slot < nslots, "slot must be in [0, ", nslots, ")");
    TORCH_CHECK(slot != newest, "the most recently written slot cannot be dropped");
    valid[slot] = 0;
  }

  int64_t history_frames() const {
    int64_t n = 0;
    for (int64_t s = 0; s < nslots; ++s) n += valid[s] ? fpc : 0;
    return n;
  }

  torch::Tensor attend(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor dither, bool out_bf16) {
    TORCH_CHECK(newest >= 0, "no history: write a chunk before the first attend");
    TORCH_CHECK(q.dim() == 4 && kc.dim() == 4, "q, kc, vc must be [1, tokens, H, 128]");
    const int64_t Lq = q.size(1), lq_pad = (Lq + 127) / 128 * 128, ngrp = lq_pad / 128;
    TORCH_CHECK(Lq >= 1 && ngrp <= kQmGroups, "between 1 and ", kQmGroups * 128, " queries per call");
    check_in(q, Lq, H, dev, "q");
    const int64_t Lc = kc.size(1), ncs = (Lc + 63) / 64;
    TORCH_CHECK(Lc >= 1, "the current chunk is empty");
    check_in(kc, Lc, H, dev, "kc");
    check_in(vc, Lc, H, dev, "vc");
    TORCH_CHECK(dither.is_cuda() && dither.device() == dev && dither.is_contiguous() &&
                    dither.scalar_type() == at::kFloat && dither.numel() == 64 * 34,
                "dither must be the [64, 34] fp32 table on the cache's CUDA device");
    const int64_t g_stride = (nslots * fpc - 1) * spf * 64;
    ensure_ws(H, lq_pad, nslots, g_stride, ncs, dev);
    ensure_ctab(Lq, H, dev);
    Segs sg{};
    uint32_t nst = 0, n = 0, mask = 0;
    for (int64_t i = 1; i <= nslots; ++i) {
      const int64_t slot = (newest + i) % nslots;
      if (!valid[slot]) continue;
      const int64_t frames = slot == newest ? fpc - 1 : fpc;
      if (frames == 0) continue;
      sg.start[n] = nst; sg.phys[n] = static_cast<uint32_t>(slot * cst); sg.slot[n] = static_cast<uint32_t>(slot);
      nst += static_cast<uint32_t>(frames * spf);
      mask |= 1u << slot;
      ++n;
    }
    sg.nseg = n;
    sg.start[n] = nst;
    for (uint32_t j = n + 1; j <= kMaxSeg; ++j) sg.start[j] = 0xFFFFFFFFu;
    const float sm = 0.088388347648318440550f;  // 128^-0.5
    auto out = torch::empty({1, Lq, H, 128}, q.options().dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
    c10::cuda::CUDAGuard guard(dev);
    auto stream = at::cuda::getCurrentCUDAStream();
    {
      PrepArgs p{};
      p.q = q.data_ptr(); p.q4 = WS.q4.data_ptr<uint8_t>(); p.q4s = WS.q4s.data_ptr<uint8_t>();
      p.q8 = WS.q8.data_ptr<int8_t>(); p.rowf = WS.rowf.data_ptr<float>(); p.ss8 = WS.ss8.data_ptr<float>();
      p.blk = WS.blk.data_ptr<float>(); p.qg = WS.qg.data_ptr<float>(); p.qml = WS.qml.data_ptr<uint8_t>();
      p.qmls = WS.qmls.data_ptr<uint8_t>(); p.qgm = WS.qgm.data_ptr<float>();
      p.kmean_n = kmean_n.data_ptr<float>(); p.kmean = kmean.data_ptr<float>();
      p.center = nullptr;
      p.slot_mask = mask; p.nslots = static_cast<int>(WS.nslots); p.heads = H; p.qo_len = Lq; p.lq_pad = lq_pad;
      p.ngrp = ngrp; p.sm_scale = sm;
      p.k = kc.data_ptr(); p.v = vc.data_ptr(); p.c_kmean = nullptr; p.c_vs8 = vs8.data_ptr<float>();
      p.c_rec = WS.cur_rec.data_ptr<uint8_t>(); p.c_ks8 = WS.ks8c.data_ptr<float>(); p.lc = Lc; p.ncs = ncs;
      launch_prepare(p, stream);
    }
    if (nst > 0) {
      GArgs g{};
      g.rec = rec.data_ptr<uint8_t>(); g.qml = WS.qml.data_ptr<uint8_t>(); g.qmls = WS.qmls.data_ptr<uint8_t>();
      g.qgm = WS.qgm.data_ptr<float>(); g.g16 = WS.g16.data_ptr();
      g.kgb = kgb.data_ptr<float>(); g.segs = sg; g.heads = H; g.ngrp = ngrp; g.g_stride = WS.g_stride;
      g.spf = spf; g.last_valid = frame_len - (spf - 1) * 64; g.ring_st = ring_st; g.sm_scale = sm;
      g.exact_beta = 1;
      launch_group_means(g, nst, stream);
    }
    {
      AttnArgs a{};
      a.q4 = WS.q4.data_ptr<uint8_t>(); a.q4s = WS.q4s.data_ptr<uint8_t>(); a.q8 = WS.q8.data_ptr<int8_t>();
      a.rowf = WS.rowf.data_ptr<float>(); a.ss8 = WS.ss8.data_ptr<float>(); a.blk = WS.blk.data_ptr<float>();
      a.g16 = WS.g16.data_ptr(); a.rec = rec.data_ptr<uint8_t>(); a.kgb = kgb.data_ptr<float>();
      a.U = U.data_ptr<float>(); a.cur_rec = WS.cur_rec.data_ptr<uint8_t>(); a.rec8 = rec8.data_ptr<uint8_t>();
      a.ks8c = WS.ks8c.data_ptr<float>(); a.ks8n = ks8n.data_ptr<float>(); a.u8 = u8.data_ptr<float>();
      a.dither = dither.data_ptr<float>();
      a.out = out.data_ptr(); a.lse = nullptr;
      a.segs = sg; a.qo_len = Lq; a.lq_pad = lq_pad; a.heads = H; a.ncs = ncs; a.cur_len = Lc;
      a.n8 = ncs + spf; a.last8_valid = frame_len - (spf - 1) * 64; a.nst4 = nst; a.ring_st = ring_st;
      a.g_stride = WS.g_stride; a.nrowf = 2 + WS.nslots; a.ngrp = ngrp; a.sm_scale = sm;
      a.ctab = reinterpret_cast<const CtaEnt*>(WS.ctab.data_ptr<int32_t>());
      a.nct = static_cast<uint32_t>(WS.nct);
      a.whint = 0;
      launch_attention(a, out_bf16, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }
};

}  // namespace zen

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using zen::Cache;
  py::class_<Cache>(m, "Cache", py::module_local())
      .def(py::init<int64_t, int64_t, int64_t, int64_t, int64_t>(), py::arg("heads"), py::arg("slots"),
           py::arg("frame_len"), py::arg("frames_per_chunk"), py::arg("device_index") = 0)
      .def("write", &Cache::write, py::arg("k"), py::arg("v"), py::arg("slot"),
           "quantise one finished chunk into ring slot `slot` (once)")
      .def("drop", &Cache::drop, py::arg("slot"), "remove a slot from the history")
      .def("attend", &Cache::attend, py::arg("q"), py::arg("kc"), py::arg("vc"), py::arg("dither"),
           py::arg("out_bf16") = true, "attention of the current chunk over itself and the cached history")
      .def("history_frames", &Cache::history_frames, "number of cached frames a call attends to");
  m.attr("MAX_QUERIES") = static_cast<int64_t>(zen::kQmGroups) * 128;
  m.attr("MAX_SLOTS") = static_cast<int64_t>(zen::kMaxSeg);
  m.attr("HEAD_DIM") = 128;
}
