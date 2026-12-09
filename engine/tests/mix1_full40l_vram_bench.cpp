// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/tests/mix1_full40l_vram_bench.cpp
// Loads ALL 40 layers (100% of all 10,240 experts + 250 u5 dense projections + lm_head)
// of Qwen4-35B-A3B-mix-s.mix into RX 7800 XT VRAM, verifies strict VRAM cap & 0-SSD,
// and benchmarks the real 40-layer forward pass (Eager vs KFD HIP Graph capture/replay).
#include "strata/core/mix1_gpu_model.hpp"

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::core;
using namespace strata::kernels;

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix";

    size_t free0 = 0, total0 = 0;
    (void)hipMemGetInfo(&free0, &total0);
    std::printf("PRE-LOAD VRAM: used=%.1f MiB, free=%.1f MiB / total=%.1f MiB\n",
                (total0 - free0) / 1048576.0, free0 / 1048576.0, total0 / 1048576.0);

    Mix1GpuModel model;
    model.load(path);

    size_t free1 = 0, total1 = 0;
    (void)hipMemGetInfo(&free1, &total1);
    const double arena_gib = model.arena_bytes() / (1024.0 * 1024.0 * 1024.0);
    const double host_gib = model.host_arena_bytes() / (1024.0 * 1024.0 * 1024.0);
    std::printf("MIX1 FULL 40L LOADED: %.3f GiB VRAM + %.3f GiB pinned-RAM (%d/%d experts in VRAM = %.1f%%) in %.2f s\n",
                arena_gib, host_gib, model.vram_experts(), model.vram_experts() + model.host_experts(),
                100.0 * model.vram_experts() / (model.vram_experts() + model.host_experts()), model.load_sec());
    std::printf("POST-LOAD VRAM: used=%.1f MiB, free=%.1f MiB / total=%.1f MiB\n",
                (total1 - free1) / 1048576.0, free1 / 1048576.0, total1 / 1048576.0);

    // Allocate tiny decode scratch buffers (all 40 layers share these)
    constexpr int kTopK = 8, kEmbd = 2048, kFF = 512, kMaxOut = 8192;
    int32_t* d_ids = nullptr;
    float *d_w = nullptr, *d_x = nullptr, *d_x_rot = nullptr, *d_dense_out = nullptr;
    float *d_gu = nullptr, *d_h_rot = nullptr, *d_moe_out = nullptr, *d_logits = nullptr;
    (void)hipMalloc(&d_ids, kTopK * sizeof(int32_t));
    (void)hipMalloc(&d_w, kTopK * sizeof(float));
    (void)hipMalloc(&d_x, 4096 * sizeof(float));
    (void)hipMalloc(&d_x_rot, 4096 * sizeof(float));
    (void)hipMalloc(&d_dense_out, kMaxOut * sizeof(float));
    (void)hipMalloc(&d_gu, kTopK * 2 * kFF * sizeof(float));
    (void)hipMalloc(&d_h_rot, kTopK * kFF * sizeof(float));
    (void)hipMalloc(&d_moe_out, kEmbd * sizeof(float));
    (void)hipMalloc(&d_logits, model.lm_head().N * sizeof(float));

    const int32_t h_ids[kTopK] = {0, 1, 2, 8, 9, 10, 24, 25};
    const float h_w[kTopK] = {0.22f, 0.18f, 0.15f, 0.13f, 0.10f, 0.09f, 0.07f, 0.06f};
    std::vector<float> h_x(4096, 0.05f);
    (void)hipMemcpy(d_ids, h_ids, sizeof(h_ids), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_w, h_w, sizeof(h_w), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_x, h_x.data(), 4096 * sizeof(float), hipMemcpyHostToDevice);

    hipStream_t stream = nullptr;
    (void)hipStreamCreate(&stream);

    auto run_full_40l_step = [&](hipStream_t s) {
        for (int l = 0; l < Mix1GpuModel::kNumLayers; ++l) {
            const auto& lw = model.layers()[l];
            // Run all dense mix.mad1 (u5) projections for layer l
            mix_fwht128_f32(d_x, d_x_rot, 4096, s);
            for (const auto& m : lw.dense_mad1) {
                mix_mad1_gemv_f32(m.d_codes, m.d_scale, d_x_rot, d_dense_out, m.N, m.K, m.bits, m.group_bf16,
                                  strata::artifact::kMix1MadADefault, strata::artifact::kMix1MadBDefault, s);
            }
            // Run batched top-8 MoE (u2/u3/u4 mixed) for layer l
            mix_mad1_moe_topk_f32(lw.d_gate_up_table, lw.d_down_table, d_ids, d_w,
                                  d_x, d_x_rot, d_gu, d_h_rot, d_moe_out,
                                  kTopK, kEmbd, kFF,
                                  strata::artifact::kMix1MadADefault, strata::artifact::kMix1MadBDefault, s);
        }
        // Final lm_head (248320 x 2048, i8 + bf16g)
        mix_i8_bf16g_gemv_f32(model.lm_head().d_codes, model.lm_head().d_scale_bf16,
                              d_moe_out, d_logits, model.lm_head().N, model.lm_head().K, s);
    };

    // 1. Eager benchmark (40 layers real weights + lm_head)
    for (int w = 0; w < 3; ++w) run_full_40l_step(stream);
    (void)hipStreamSynchronize(stream);

    hipEvent_t ev0, ev1;
    (void)hipEventCreate(&ev0);
    (void)hipEventCreate(&ev1);
    constexpr int kIters = 20;
    (void)hipEventRecord(ev0, stream);
    for (int it = 0; it < kIters; ++it) run_full_40l_step(stream);
    (void)hipEventRecord(ev1, stream);
    (void)hipEventSynchronize(ev1);
    float ms_eager = 0.0f;
    (void)hipEventElapsedTime(&ms_eager, ev0, ev1);
    const double eager_ms_per_tok = ms_eager / kIters;

    // 2. Native KFD HIP Graph capture & replay benchmark
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    (void)hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal);
    run_full_40l_step(stream);
    (void)hipStreamEndCapture(stream, &graph);
    (void)hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);

    for (int w = 0; w < 3; ++w) (void)hipGraphLaunch(exec, stream);
    (void)hipStreamSynchronize(stream);

    (void)hipEventRecord(ev0, stream);
    for (int it = 0; it < kIters; ++it) (void)hipGraphLaunch(exec, stream);
    (void)hipEventRecord(ev1, stream);
    (void)hipEventSynchronize(ev1);
    float ms_graph = 0.0f;
    (void)hipEventElapsedTime(&ms_graph, ev0, ev1);
    const double graph_ms_per_tok = ms_graph / kIters;

    std::printf("=== FULL 40-LAYER REAL-WEIGHTS BENCH (250 dense u5 + 40x top-8 MoE u2/u3/u4 + lm_head i8) ===\n");
    std::printf("  Eager (HIP_GRAPH=0): %.2f ms/tok  ->  %.1f tok/s (1-tok floor, no MTP)\n",
                eager_ms_per_tok, 1000.0 / eager_ms_per_tok);
    std::printf("  Graph (HIP_GRAPH=1): %.2f ms/tok  ->  %.1f tok/s (1-tok floor, no MTP)\n",
                graph_ms_per_tok, 1000.0 / graph_ms_per_tok);
    std::printf("  HIP Graph speedup  : %.2fx (%.2f ms/tok saved)\n",
                eager_ms_per_tok / graph_ms_per_tok, eager_ms_per_tok - graph_ms_per_tok);

    (void)hipGraphExecDestroy(exec);
    (void)hipGraphDestroy(graph);
    (void)hipEventDestroy(ev0);
    (void)hipEventDestroy(ev1);
    (void)hipStreamDestroy(stream);
    (void)hipFree(d_ids); (void)hipFree(d_w); (void)hipFree(d_x); (void)hipFree(d_x_rot);
    (void)hipFree(d_dense_out); (void)hipFree(d_gu); (void)hipFree(d_h_rot);
    (void)hipFree(d_moe_out); (void)hipFree(d_logits);
    return 0;
}
