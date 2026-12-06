// src/q4lite/q4_spec.hpp - the small device kernels of the graph-based speculative cycle (verify window -> accept -> commit -> drafter), launch-only (capturable).
#pragma once

#include <cuda_runtime.h>

namespace strata::q4lite::gpu {

void spec_accept(const int* am, const int* ids, int N, int* keep, cudaStream_t s);
void ple_conv_only(float* h, const float* gv, const float* gvn, const float* w, const float* hist, int N, int ch, int K, int dil, cudaStream_t s);
void ple_hist_commit(const float* gvn, float* hist, float* scratch, const int* keep, int ch, int K, int dil, cudaStream_t s);
void build_refresh_ids(const int* win, const int* am, const int* keep, int n, int* out, cudaStream_t s);
void select_row(const float* R, const int* keep, int n, int HD, float* out, cudaStream_t s);
void tail_prep(const int* win, const int* am, const int* keep, const float* R, int N, int T, int HD, const int* p0, int* ids_out, float* R_out, int* aux, cudaStream_t s);
void scalar_sum(int* dst, const int* a, const int* b, int add, cudaStream_t s);
void pack_report(const int* keep, const int* am, const int* dr, const float* conf, int* report, cudaStream_t s);
void top1_prob(const float* lg, int n, float* out, cudaStream_t s);

constexpr int kLogitsFilterCap = 256;

struct alignas(64) FilteredLogitsRow {
    int ids[kLogitsFilterCap];      // 1024 B
    float vals[kLogitsFilterCap];   // 1024 B
    int count;                      // total surviving tokens (> kLogitsFilterCap => overflow)
    float max_val;                  // row maximum logit
};
static_assert(sizeof(FilteredLogitsRow) == 2112, "FilteredLogitsRow layout (8 rows = 16.5 KiB)");

void logits_filter_rows(const float* lg, int N, int V, float margin, FilteredLogitsRow* out, cudaStream_t s);

}  // namespace strata::q4lite::gpu
