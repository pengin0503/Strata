// src/q4lite/q4_spec.cu - see q4_spec.hpp.  Plain float32 / int32 kernels, no tensor cores, no PTX.
#include "q4_spec.hpp"

namespace strata::q4lite::gpu {

namespace {
__global__ void accept_kernel(const int* __restrict__ am, const int* __restrict__ ids, int N, int* __restrict__ keep) {
    if (threadIdx.x != 0) return;
    int k = 1;
    while (k < N && am[k - 1] == ids[k]) ++k;
    *keep = k;
}
__device__ __forceinline__ float siluf2(float x) { return x / (1.0f + expf(-x)); }

__global__ void ple_conv_only_kernel(float* __restrict__ h, const float* __restrict__ gv, const float* __restrict__ gvn, const float* __restrict__ w, const float* __restrict__ hist,
                                     int N, int ch, int K, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= ch) return;
    const int H = (K - 1) * dil;
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int src = t - (K - 1 - j) * dil;
        const float x = src >= 0 ? gvn[static_cast<size_t>(src) * ch + c] : hist[static_cast<size_t>(c) * H + (H + src)];
        acc += w[static_cast<size_t>(c) * K + j] * x;
    }
    const size_t at = static_cast<size_t>(t) * ch + c;
    h[at] += gv[at] + siluf2(acc);
}
__global__ void ple_hist_keep_kernel(const float* __restrict__ gvn, const float* __restrict__ hist, float* __restrict__ out, const int* __restrict__ keep, int ch, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ch * H) return;
    const int c = i / H, k = i % H;
    const int p = *keep + k - H;
    out[i] = p >= 0 ? gvn[static_cast<size_t>(p) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
}
__global__ void refresh_ids_kernel(const int* __restrict__ win, const int* __restrict__ am, const int* __restrict__ keep, int n, int* __restrict__ out) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int k = *keep;
    out[i] = i < k - 1 ? win[i + 1] : (i == k - 1 ? am[k - 1] : 0);
}
__global__ void select_row_kernel(const float* __restrict__ R, const int* __restrict__ keep, int n, int HD, float* __restrict__ out) {
    const int row = keep ? *keep - 1 : n - 1;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < HD; i += gridDim.x * blockDim.x) out[i] = R[static_cast<size_t>(row) * HD + i];
}
__global__ void scalar_sum_kernel(int* dst, const int* a, const int* b, int add) {
    if (threadIdx.x == 0) *dst = *a + (b ? *b : 0) + add;
}
__global__ void pack_report_kernel(const int* keep, const int* am, const int* dr, const float* conf, int* report) {
    const int i = threadIdx.x;
    if (i == 0) report[0] = *keep;
    if (i < 16) report[1 + i] = am[i];
    if (i < 8) report[17 + i] = dr[i];
    if (i < 8) report[25 + i] = __float_as_int(conf[i]);
}
__global__ void top1_prob_kernel(const float* __restrict__ lg, int n, float* __restrict__ out) {
    __shared__ float sh[32];
    float mx = -3.0e38f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) mx = fmaxf(mx, lg[i]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : -3.0e38f;
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (threadIdx.x == 0) sh[0] = v;
    }
    __syncthreads();
    mx = sh[0];
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += __expf(lg[i] - mx);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) t += sh[w];
        *out = 1.0f / t;
    }
}
__global__ void tail_prep_kernel(const int* __restrict__ win, const int* __restrict__ am, const int* __restrict__ keep, const float* __restrict__ R, int N, int T, int HD,
                                 const int* __restrict__ p0, int* __restrict__ ids_out, float* __restrict__ R_out, int* __restrict__ aux) {
    const int k = *keep;
    const int s = k > T ? k - T : 0;
    const int i = blockIdx.y;
    const int r = s + i < N - 1 ? s + i : N - 1;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < HD; c += gridDim.x * blockDim.x) R_out[static_cast<size_t>(i) * HD + c] = R[static_cast<size_t>(r) * HD + c];
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int rr = s + i;
        ids_out[i] = rr < k - 1 ? win[rr + 1] : (rr == k - 1 ? am[k - 1] : 0);
        if (i == 0) { aux[0] = *p0 + s; aux[1] = k - s; }
    }
}
__global__ void logits_filter_rows_kernel(const float* __restrict__ lg, int V, float margin, FilteredLogitsRow* __restrict__ out) {
    __shared__ float sh_max[32];
    __shared__ int sh_cnt;
    __shared__ int sh_nan;

    const float* row_lg = lg + static_cast<size_t>(blockIdx.x) * V;
    FilteredLogitsRow* out_row = out + blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    if (tid == 0) { sh_cnt = 0; sh_nan = 0; }
    __syncthreads();

    float mx = -3.402823466e38f;
    for (int base_i = 0; base_i < V; base_i += blockDim.x) {
        const int i = base_i + tid;
        if (i < V) {
            const float x = row_lg[i];
            if (x != x) atomicOr(&sh_nan, 1);
            mx = fmaxf(mx, x);
        }
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) sh_max[warp] = mx;
    __syncthreads();
    if (tid < 32) {
        float v = tid < nwarps ? sh_max[tid] : -3.402823466e38f;
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (tid == 0) sh_max[0] = v;
    }
    __syncthreads();

    if (sh_nan != 0) {
        if (tid == 0) { out_row->count = kLogitsFilterCap + 1; out_row->max_val = 0.0f; }
        return;
    }

    const float row_max = sh_max[0];
    const float thresh = row_max - (margin > 0.0f ? margin : 0.0f);
    const unsigned lower_mask = (1u << lane) - 1u;
    for (int base_i = 0; base_i < V; base_i += blockDim.x) {
        const int i = base_i + tid;
        const float x = (i < V) ? row_lg[i] : 0.0f;
        const int pass = (i < V && x >= thresh) ? 1 : 0;
        const unsigned mask = __ballot_sync(0xffffffffu, pass);
        if (mask != 0u) {
            const int wcnt = __popc(mask);
            int base = 0;
            if (lane == 0) base = atomicAdd(&sh_cnt, wcnt);
            base = __shfl_sync(0xffffffffu, base, 0);
            if (pass) {
                const int pos = base + __popc(mask & lower_mask);
                if (pos < kLogitsFilterCap) {
                    out_row->ids[pos] = i;
                    out_row->vals[pos] = x;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        out_row->count = sh_cnt;
        out_row->max_val = row_max;
    }
}
}  // namespace

void tail_prep(const int* win, const int* am, const int* keep, const float* R, int N, int T, int HD, const int* p0, int* ids_out, float* R_out, int* aux, cudaStream_t s) {
    tail_prep_kernel<<<dim3((HD + 255) / 256, T), 256, 0, s>>>(win, am, keep, R, N, T, HD, p0, ids_out, R_out, aux);
}

void spec_accept(const int* am, const int* ids, int N, int* keep, cudaStream_t s) { accept_kernel<<<1, 32, 0, s>>>(am, ids, N, keep); }
void ple_conv_only(float* h, const float* gv, const float* gvn, const float* w, const float* hist, int N, int ch, int K, int dil, cudaStream_t s) {
    ple_conv_only_kernel<<<dim3((ch + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, N, ch, K, dil);
}
void ple_hist_commit(const float* gvn, float* hist, float* scratch, const int* keep, int ch, int K, int dil, cudaStream_t s) {
    const int H = (K - 1) * dil;
    ple_hist_keep_kernel<<<(ch * H + 255) / 256, 256, 0, s>>>(gvn, hist, scratch, keep, ch, H);
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(ch) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}
void build_refresh_ids(const int* win, const int* am, const int* keep, int n, int* out, cudaStream_t s) { refresh_ids_kernel<<<1, 32, 0, s>>>(win, am, keep, n, out); }
void select_row(const float* R, const int* keep, int n, int HD, float* out, cudaStream_t s) { select_row_kernel<<<(HD + 255) / 256, 256, 0, s>>>(R, keep, n, HD, out); }
void scalar_sum(int* dst, const int* a, const int* b, int add, cudaStream_t s) { scalar_sum_kernel<<<1, 32, 0, s>>>(dst, a, b, add); }
void pack_report(const int* keep, const int* am, const int* dr, const float* conf, int* report, cudaStream_t s) { pack_report_kernel<<<1, 32, 0, s>>>(keep, am, dr, conf, report); }
void top1_prob(const float* lg, int n, float* out, cudaStream_t s) { top1_prob_kernel<<<1, 1024, 0, s>>>(lg, n, out); }
void logits_filter_rows(const float* lg, int N, int V, float margin, FilteredLogitsRow* out, cudaStream_t s) {
    if (N <= 0 || V <= 0) return;
    logits_filter_rows_kernel<<<N, 1024, 0, s>>>(lg, V, margin, out);
}

}  // namespace strata::q4lite::gpu
