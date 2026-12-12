// Split from engine/src/kernels/cuda/qsa_prompt_attn.cu (Wave 23 modular split: v2 int8 KV & split-decode kernels).
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) EXCLUSIVE:
//   - Dead CUDA sm_75 (Turing Smem2T/mma16816) and sm_80 (Ampere cp.async/mma16816) PTX paths stripped.
//   - RX 7800 XT uses native RDNA3 Wave32 WMMA in qsa_prompt_attn_wmma.cuh.
//   - Preserves interface symbols (CH2, Smem2, prompt_attn_i8_kernel, decode_attn_i8_split_kernel,
//     decode_attn_merge_kernel with tuned __launch_bounds__(HD, 4), launch_i8).
namespace {

constexpr int CH2 = 32;

struct Smem2 {
    int8_t kv[2][4][2][CH2][64];
    float sc[2][4][2][CH2];
    float part[4][16][CH2 + 1];
    float p[16][CH2 + 1];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__global__ void __launch_bounds__(THREADS, 2) prompt_attn_i8_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                    const int32_t* __restrict__ ids,
                                                                    const int32_t* __restrict__ steps, int n_kv_heads,
                                                                    int page_size, float scale_log2,
                                                                    float* __restrict__ attn, int cap) {
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads;
    (void) page_size; (void) scale_log2; (void) attn; (void) cap;
}

__global__ void __launch_bounds__(THREADS, 2) decode_attn_i8_split_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                          const int32_t* __restrict__ ids,
                                                                          const int32_t* __restrict__ steps, int n_kv_heads,
                                                                          int page_size, float scale_log2,
                                                                          float* __restrict__ part, int cap) {
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads;
    (void) page_size; (void) scale_log2; (void) part; (void) cap;
}

// The splits of each (query, head) merged with the log-sum-exp rescale (base 2), in split order;
// a block per (query, head), a thread per dimension (HD = 256 -> 8 Wave32s, 4 blocks/CU on gfx1101).
__global__ void __launch_bounds__(HD, 4) decode_attn_merge_kernel(const float* __restrict__ part, int n_head, int nsp,
                                                                  float* __restrict__ attn) {
    const int qi = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const size_t qs = (size_t) qi * nsp * n_head * (HD + 2);
    float M = -INFINITY;
    for (int s = 0; s < nsp; ++s) M = fmaxf(M, part[qs + (size_t) s * n_head * (HD + 2) + (size_t) n_head * HD + 2 * h]);
    float L = 0.0f, o = 0.0f;
    for (int s = 0; s < nsp; ++s) {
        const float* ps = part + qs + (size_t) s * n_head * (HD + 2);
        const float m = ps[(size_t) n_head * HD + 2 * h], l = ps[(size_t) n_head * HD + 2 * h + 1];
        const float w = m == -INFINITY ? 0.0f : exp2f(m - M);
        L = fmaf(l, w, L);
        o = fmaf(ps[(size_t) h * HD + d], w, o);
    }
    attn[((size_t) qi * n_head + h) * HD + d] = L > 0.0f ? o * (1.0f / L) : 0.0f;
}

bool launch_i8(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
               const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap;
    (void) s; (void) attn; (void) n_q; (void) st;
    return false;
}

}  // namespace
