// src/q4lite/q4_mtp.cu - see q4_mtp.hpp.  The MTP layer on plain fp32 weights (BF16 on file, widened at load), the routed experts through KEXP's kernels (the sidecar's own
// Section 3 / 4, layer_base 0), the attention through q4_attn (own KV cache and indexer state), and the greedy speculative loop.
#include "q4_mtp.hpp"
#include "strata/core/format_agnostic_opt.hpp"
#include "strata/core/phase_sampling.hpp"
#include "strata/spec/mtp_cum_window.hpp"

#include "q4_attn.hpp"
#include "q4_elastic.hpp"
#include "q4_glue.hpp"
#include "q4_kv_elastic.hpp"
#include "q4_moe.hpp"
#include "q4_spec.hpp"
#include "ling32_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "q4_env.hpp"
#include <cstring>
#include <functional>
#include <map>
#include <random>

namespace strata::q4lite {

namespace L = strata::ling32::gpu;

namespace {

bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

// ---- HIP / Wave32 portability & opt-in gfx1101 Wave32 toggle (default OFF, ΔKLD = 0.0 when unset)
inline bool mtp_wave32_enabled() {
    static const bool on = [] {
        return env_is_one("STRATA_Q4_MTP_WAVE32");
    }();
    return on;
}

inline bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

// 32-lane sub-wave reduction: exact Wave32 on CUDA & gfx1101, and safe 32-lane partitioned shuffle on Wave64 HIP targets.
__device__ __forceinline__ float mtp_warp32_reduce_sum(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor(v, o, 32);
#else
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
#endif
    return v;
}

// ---- small kernels
// out[r][i] = x[r][i] * rsqrt(mean_i x[r][i]^2 + eps) * w[i]   (w = 1 + raw weight; one block per row, any dim)
__global__ void __launch_bounds__(256) rms_rows_kernel(const float* __restrict__ x, const float* __restrict__ w, int dim, float eps, float* __restrict__ out) {
    __shared__ float sh[32];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) acc += xr[i] * xr[i];
    acc = mtp_warp32_reduce_sum(acc);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    float* o = out + static_cast<size_t>(blockIdx.x) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) o[i] = xr[i] * inv * w[i];
}
// Opt-in Wave32 vectorized RMSNorm (STRATA_Q4_MTP_WAVE32=1): 128-bit float4 I/O; single-pass register-cached for dim == 2048 (zero local-array spills).
__global__ void __launch_bounds__(256) rms_rows_w32_kernel(const float* __restrict__ x, const float* __restrict__ w, int dim, float eps, float* __restrict__ out) {
    __shared__ float sh[8];
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(blockIdx.x) * dim);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(out + static_cast<size_t>(blockIdx.x) * dim);
    const int dim4 = dim >> 2;
    if (dim == 2048) {
        const float4 v0 = x4[threadIdx.x];
        const float4 v1 = x4[threadIdx.x + 256];
        float acc = (v0.x * v0.x + v0.y * v0.y) + (v0.z * v0.z + v0.w * v0.w)
                  + (v1.x * v1.x + v1.y * v1.y) + (v1.z * v1.z + v1.w * v1.w);
        acc = mtp_warp32_reduce_sum(acc);
        if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += sh[i];
        const float inv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        const float4 ww0 = w4[threadIdx.x];
        const float4 ww1 = w4[threadIdx.x + 256];
        o4[threadIdx.x] = make_float4(v0.x * inv * ww0.x, v0.y * inv * ww0.y, v0.z * inv * ww0.z, v0.w * inv * ww0.w);
        o4[threadIdx.x + 256] = make_float4(v1.x * inv * ww1.x, v1.y * inv * ww1.y, v1.z * inv * ww1.z, v1.w * inv * ww1.w);
        return;
    }
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim4; i += 256) {
        const float4 v = x4[i];
        acc += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
    acc = mtp_warp32_reduce_sum(acc);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += sh[i];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    for (int i = threadIdx.x; i < dim4; i += 256) {
        const float4 v = x4[i];
        const float4 ww = w4[i];
        o4[i] = make_float4(v.x * inv * ww.x, v.y * inv * ww.y, v.z * inv * ww.z, v.w * inv * ww.w);
    }
}
// R[t][c][d] = h2[t][c][d] + e2[t][d]      grid (ceil(hc*D/256), n)
__global__ void __launch_bounds__(256) add_bcast_kernel(const float* __restrict__ h2, const float* __restrict__ e2, int hc, int D, float* __restrict__ R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= hc * D) return;
    const size_t at = static_cast<size_t>(t) * hc * D + i;
    R[at] = h2[at] + e2[static_cast<size_t>(t) * D + (i % D)];
}
// Opt-in Wave32 vectorized broadcast add (STRATA_Q4_MTP_WAVE32=1): removes runtime % D, reuses e2[t][d4] across hc streams, 128-bit float4 I/O.
__global__ void __launch_bounds__(256) add_bcast_w32_kernel(const float* __restrict__ h2, const float* __restrict__ e2, int hc, int D, float* __restrict__ R) {
    const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int D4 = D >> 2;
    if (d4 >= D4) return;
    const int t = blockIdx.y;
    const float4 ev = reinterpret_cast<const float4*>(e2 + static_cast<size_t>(t) * D)[d4];
    const size_t t_base = static_cast<size_t>(t) * hc * D;
    for (int c = 0; c < hc; ++c) {
        const size_t off = t_base + static_cast<size_t>(c) * D;
        const float4 hv = reinterpret_cast<const float4*>(h2 + off)[d4];
        reinterpret_cast<float4*>(R + off)[d4] = make_float4(hv.x + ev.x, hv.y + ev.y, hv.z + ev.z, hv.w + ev.w);
    }
}
__global__ void __launch_bounds__(256) clamp_ids_kernel(const int* __restrict__ ids, int limit, int n, int* __restrict__ out) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = ids[i] < limit ? ids[i] : 0;
}
__global__ void __launch_bounds__(32) gather_token_kernel(const int* __restrict__ ids, const int* __restrict__ idx, int* __restrict__ out) {
    if (threadIdx.x == 0) *out = ids[*idx];
}
__global__ void __launch_bounds__(256) swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float a = g[i]; out[i] = a / (1.0f + expf(-a)) * u[i]; }
}
// Opt-in Wave32 vectorized SwiGLU (STRATA_Q4_MTP_WAVE32=1): 128-bit float4 loads/stores, bit-identical math.
__global__ void __launch_bounds__(256) swiglu_w32_kernel(const float* __restrict__ g, const float* __restrict__ u, int n4, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 gv = reinterpret_cast<const float4*>(g)[i];
    const float4 uv = reinterpret_cast<const float4*>(u)[i];
    reinterpret_cast<float4*>(out)[i] = make_float4(
        gv.x / (1.0f + expf(-gv.x)) * uv.x,
        gv.y / (1.0f + expf(-gv.y)) * uv.y,
        gv.z / (1.0f + expf(-gv.z)) * uv.z,
        gv.w / (1.0f + expf(-gv.w)) * uv.w);
}
// Opt-in Wave32 fused hc_down_act + w_up GEMV + hc_mix (STRATA_Q4_MTP_WAVE32=1):
// 1 Wave32 per output feature d, coalesced reads of w_up along hc_rank, zero LDS bank conflicts on st[256], eliminates u[n, hc*D] global traffic (3 launches -> 1).
__global__ void __launch_bounds__(256) hc_up_mix_f32_w32_kernel(
    const float* __restrict__ w_up, const float* __restrict__ t_in, const float* __restrict__ hn,
    int hc, int D, int hc_rank, float* __restrict__ xout) {
    __shared__ float st[256];
    const int tok = blockIdx.y;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float* t_row = t_in + static_cast<size_t>(tok) * hc_rank;
    for (int r = threadIdx.x; r < hc_rank; r += 256) {
        const float v = t_row[r] * inv_hc;
        st[r] = v / (1.0f + expf(-v));
    }
    __syncthreads();
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 8 + wid;
    if (d >= D) return;
    const size_t tok_hd = static_cast<size_t>(tok) * hc * D;
    float mix = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t row = static_cast<size_t>(c) * D + d;
        const float* w_row = w_up + row * hc_rank;
        float uv = 0.0f;
        for (int r = lane; r < hc_rank; r += 32) uv += w_row[r] * st[r];
        uv = mtp_warp32_reduce_sum(uv);
        if (lane == 0) {
            const float sig = 1.0f / (1.0f + expf(-uv));
            mix += sig * hn[tok_hd + row];
        }
    }
    if (lane == 0) xout[static_cast<size_t>(tok) * D + d] = mix * inv_hc;
}

}  // namespace

struct Q4Mtp::Impl {
    struct Hc { const float *norm = nullptr, *down = nullptr, *up = nullptr, *inject = nullptr; };
    Q4Cfg c;
    int device = 0;
    // weights (fp32)
    float* warena = nullptr;
    size_t warena_bytes = 0;
    const float *emb_n1 = nullptr, *hid_n1 = nullptr, *fc_emb = nullptr, *fc_hid = nullptr;
    Hc ahc, mhc, fhc;
    const float *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *w_ix = nullptr;
    const float *router = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_d = nullptr, *sh_gate = nullptr;
    float* gamma = nullptr;     // q_g | k_g | ixq_g | ixk_g (1 + w)
    AttnWeights aw;
    // experts
    uint8_t* sec4 = nullptr;
    ExpertDesc* d_experts = nullptr;
    const uint8_t** slab_tab = nullptr;
    uint64_t expert_bytes = 0;
    // runtime
    const GpuModel* tgt = nullptr;
    cudaStream_t s = nullptr;
    int M = 0, max_ctx = 0;
    int last_n = 0;
    AttnShape as;
    AttnState ast;
    AttnScratch asc;
    AttnOptions aopt;
    void* arena = nullptr;      // scratch + KV
    size_t arena_bytes = 0;
    int* d_ids = nullptr;
    int* d_arg = nullptr;
    float *E = nullptr, *Ex = nullptr, *en = nullptr, *e2 = nullptr, *HN = nullptr, *H2 = nullptr, *Rm = nullptr, *hn = nullptr, *u = nullptr, *t = nullptr, *raw = nullptr, *x = nullptr,
          *y = nullptr, *xr = nullptr, *pq = nullptr, *pk = nullptr, *pv = nullptr, *pix = nullptr, *po = nullptr, *rlog = nullptr, *rw = nullptr, *shg = nullptr, *shu = nullptr,
          *sha = nullptr, *shy = nullptr, *sg = nullptr, *gu = nullptr, *act = nullptr, *ye = nullptr, *lg = nullptr, *xlast = nullptr;
    int* ridx = nullptr;
    int* moe_ctr = nullptr;
    gpu::GroupWork gw;
    bool have_gw = false;
    double load_seconds = 0;
    std::map<std::string, double> prof;
    long prof_calls = 0;
    // graph-based speculative cycle
    AttnWinDev win;
    AttnVerifyBuf vb;
    int K = 2;
    KvElastic kv_el;
    bool use_kv_el = false;
    bool ensure_kv(int need_cells, std::string& err) {
        if (!use_kv_el) return true;
        if (need_cells > max_ctx) { err = "MTP elastic KV: context full"; return false; }
        const int64_t want = std::max<int64_t>(need_cells, 0);
        if (want <= kv_el.cells_mapped()) return true;
        return kv_el.ensure(want, err);
    }
    bool use_graphs = true;
    int head_rows = 0;              // 0: the full vocabulary
    // embed_tokens on the host (12 GB cards): the drafter keeps its own device copy of the first emb_rows rows (S8_K); other ids embed as id 0 (only the draft quality suffers)
    uint8_t* emb_dev = nullptr;
    int emb_rows = 0;
    int* d_embids = nullptr;
    DevMat screen;                  // the owner's 64K screen head (S4_K [65536, 2048], Section 2 of the target file) + its token ids
    int* d_screen_ids = nullptr;
    void* screen_buf = nullptr;
    int* d_screen_idx = nullptr;
    int screen_rows = 0;
    bool use_screen = false;
    bool subset_active = true;
    float* Rsel = nullptr;          // [hc*D] the drafter's residual streams of the selected row (input of the next draft step)
    int *d_dr = nullptr, *d_pn = nullptr, *d_pos = nullptr, *d_report = nullptr;
    float* d_conf = nullptr;        // [8] the draft head's top-1 probability of each draft of the round (--mtp-conf)
    float* conf_dst = nullptr;       // where the next head pass writes its confidence (nullptr: not computed)
    int* h_report = nullptr;        // pinned
    cudaGraphExec_t gstep[9] = {nullptr}, gref[17] = {nullptr}, gref_t[17] = {nullptr};
    int gstate_ref_t[17] = {0};
    int tail = 0;                   // --mtp-tail T: refresh only the last T kept rows of a window (0 = all rows, as before)
    float* d_Rtail = nullptr;       // [T][hc*D] the tail rows
    int* d_aux = nullptr;           // [2]: position of the first tail row, rows kept among the T
    int gstate_step[9] = {0}, gstate_ref[17] = {0};

    bool body(int n, const float* d_R, const int* ids_dev, int mode, int pos0, const int* keep_dev, int* d_tok_out, const std::function<void(const char*)>& sec, std::string& err);
    bool draft_step(int j, std::string& err);
    bool run_graph(cudaGraphExec_t& ge, int& state, const std::function<bool(cudaStream_t)>& body_fn, std::string& err);

    void hc_read(const Hc& w, const float* R, int n, bool inject, float* xout) {
        gpu::hc_norm(R, w.norm, n, c.hc, c.D, c.eps, hn, s);
        L::gemv_f32(w.down, c.hc_rank, c.hcD(), hn, n, t, s);
        if (mtp_wave32_enabled() && c.hc_rank <= 256) {
            hc_up_mix_f32_w32_kernel<<<dim3((c.D + 7) / 8, n), 256, 0, s>>>(w.up, t, hn, c.hc, c.D, c.hc_rank, xout);
        } else {
            gpu::hc_down_act(t, n, c.hc_rank, c.hc, s);
            L::gemv_f32(w.up, c.hcD(), c.hc_rank, t, n, u, s);
            gpu::hc_mix(u, hn, n, c.hc, c.D, xout, s);
        }
        if (inject) L::gemv_f32(w.inject, c.hc, c.hcD(), hn, n, raw, s);
    }
    void moe_routed(int n) {
        static const bool use_fused = strata::core::resolve_fusion_flag("STRATA_Q4_FUSED", /*fallback_mega_fuse=*/true);
        const int P = n * c.top_k;
        if (use_fused && n == 1 && moe_ctr && gpu::moe_experts_fused_ok(c.top_k, c.D, c.I_moe)) {
            gpu::moe_experts_fused(sec4, d_experts, 0, ridx, c.top_k, c.D, c.I_moe, xr, 0.0f, false, gu, ye, moe_ctr, slab_tab, s);
        } else if (n >= 16 && have_gw) {
            gpu::grouped_route(gw, ridx, P, s);
            gpu::grouped_gu(gw, sec4, d_experts, 0, slab_tab, P, c.top_k, c.D, c.I_moe, xr, gu, s);
            gpu::moe_act(sec4, d_experts, 0, ridx, gu, n, c.top_k, c.I_moe, 0.0f, false, act, false, s, slab_tab);
            gpu::grouped_dn(gw, sec4, d_experts, 0, slab_tab, P, c.top_k, c.D, c.I_moe, act, ye, s);
        } else {
            gpu::moe_gu(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, xr, false, gu, s, slab_tab);
            gpu::moe_act(sec4, d_experts, 0, ridx, gu, n, c.top_k, c.I_moe, 0.0f, false, act, false, s, slab_tab);
            gpu::moe_dn(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, act, false, ye, s, slab_tab);
        }
    }
};

Q4Mtp::Q4Mtp() : p_(new Impl) {}
Q4Mtp::~Q4Mtp() { destroy(); }

namespace {
// reads a Section 1 tensor as fp32 (BF16 / F32), optionally + 1 (norm weights stored raw)
bool read_vec(const Q4File& f, const std::string& name, int64_t numel, float add, std::vector<float>& v, std::string& err) {
    const TensorInfo* t = f.man().find(name);
    if (!t) { err = "the MTP file has no tensor " + name; return false; }
    if (t->numel() != numel) { err = "tensor " + name + " has " + std::to_string(t->numel()) + " elements, expected " + std::to_string(numel); return false; }
    if (!f.read_float(*t, 1, v, err)) return false;
    if (add != 0.0f) for (float& x : v) x += add;
    return true;
}
}  // namespace

bool Q4Mtp::load(const Q4File& f, int device, std::string& err) {
    destroy();
    Impl& I = *p_;
    const auto t0 = std::chrono::steady_clock::now();
    I.c = f.cfg();
    I.device = device;
    const Q4Cfg& c = I.c;
    if (!cu_ok(cudaSetDevice(device), "cudaSetDevice", err)) return false;
    if (f.man().shard_role.rfind("mtp", 0) != 0) { err = "not an MTP sidecar (shard_role '" + f.man().shard_role + "')"; return false; }
    // ---- trunk: one fp32 arena
    struct Item { std::string name; int64_t numel; float add; const float** dst; };
    const std::string a = "mtp.layers.0.attn_hyper_connection.", m = "mtp.layers.0.mlp_hyper_connection.", fh = "mtp.hyper_connection_mixer.", sa = "mtp.layers.0.self_attn.", ml = "mtp.layers.0.mlp.";
    const int64_t D = c.D, HD = c.hcD(), R = c.hc_rank;
    std::vector<Item> items = {
        {"mtp.pre_fc_norm_embedding.weight", D, 1.0f, &I.emb_n1}, {"mtp.pre_fc_norm_hidden.weight", HD, 1.0f, &I.hid_n1},
        {"mtp.fc_embedding.weight", D * D, 0, &I.fc_emb}, {"mtp.fc_hidden.weight", D * D, 0, &I.fc_hid},
        {a + "hc_norm.weight", HD, 0, &I.ahc.norm}, {a + "input_mix_weight_down.weight", R * HD, 0, &I.ahc.down}, {a + "input_mix_weight_up.weight", R * HD, 0, &I.ahc.up},
        {a + "block_inject_weight.weight", c.hc * HD, 0, &I.ahc.inject},
        {m + "hc_norm.weight", HD, 0, &I.mhc.norm}, {m + "input_mix_weight_down.weight", R * HD, 0, &I.mhc.down}, {m + "input_mix_weight_up.weight", R * HD, 0, &I.mhc.up},
        {m + "block_inject_weight.weight", c.hc * HD, 0, &I.mhc.inject},
        {fh + "hc_norm.weight", HD, 0, &I.fhc.norm}, {fh + "input_mix_weight_down.weight", R * HD, 0, &I.fhc.down}, {fh + "input_mix_weight_up.weight", R * HD, 0, &I.fhc.up},
        {sa + "q_proj.weight", int64_t(c.n_head) * 2 * c.head_dim * D, 0, &I.wq}, {sa + "k_proj.weight", int64_t(c.kv_dim()) * D, 0, &I.wk}, {sa + "v_proj.weight", int64_t(c.kv_dim()) * D, 0, &I.wv},
        {sa + "o_proj.weight", D * c.q_dim(), 0, &I.wo}, {sa + "indexer.index_qk_proj.weight", int64_t(c.ix_heads + c.ix_kv_heads) * c.ix_dim * D, 0, &I.w_ix},
        {ml + "gate.weight", int64_t(c.n_exp) * D, 0, &I.router}, {ml + "shared_expert.gate_proj.weight", int64_t(c.I_shared) * D, 0, &I.sh_g},
        {ml + "shared_expert.up_proj.weight", int64_t(c.I_shared) * D, 0, &I.sh_u}, {ml + "shared_expert.down_proj.weight", D * c.I_shared, 0, &I.sh_d},
        {ml + "shared_expert_gate.weight", D, 0, &I.sh_gate},
    };
    size_t total = 0;
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    for (const Item& it : items) total += al(static_cast<size_t>(it.numel) * 4);
    const size_t gam_n = 2 * c.head_dim + 2 * c.ix_dim;
    total += al(gam_n * 4);
    if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.warena), total), "cudaMalloc (MTP weights)", err)) return false;
    I.warena_bytes = total;
    size_t at = 0;
    std::vector<float> v;
    for (const Item& it : items) {
        if (!read_vec(f, it.name, it.numel, it.add, v, err)) return false;
        if (!cu_ok(cudaMemcpy(reinterpret_cast<uint8_t*>(I.warena) + at, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "MTP weights H2D", err)) return false;
        *it.dst = reinterpret_cast<const float*>(reinterpret_cast<uint8_t*>(I.warena) + at);
        at += al(v.size() * 4);
    }
    {   // attention gammas: 1 + w  (q_norm / k_norm [head_dim], indexer q / k layernorm [ix_dim])
        std::vector<float> g;
        const char* names[4] = {"q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight"};
        const int64_t lens[4] = {c.head_dim, c.head_dim, c.ix_dim, c.ix_dim};
        for (int i = 0; i < 4; ++i) {
            if (!read_vec(f, sa + names[i], lens[i], 1.0f, v, err)) return false;
            g.insert(g.end(), v.begin(), v.end());
        }
        I.gamma = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(I.warena) + at);
        if (!cu_ok(cudaMemcpy(I.gamma, g.data(), g.size() * 4, cudaMemcpyHostToDevice), "MTP gammas H2D", err)) return false;
        I.aw = AttnWeights{I.gamma, I.gamma + c.head_dim, I.gamma + 2 * c.head_dim, I.gamma + 2 * c.head_dim + c.ix_dim};
    }
    // ---- experts: Section 4 as one block, the Section 3 directory (layer 0 only)
    {
        // The sidecar's slabs are [W_gu][pad to 256][W_dn] with NO S_xd prefix (02b_cotrain_mtp.py: the gate-up / down codes were encoded from the FWHT-128-rotated true weights,
        // no activation scale).  The kernels expect fp16 S_xd[I] first and read it as a divisor, so the experts are repacked at load into [S_xd = 1.0 x I][W_gu][pad][W_dn].
        const uint64_t tot = f.section_bytes(4), base = f.section_offset(4);
        const size_t sx = static_cast<size_t>(c.I_moe) * 2;
        std::vector<uint8_t> raw(static_cast<size_t>(tot));
        constexpr size_t kStage = 64ull << 20;
        for (uint64_t done = 0; done < tot; done += kStage) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, tot - done));
            if (!f.reader().read_at(base + done, raw.data() + done, n, err)) return false;
        }
        std::vector<ExpertDesc> desc(c.n_exp);
        std::vector<size_t> at(c.n_exp);
        size_t cur = 0;
        for (int e = 0; e < c.n_exp; ++e) {
            const auto& en = f.expert(0, e);
            const size_t gu_b = static_cast<size_t>(2) * c.I_moe * c.D / 256 * sk_bytes(en.gu_code_id), dn_b = static_cast<size_t>(c.D) * c.I_moe / 256 * sk_bytes(en.dn_code_id);
            if (!sk_bytes(en.gu_code_id) || !sk_bytes(en.dn_code_id) || en.expert_id != static_cast<uint32_t>(e) || en.dn_offset < gu_b || en.dn_offset + dn_b > en.body_bytes ||
                en.body_offset + en.body_bytes > tot) {
                err = "MTP expert " + std::to_string(e) + ": unexpected directory entry";
                return false;
            }
            ExpertDesc d;
            d.gu_code = en.gu_code_id;
            d.dn_code = en.dn_code_id;
            d.dn_off = static_cast<int>(sx + en.dn_offset);
            d.body_bytes = static_cast<int>((sx + en.dn_offset + dn_b + 255) / 256 * 256);
            d.off = cur;
            at[e] = cur;
            cur += static_cast<size_t>(d.body_bytes);
            desc[e] = d;
        }
        std::vector<uint8_t> packed(cur, 0);
        for (int e = 0; e < c.n_exp; ++e) {
            const auto& en = f.expert(0, e);
            uint16_t* sxd = reinterpret_cast<uint16_t*>(packed.data() + at[e]);
            for (int i = 0; i < c.I_moe; ++i) sxd[i] = 0x3C00;   // fp16 1.0
            const size_t dn_b = static_cast<size_t>(c.D) * c.I_moe / 256 * sk_bytes(en.dn_code_id);
            std::memcpy(packed.data() + at[e] + sx, raw.data() + en.body_offset, static_cast<size_t>(en.dn_offset) + dn_b);
        }
        raw.clear();
        raw.shrink_to_fit();
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.sec4), cur), "cudaMalloc (MTP experts)", err) ||
            !cu_ok(cudaMemcpy(I.sec4, packed.data(), cur, cudaMemcpyHostToDevice), "MTP experts H2D", err))
            return false;
        I.expert_bytes = cur;
        std::vector<const uint8_t*> slabs(c.n_exp);
        for (int e = 0; e < c.n_exp; ++e) slabs[e] = I.sec4 + desc[e].off;
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_experts), desc.size() * sizeof(ExpertDesc)), "MTP expert table", err) ||
            !cu_ok(cudaMemcpy(I.d_experts, desc.data(), desc.size() * sizeof(ExpertDesc), cudaMemcpyHostToDevice), "MTP expert table H2D", err) ||
            !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.slab_tab), slabs.size() * sizeof(void*)), "MTP slab table", err) ||
            !cu_ok(cudaMemcpy(I.slab_tab, slabs.data(), slabs.size() * sizeof(void*), cudaMemcpyHostToDevice), "MTP slab table H2D", err))
            return false;
    }
    cudaDeviceSynchronize();
    I.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Q4Mtp::init(const GpuModel& target, const EngineOptions& eo, cudaStream_t stream, std::string& err) {
    Impl& I = *p_;
    const Q4Cfg& c = I.c;
    if (!I.warena) { err = "Q4Mtp::init before load"; return false; }
    if (!target.embed.p && !target.h_embed) { err = "MTP: the target has no embed_tokens"; return false; }
    if (!cu_ok(cudaSetDevice(eo.device), "cudaSetDevice", err)) return false;
    I.tgt = &target;
    I.s = stream;
    I.M = std::max(eo.max_tokens, 16);
    I.max_ctx = (eo.max_ctx + 3) / 4 * 4;
    I.as.nh = c.n_head; I.as.nkv = c.n_kv; I.as.hd = c.head_dim; I.as.n_rot = c.rope_dim;
    I.as.ixh = c.ix_heads; I.as.ixd = c.ix_dim; I.as.ixb = c.ix_group; I.as.ix_budget = c.ix_budget;
    const size_t M = I.M, D = c.D, HD = c.hcD();
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    const size_t fl[] = {M * D, M * D, M * D, M * D, M * HD, M * HD, M * HD, M * HD, M * HD, M * c.hc_rank, M * c.hc, M * D, M * D, M * D,
                         M * 2 * c.q_dim(), M * c.kv_dim(), M * c.kv_dim(), M * I.as.ix_width(), M * c.q_dim(), M * c.n_exp, M * c.top_k, M * c.I_shared, M * c.I_shared, M * c.I_shared,
                         M * D, M, M * c.top_k * 2 * c.I_moe, M * c.top_k * c.I_moe, M * c.top_k * D, static_cast<size_t>(c.V), D};
    float** fp[] = {&I.E, &I.Ex, &I.en, &I.e2, &I.HN, &I.H2, &I.Rm, &I.hn, &I.u, &I.t, &I.raw, &I.x, &I.y, &I.xr, &I.pq, &I.pk, &I.pv, &I.pix, &I.po, &I.rlog, &I.rw, &I.shg, &I.shu, &I.sha,
                    &I.shy, &I.sg, &I.gu, &I.act, &I.ye, &I.lg, &I.xlast};
    static_assert(sizeof(fl) / sizeof(fl[0]) == sizeof(fp) / sizeof(fp[0]), "scratch table");
    size_t total = al(M * 4) * 2 + al(M * c.top_k * 4) + al(32 * sizeof(int));   // d_ids, d_arg, ridx, moe_ctr
    for (size_t n : fl) total += al(n * 4);
    const int kv_fmt_was = attn_kv_format();
    const char* q4_draft_kv_fp16_env = std::getenv("STRATA_DRAFT_KV_FP16");
    const bool q4_draft_kv_fp16 = (q4_draft_kv_fp16_env != nullptr && q4_draft_kv_fp16_env[0] == '1');
    struct KvFmtGuard {
        int prev;
        bool active;
        void restore() {
            if (active) {
                attn_set_kv_format(prev);
                active = false;
            }
        }
        ~KvFmtGuard() { restore(); }
    } kv_fmt_guard{kv_fmt_was, false};
    if (q4_draft_kv_fp16) {
        attn_set_kv_format(kKvFp16);
        kv_fmt_guard.active = true;
    }
    const bool want_kv_el = (eo.kv_elastic != nullptr && q4_elastic_mtp_enabled());
    I.use_kv_el = false;
    int kv_np = 0;
    if (want_kv_el) {
        KvPoolSpec sp[4];
        kv_np = attn_kv_pool_specs(I.as, I.max_ctx, sp);
        std::vector<KvElastic::Pool> pools(static_cast<size_t>(kv_np));
        for (int k = 0; k < kv_np; ++k) {
            pools[static_cast<size_t>(k)].per_cell = sp[k].per_cell;
            pools[static_cast<size_t>(k)].full = sp[k].full;
        }
        I.kv_el.set_source(nullptr);
        const int64_t init_c = q4_elastic_mtp_init_cells(I.max_ctx, eo.kv_init_cells);
        if (!I.kv_el.init(pools, init_c, err)) { I.kv_el.release(); err = "MTP elastic KV: " + err; return false; }
        I.use_kv_el = true;
    }
    auto fail_init = [&]() {
        kv_fmt_guard.restore();
        if (I.use_kv_el) { I.kv_el.release(); I.kv_el.set_source(nullptr); I.use_kv_el = false; }
        if (I.h_report) { cudaFreeHost(I.h_report); I.h_report = nullptr; }
        if (I.emb_dev) { cudaFree(I.emb_dev); I.emb_dev = nullptr; }
        if (I.d_embids) { cudaFree(I.d_embids); I.d_embids = nullptr; }
        I.emb_rows = 0;
        if (I.use_kv_el) { I.kv_el.release(); I.kv_el.set_source(nullptr); I.use_kv_el = false; }
    if (I.arena) { cudaFree(I.arena); I.arena = nullptr; }
    I.arena_bytes = 0;
        I.arena_bytes = 0;
        return false;
    };
    const size_t asc_b = al(attn_scratch_bytes(I.as, I.M, I.max_ctx));
    const size_t ast_b = al(I.use_kv_el ? attn_state_bytes_ext(I.as, I.max_ctx) : attn_state_bytes(I.as, I.max_ctx));
    const size_t win_b = al(attn_win_dev_bytes(I.as)), vb_b = al(attn_verify_bytes(I.as));
    total += asc_b + ast_b + win_b + vb_b + al(HD * 4) + al(96 * 4);
    if (!cu_ok(cudaMalloc(&I.arena, total), "cudaMalloc (MTP scratch + KV)", err)) return fail_init();
    I.arena_bytes = total;
    uint8_t* p = static_cast<uint8_t*>(I.arena);
    auto take = [&](size_t b) { uint8_t* r = p; p += al(b); return static_cast<void*>(r); };
    I.d_ids = static_cast<int*>(take(M * 4));
    I.d_arg = static_cast<int*>(take(M * 4));
    I.ridx = static_cast<int*>(take(M * c.top_k * 4));
    I.moe_ctr = static_cast<int*>(take(32 * sizeof(int)));
    for (size_t i = 0; i < sizeof(fl) / sizeof(fl[0]); ++i) *fp[i] = static_cast<float*>(take(fl[i] * 4));
    if (!attn_scratch_assign(I.as, I.M, I.max_ctx, take(asc_b), I.asc)) { err = "MTP attn scratch"; return fail_init(); }
    bool ast_ok = false;
    if (I.use_kv_el) {
        uint8_t* ext[4] = {nullptr, nullptr, nullptr, nullptr};
        for (int k = 0; k < kv_np; ++k) ext[k] = I.kv_el.pool(k);
        ast_ok = attn_state_assign_ext(I.as, I.max_ctx, take(ast_b), ext, kv_np, I.ast);
    } else {
        ast_ok = attn_state_assign(I.as, I.max_ctx, take(ast_b), I.ast);
    }
    kv_fmt_guard.restore();
    if (!ast_ok) { err = I.use_kv_el ? "MTP attn state (elastic)" : "MTP attn state"; return fail_init(); }
    if (!attn_win_dev_assign(I.as, take(win_b), I.win) || !attn_verify_assign(I.as, take(vb_b), I.vb)) { err = "MTP attn window buffers"; return fail_init(); }
    I.Rsel = static_cast<float*>(take(HD * 4));
    {
        int* ip = static_cast<int*>(take(96 * 4));
        I.d_dr = ip; I.d_pn = ip + 8; I.d_pos = ip + 16; I.d_report = ip + 24; I.d_aux = ip + 64; I.d_conf = reinterpret_cast<float*>(ip + 72);
    }
    if (!I.h_report && !cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_report), 40 * sizeof(int)), "MTP pinned report", err)) return fail_init();
    if (!target.embed.p) {
        const int rows = std::min(c.V, 65536);
        const size_t rb = static_cast<size_t>(c.D / 256) * 262;
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.emb_dev), static_cast<size_t>(rows) * rb), "MTP embedding rows", err) ||
            !cu_ok(cudaMemcpy(I.emb_dev, target.h_embed, static_cast<size_t>(rows) * rb, cudaMemcpyHostToDevice), "MTP embedding rows H2D", err) ||
            !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_embids), static_cast<size_t>(I.M) * sizeof(int)), "MTP ids", err))
            return fail_init();
        I.emb_rows = rows;
    }
    if (!cu_ok(cudaMemsetAsync(I.moe_ctr, 0, 32 * sizeof(int), I.s), "MTP moe_ctr zero", err)) return fail_init();
    if (!gpu::moe_init(eo.device)) { err = "moe_init failed (MTP)"; return fail_init(); }
    if (!gpu::grouped_alloc(I.gw, static_cast<int>(M) * c.top_k, c.n_exp)) { err = "grouped_alloc failed (MTP)"; return fail_init(); }
    I.have_gw = true;
    reset();
    return cu_ok(cudaDeviceSynchronize(), "MTP init", err);
}

void Q4Mtp::destroy() {
    if (!p_) return;
    Impl& I = *p_;
    cudaDeviceSynchronize();
    if (I.have_gw) { gpu::grouped_free(I.gw); I.have_gw = false; }
    for (cudaGraphExec_t& g : I.gstep) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (cudaGraphExec_t& g : I.gref) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (cudaGraphExec_t& g : I.gref_t) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (int& v : I.gstate_ref_t) v = 0;
    if (I.d_Rtail) { cudaFree(I.d_Rtail); I.d_Rtail = nullptr; }
    I.tail = 0;
    for (int& v : I.gstate_step) v = 0;
    for (int& v : I.gstate_ref) v = 0;
    if (I.h_report) { cudaFreeHost(I.h_report); I.h_report = nullptr; }
    if (I.screen_buf) { cudaFree(I.screen_buf); I.screen_buf = nullptr; }
    if (I.emb_dev) { cudaFree(I.emb_dev); I.emb_dev = nullptr; }
    if (I.d_embids) { cudaFree(I.d_embids); I.d_embids = nullptr; }
    I.emb_rows = 0;
    if (I.d_screen_ids) { cudaFree(I.d_screen_ids); I.d_screen_ids = nullptr; }
    if (I.d_screen_idx) { cudaFree(I.d_screen_idx); I.d_screen_idx = nullptr; }
    I.use_screen = false;
    I.screen_rows = 0;
    if (I.arena) { cudaFree(I.arena); I.arena = nullptr; }
    if (I.warena) { cudaFree(I.warena); I.warena = nullptr; }
    if (I.sec4) { cudaFree(I.sec4); I.sec4 = nullptr; }
    if (I.d_experts) { cudaFree(I.d_experts); I.d_experts = nullptr; }
    if (I.slab_tab) { cudaFree(I.slab_tab); I.slab_tab = nullptr; }
    I.last_n = 0;
}

void Q4Mtp::reset() {
    Impl& I = *p_;
    if (!I.arena) return;
    attn_state_reset(I.as, I.ast, I.s);
    cudaStreamSynchronize(I.s);
    if (I.use_kv_el) I.kv_el.shrink_to_initial();
    I.last_n = 0;
}

uint64_t Q4Mtp::bytes() const { return p_->warena_bytes + p_->expert_bytes + p_->arena_bytes + (p_->use_kv_el ? p_->kv_el.mapped_bytes() : 0); }
std::string Q4Mtp::report() const {
    char b[256];
    if (p_->use_kv_el) {
        std::snprintf(b, sizeof b, "MTP: weights %.0f MiB (fp32), experts %.0f MiB, scratch %.0f MiB + KV %.0f/%.0f MiB (elastic), load %.1f s",
                      p_->warena_bytes / 1048576.0, p_->expert_bytes / 1048576.0, p_->arena_bytes / 1048576.0,
                      p_->kv_el.mapped_bytes() / 1048576.0, p_->kv_el.full_bytes_total() / 1048576.0, p_->load_seconds);
    } else {
        std::snprintf(b, sizeof b, "MTP: weights %.0f MiB (fp32), experts %.0f MiB, scratch + KV %.0f MiB, load %.1f s",
                      p_->warena_bytes / 1048576.0, p_->expert_bytes / 1048576.0, p_->arena_bytes / 1048576.0, p_->load_seconds);
    }
    return b;
}

std::string Q4Mtp::profile_report(bool reset) {
    Impl& I = *p_;
    std::string r;
    double tot = 0;
    for (auto& kv : I.prof) tot += kv.second;
    char b[160];
    for (auto& kv : I.prof) {
        std::snprintf(b, sizeof b, "  %-16s %8.3f ms/call  %5.1f %%\n", kv.first.c_str(), kv.second / std::max(1L, I.prof_calls), tot > 0 ? 100.0 * kv.second / tot : 0.0);
        r += b;
    }
    std::snprintf(b, sizeof b, "  total %.3f ms/call over %ld calls\n", tot / std::max(1L, I.prof_calls), I.prof_calls);
    r += b;
    if (reset) { I.prof.clear(); I.prof_calls = 0; }
    return r;
}

const float* Q4Mtp::streams() const { return p_->Rm; }
const float* Q4Mtp::last_stream() const { return p_->last_n > 0 ? p_->Rsel : nullptr; }

// One drafter pass over n rows, launch-only (no host sync, capturable) except the attention call of mode 0.
//   ids_dev  : device token ids of the n rows (the token at position p + 1 of row p)
//   d_R      : device streams [n][hc*D] of the rows (may be Rsel: it is consumed before Rm is written)
//   mode 0   : attn_run at the host position pos0 (prefill chunks; advances the indexer state)
//   mode 1   : attn_window_dev at the device positions set by the caller (draft steps: the indexer tail is not advanced)
//   mode 2   : mode 1 + the commit with *keep_dev rows (the refresh window of a speculative round)
//   afterwards Rsel = row (keep_dev ? *keep_dev - 1 : n - 1) of the drafter's streams; head: its greedy token -> d_tok_out (device int)
bool Q4Mtp::Impl::body(int n, const float* d_R, const int* ids_dev, int mode, int pos0, const int* keep_dev, int* d_tok_out, const std::function<void(const char*)>& sec, std::string& err) {
    const Q4Cfg& c = this->c;
    cudaStream_t s = this->s;
    const int D = c.D, HD = c.hcD();
    // e2 = fc_embedding @ rmsnorm(embed[t])   (the embedding rows are stored in the FWHT-128 domain: rotate back)
    if (emb_dev) {
        clamp_ids_kernel<<<1, 256, 0, s>>>(ids_dev, emb_rows, n, d_embids);
        L::embed_s8k(emb_dev, D, d_embids, n, E, s);
    } else {
        L::embed_s8k(tgt->embed.p, D, ids_dev, n, E, s);
    }
    const bool w32 = mtp_wave32_enabled();
    L::fwht128(E, Ex, n, D, s);
    if (w32 && (D & 3) == 0 && is_aligned16(Ex) && is_aligned16(emb_n1) && is_aligned16(en)) {
        rms_rows_w32_kernel<<<n, 256, 0, s>>>(Ex, emb_n1, D, c.eps, en);
    } else {
        rms_rows_kernel<<<n, 256, 0, s>>>(Ex, emb_n1, D, c.eps, en);
    }
    L::gemv_f32(fc_emb, D, D, en, n, e2, s);
    // h2 = fc_hidden @ rmsnorm_flat(R) per stream; Rm = h2 + e2
    sec("embed_fc_emb");
    if (w32 && (HD & 3) == 0 && is_aligned16(d_R) && is_aligned16(hid_n1) && is_aligned16(HN)) {
        rms_rows_w32_kernel<<<n, 256, 0, s>>>(d_R, hid_n1, HD, c.eps, HN);
    } else {
        rms_rows_kernel<<<n, 256, 0, s>>>(d_R, hid_n1, HD, c.eps, HN);
    }
    L::gemv_f32(fc_hid, D, D, HN, n * c.hc, H2, s);
    if (w32 && (D & 3) == 0 && is_aligned16(H2) && is_aligned16(e2) && is_aligned16(Rm)) {
        add_bcast_w32_kernel<<<dim3(((D >> 2) + 255) / 256, n), 256, 0, s>>>(H2, e2, c.hc, D, Rm);
    } else {
        add_bcast_kernel<<<dim3((HD + 255) / 256, n), 256, 0, s>>>(H2, e2, c.hc, D, Rm);
    }
    // attention half
    sec("fc_hid");
    hc_read(ahc, Rm, n, true, x);
    sec("hc_attn");
    L::gemv_f32(wq, 2 * c.q_dim(), D, x, n, pq, s);
    L::gemv_f32(wk, c.kv_dim(), D, x, n, pk, s);
    L::gemv_f32(wv, c.kv_dim(), D, x, n, pv, s);
    L::gemv_f32(w_ix, as.ix_width(), D, x, n, pix, s);
    sec("qkv_gemv");
    if (mode == 0) {
        if (!attn_run(as, aw, ast, asc, pq, pk, pv, pix, n, pos0, po, s, err, aopt, nullptr)) return false;
    } else {
        const bool is_commit = (mode == 2);
        if (!attn_window_dev(as, aw, ast, asc, win, vb, n, pq, pk, pv, pix, po, s, err, /*preserve_tail=*/is_commit)) return false;
        if (is_commit && !attn_window_commit_dev(as, aw, ast, win, vb, n, keep_dev, s, err, /*tail_preserved=*/true)) return false;
    }
    sec("attn_run");
    L::gemv_f32(wo, D, c.q_dim(), po, n, y, s);
    gpu::hc_inject(Rm, y, raw, n, c.hc, D, s);
    // MoE half
    sec("o_inject");
    hc_read(mhc, Rm, n, true, x);
    sec("hc_mlp");
    L::gemv_f32(router, c.n_exp, D, x, n, rlog, s);
    gpu::route_topk(rlog, n, c.n_exp, c.top_k, c.norm_topk, ridx, rw, s);
    L::gemv_f32(sh_g, c.I_shared, D, x, n, shg, s);
    L::gemv_f32(sh_u, c.I_shared, D, x, n, shu, s);
    const int n_sh = n * c.I_shared;
    if (w32 && (n_sh & 3) == 0 && is_aligned16(shg) && is_aligned16(shu) && is_aligned16(sha)) {
        const int n_sh4 = n_sh >> 2;
        swiglu_w32_kernel<<<(n_sh4 + 255) / 256, 256, 0, s>>>(shg, shu, n_sh4, sha);
    } else {
        swiglu_kernel<<<(n_sh + 255) / 256, 256, 0, s>>>(shg, shu, n_sh, sha);
    }
    L::gemv_f32(sh_d, D, c.I_shared, sha, n, shy, s);
    L::gemv_f32(sh_gate, 1, D, x, n, sg, s);
    sec("router_shared");
    L::fwht128(x, xr, n, D, s);
    moe_routed(n);
    sec("moe_routed");
    if (w32) {
        gpu::moe_merge_inject(ye, rw, shy, sg, raw, n, c.top_k, D, c.hc, Rm, s);
    } else {
        gpu::moe_merge(ye, rw, shy, sg, n, c.top_k, D, y, s);
        gpu::hc_inject(Rm, y, raw, n, c.hc, D, s);
    }
    sec("merge_inject");
    gpu::select_row(Rm, keep_dev, n, HD, Rsel, s);
    if (d_tok_out) {
        // final hyper-connection mixer + the target's lm_head on the selected row
        hc_read(fhc, Rsel, 1, false, x);
        L::fwht128(x, xlast, 1, D, s);
        if (subset_active && use_screen && screen_rows > 0) {
            gemv_dense(screen, xlast, 1, lg, screen_rows, s);
            if (conf_dst) gpu::top1_prob(lg, screen_rows, conf_dst, s);
            gpu::argmax_rows_q4(lg, 1, screen_rows, d_screen_idx, 2048, s);
            gather_token_kernel<<<1, 32, 0, s>>>(d_screen_ids, d_screen_idx, d_tok_out);
        } else if (subset_active && head_rows > 0 && head_rows < c.V && tgt->head.qp && tgt->head.ep) {
            // draft head over the first head_rows token ids only (the packed S8_K rows are contiguous): the lm_head read is the biggest part of a drafter pass
            gpu::gemv_s8_split(tgt->head.qp, tgt->head.ep, head_rows, tgt->head.cols, xlast, 1, lg, head_rows, s);
            if (conf_dst) gpu::top1_prob(lg, head_rows, conf_dst, s);
            gpu::argmax_rows_q4(lg, 1, head_rows, d_tok_out, 2048, s);
        } else {
            gemv_dense(tgt->head, xlast, 1, lg, c.V, s);
            if (conf_dst) gpu::top1_prob(lg, c.V, conf_dst, s);
            gpu::argmax_rows_q4(lg, 1, c.V, d_tok_out, 2048, s);
        }
    }
    return true;
}

bool Q4Mtp::step(const float* d_R, const int* toks, int n, int pos0, int* next_tok, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::step before init"; return false; }
    I.conf_dst = nullptr;
    if (n < 1 || n > I.M) { err = "MTP step: n out of range"; return false; }
    if (pos0 < 0 || pos0 + n > I.max_ctx) { err = "MTP step: context full"; return false; }
    cudaStream_t s = I.s;
    auto tprev = std::chrono::steady_clock::now();
    auto sec = [&](const char* name) {
        if (!profile) return;
        cudaStreamSynchronize(s);
        const auto t = std::chrono::steady_clock::now();
        I.prof[name] += std::chrono::duration<double, std::milli>(t - tprev).count();
        tprev = std::chrono::steady_clock::now();
    };
    if (!I.ensure_kv(pos0 + n, err)) return false;
    ++I.prof_calls;
    if (!cu_ok(cudaMemcpyAsync(I.d_ids, toks, n * sizeof(int), cudaMemcpyHostToDevice, s), "MTP ids H2D", err)) return false;
    if (!I.body(n, d_R, I.d_ids, 0, pos0, nullptr, next_tok ? I.d_arg : nullptr, sec, err)) return false;
    I.last_n = n;
    if (next_tok && !cu_ok(cudaMemcpyAsync(next_tok, I.d_arg, sizeof(int), cudaMemcpyDeviceToHost, s), "MTP argmax D2H", err)) return false;
    const bool okf = cu_ok(cudaStreamSynchronize(s), "MTP step", err);
    sec("head_sync");
    return okf;
}

// ------------------------------------------------------------------------------------------------ graph-based speculative cycle
void Q4Mtp::set_graphs(bool on) { p_->use_graphs = on; }
void Q4Mtp::set_head_rows(int n) { p_->head_rows = n; }
void Q4Mtp::set_subset_active(bool on) { p_->subset_active = on; }
bool Q4Mtp::elastic_kv_enabled() const { return p_->use_kv_el; }
bool Q4Mtp::ensure_kv(int need_cells, std::string& err) { return p_->ensure_kv(need_cells, err); }
void Q4Mtp::set_kv_chunk_source(ChunkPool* src) { if (p_->use_kv_el) p_->kv_el.set_source(src); }

bool Q4Mtp::load_screen(const Q4File& f, std::string& err) {
    Impl& I = *p_;
    const TensorInfo* ti = f.man().find2("top64k_screen_ids_i32");
    const TensorInfo* th = f.man().find2("dfly_screen_head_s4k");
    if (!ti || !th) { err = "the target file has no Section 2 screen head (top64k_screen_ids_i32 / dfly_screen_head_s4k)"; return false; }
    const int rows = static_cast<int>(ti->bytes / 4);
    if (static_cast<uint64_t>(rows) * (I.c.D / 256) * sk_bytes(4) != th->bytes) { err = "screen head: byte count does not match [rows, D] S4_K"; return false; }
    std::vector<uint8_t> raw;
    if (!f.read_tensor(*ti, 2, raw, err)) return false;
    if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_screen_ids), raw.size()), "screen ids", err) || !cu_ok(cudaMemcpy(I.d_screen_ids, raw.data(), raw.size(), cudaMemcpyHostToDevice), "screen ids H2D", err) ||
        !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_screen_idx), 8), "screen idx", err))
        return false;
    if (!f.read_tensor(*th, 2, raw, err)) return false;
    if (!cu_ok(cudaMalloc(&I.screen_buf, raw.size()), "screen head", err) || !cu_ok(cudaMemcpy(I.screen_buf, raw.data(), raw.size(), cudaMemcpyHostToDevice), "screen head H2D", err)) return false;
    I.screen.p = static_cast<const uint8_t*>(I.screen_buf);
    I.screen.code = 4;
    I.screen.rows = rows;
    I.screen.cols = I.c.D;
    I.screen_rows = rows;
    I.use_screen = true;
    return true;
}

bool Q4Mtp::spec_init(int K, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::spec_init before init"; return false; }
    if (K < 1 || K > 8) { err = "spec_init: 1 <= K <= 8"; return false; }
    I.K = K;
    return true;
}

// d1 (host) is the first draft of the next window whose first position is pn; chains the draft steps 2..K from the drafter's Rsel.  drafts[0..K-1] out.
bool Q4Mtp::spec_prime(int pn, int d1, int* drafts, std::string& err) {
    Impl& I = *p_;
    cudaStream_t s = I.s;
    const int run_k = std::max(1, std::min(I.K, I.max_ctx - pn + 1));
    if (run_k > 1 && !I.ensure_kv(pn + run_k - 1, err)) return false;
    static const bool legacy_scalar_h2d = []() {
        const char* e = std::getenv("STRATA_Q4_SPEC_SCALAR_LEGACY_H2D");
        return e && e[0] == '1';
    }();
    if (!legacy_scalar_h2d) {
        // Wave 8: coalesce 3 tiny stack-sourced 4B H2D DMA copies into 1 kernarg launch (bit-identical)
        gpu::spec_prime_init(I.d_conf, I.d_pn, I.d_dr, 1.0f, pn, d1, s);
    } else {
        const int hp[2] = {pn, d1};
        const float one = 1.0f;   // the first draft's confidence is not computed by the eager step that made it
        if (!cu_ok(cudaMemcpyAsync(I.d_conf, &one, sizeof(float), cudaMemcpyHostToDevice, s), "conf H2D", err)) return false;
        if (!cu_ok(cudaMemcpyAsync(I.d_pn, &hp[0], sizeof(int), cudaMemcpyHostToDevice, s), "pn H2D", err) || !cu_ok(cudaMemcpyAsync(I.d_dr, &hp[1], sizeof(int), cudaMemcpyHostToDevice, s), "d1 H2D", err))
            return false;
    }
    for (int j = 1; j < run_k; ++j)
        if (!I.draft_step(j, err)) return false;
    gpu::pack_report(I.d_pn, I.d_pn, I.d_dr, I.d_conf, I.d_report, s);   // (keep / am slots unused here)
    if (!cu_ok(cudaMemcpyAsync(I.h_report, I.d_report, 40 * sizeof(int), cudaMemcpyDeviceToHost, s), "report D2H", err) || !cu_ok(cudaStreamSynchronize(s), "spec_prime", err)) return false;
    for (int j = 0; j < run_k; ++j) drafts[j] = I.h_report[17 + j];
    for (int j = run_k; j < I.K; ++j) drafts[j] = d1;
    return true;
}

// draft step j (1-based, j >= 1): Rsel + the token d_dr[j - 1] at position (next window start) - 1 + j -> d_dr[j]; graph-captured after one eager call
bool Q4Mtp::Impl::draft_step(int j, std::string& err) {
    auto launch = [&](cudaStream_t st) -> bool {
        gpu::scalar_sum(d_pos, d_pn, nullptr, j - 1, st);
        attn_win_set_pos_dev(as, win, d_pos, 0, 1, st);
        const std::function<void(const char*)> nosec = [](const char*) {};
        conf_dst = d_conf + j;
        return body(1, Rsel, d_dr + (j - 1), 1, 0, nullptr, d_dr + j, nosec, err);
    };
    return run_graph(gstep[j], gstate_step[j], launch, err);
}

bool Q4Mtp::Impl::run_graph(cudaGraphExec_t& ge, int& state, const std::function<bool(cudaStream_t)>& body_fn, std::string& err) {
    if (state == 0 || !use_graphs) {   // first call: eagerly (kernel warm-up)
        const bool ok = body_fn(s);
        if (ok && use_graphs) state = 1;
        return ok;
    }
    if (state == 1) {
        if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "MTP graph begin", err)) return false;
        const bool bok = body_fn(s);
        cudaGraph_t g = nullptr;
        cudaError_t e = cudaStreamEndCapture(s, &g);
        if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("MTP graph end: ") + cudaGetErrorString(e); return false; }
        e = cudaGraphInstantiate(&ge, g, 0);
        cudaGraphDestroy(g);
        if (e != cudaSuccess) { err = std::string("MTP graph instantiate: ") + cudaGetErrorString(e); return false; }
        state = 2;
    }
    return cu_ok(cudaGraphLaunch(ge, s), "MTP graph launch", err);
}

bool Q4Mtp::set_tail(int T, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::set_tail before init"; return false; }
    if (T < 0 || T > 8) { err = "--mtp-tail: 0..8"; return false; }
    if (T > 0 && I.d_Rtail == nullptr && !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_Rtail), static_cast<size_t>(8) * I.c.hcD() * sizeof(float)), "MTP tail rows", err)) return false;
    I.tail = T;
    return true;
}

// after eng.spec_launch(window of N = K + 1 tokens): the refresh window with the TRUE residuals of the kept rows (the drafter's KV; draft 1 of the next round from its last
// row), the draft steps 2..K, and the report [keep, argmax rows, drafts] -> rep[16] (host, one sync)
bool Q4Mtp::spec_enqueue_wait(const Q4Engine::SpecDev& sd, int N, int* rep, std::string& err) {
    Impl& I = *p_;
    cudaStream_t s = I.s;
    if (N < 2 || N > 16) { err = "spec: window size out of range (2..16)"; return false; }   // N = K + 1 for MTP windows; host-drafted windows (--lookup) are 2..16 wide
    auto refresh = [&](cudaStream_t st) -> bool {
        gpu::build_refresh_ids(sd.ids, sd.am, sd.keep, N, I.d_ids, st);
        attn_win_set_pos_dev(I.as, I.win, sd.p0, 0, N, st);
        const std::function<void(const char*)> nosec = [](const char*) {};
        I.conf_dst = I.d_conf;
        if (!I.body(N, sd.R, I.d_ids, 2, 0, sd.keep, I.d_dr, nosec, err)) return false;
        gpu::scalar_sum(I.d_pn, sd.p0, sd.keep, 0, st);   // the next window starts here
        return true;
    };
    // --mtp-tail T: the last T kept rows only (one drafter pass of T rows however wide the window is; the drafter's KV has gaps where earlier kept rows were not fed)
    auto refresh_tail = [&](cudaStream_t st) -> bool {
        const int HD = I.c.hcD();
        gpu::tail_prep(sd.ids, sd.am, sd.keep, sd.R, N, I.tail, HD, sd.p0, I.d_ids, I.d_Rtail, I.d_aux, st);
        attn_win_set_pos_dev(I.as, I.win, I.d_aux, 0, I.tail, st);
        const std::function<void(const char*)> nosec = [](const char*) {};
        I.conf_dst = I.d_conf;
        if (!I.body(I.tail, I.d_Rtail, I.d_ids, 2, 0, I.d_aux + 1, I.d_dr, nosec, err)) return false;
        gpu::scalar_sum(I.d_pn, sd.p0, sd.keep, 0, st);   // the next window starts here
        return true;
    };
    if (I.tail > 0 && N > I.tail) {
        if (!I.run_graph(I.gref_t[N], I.gstate_ref_t[N], refresh_tail, err)) return false;
    } else if (!I.run_graph(I.gref[N], I.gstate_ref[N], refresh, err)) return false;
    for (int j = 1; j < I.K; ++j)
        if (!I.draft_step(j, err)) return false;
    gpu::pack_report(sd.keep, sd.am, I.d_dr, I.d_conf, I.d_report, s);
    if (!cu_ok(cudaMemcpyAsync(I.h_report, I.d_report, 40 * sizeof(int), cudaMemcpyDeviceToHost, s), "report D2H", err) || !cu_ok(cudaStreamSynchronize(s), "spec round", err)) return false;
    std::memcpy(rep, I.h_report, 40 * sizeof(int));
    return true;
}

// ------------------------------------------------------------------------------------------------ speculative SAMPLING helpers
namespace {
struct Dist {
    int n = 0;
    int idx[64];
    double pr[64];   // normalised after the cuts
    double prob_of(int t) const { for (int i = 0; i < n; ++i) if (idx[i] == t) return pr[i]; return 0.0; }
    int draw(std::mt19937_64& rng, int skip = -1) const {   // sample, optionally with token `skip` removed (the residual after a rejected draft)
        double z = 0;
        for (int i = 0; i < n; ++i) if (idx[i] != skip) z += pr[i];
        if (z <= 0) return idx[0];
        double r = std::uniform_real_distribution<double>(0, z)(rng);
        int last = idx[0];
        for (int i = 0; i < n; ++i) {
            if (idx[i] == skip) continue;
            last = idx[i];
            r -= pr[i];
            if (r <= 0) return idx[i];
        }
        return last;
    }
};

inline bool spec_sample_legacy_enabled() {
    static const bool legacy = [] {
        const char* e = std::getenv("STRATA_Q4_SPEC_SAMPLE_LEGACY");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return legacy;
}

void apply_pen_window(float* lg, int V, const SpecSampling& q, const int* seq_data, int seq_n, const int* extra_data, int extra_n, std::vector<int>& scratch) {
    if (q.pen_last_n == 0 || (q.pen_repeat == 1.0f && q.pen_freq == 0.0f && q.pen_present == 0.0f)) return;
    const int total_n = seq_n + extra_n;
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, total_n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, total_n));
    scratch.clear();
    for (int i = lo; i < seq_n; ++i) {
        const int tok = seq_data[i];
        if (tok >= 0 && tok < V) scratch.push_back(tok);
    }
    const int extra_lo = std::max(lo, seq_n) - seq_n;
    for (int i = extra_lo; i < extra_n; ++i) {
        const int tok = extra_data[i];
        if (tok >= 0 && tok < V) scratch.push_back(tok);
    }
    std::sort(scratch.begin(), scratch.end());
    for (size_t a = 0; a < scratch.size();) {
        size_t b = a;
        while (b < scratch.size() && scratch[b] == scratch[a]) ++b;
        float& x = lg[scratch[a]];
        if (q.pen_repeat != 1.0f) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

void apply_pen(float* lg, int V, const SpecSampling& q, const std::vector<int>& seq, std::vector<int>& scratch) {
    apply_pen_window(lg, V, q, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch);
}

void make_dist_from_logits(const float* lg, int V, const SpecSampling& q, Dist& d, float eff_temp) {
    if (eff_temp <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        d.n = 1; d.idx[0] = best; d.pr[0] = 1.0;
        return;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    float val[64]{};
    int n = 0;
    const int init_n = std::min(K, V);
    for (int i = 0; i < init_n; ++i) {
        const float x = lg[i];
        int p = n++;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; d.idx[p] = d.idx[p - 1]; --p; }
        val[p] = x;
        d.idx[p] = i;
    }
    if (V > K) {
        float thresh = val[K - 1];
        for (int i = K; i < V; ++i) {
            const float x = lg[i];
            if (!(x > thresh)) continue;
            int p = K - 1;
            while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; d.idx[p] = d.idx[p - 1]; --p; }
            val[p] = x;
            d.idx[p] = i;
            thresh = val[K - 1];
        }
    }
    double z = 0;
    for (int i = 0; i < n; ++i) { d.pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / eff_temp); z += d.pr[i]; }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && d.pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += d.pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += d.pr[i];
    for (int i = 0; i < cut; ++i) d.pr[i] /= zc;
    d.n = cut;
}

// the candidate distribution the serve's pick() draws from (same tie rules, same cuts); greedy: a point mass on the first maximum.  lg_in is not modified (penalties work on a copy).
void make_dist(const float* lg_in, int V, const SpecSampling& q, const std::vector<int>& seq, std::vector<float>& copy, std::vector<int>& scratch, Dist& d, float eff_temp_override = -1.0f) {
    const float eff_temp = (eff_temp_override >= 0.0f) ? eff_temp_override : q.temperature;
    const float* lg = lg_in;
    if (q.has_penalty() && q.pen_last_n != 0) {
        copy.assign(lg_in, lg_in + V);
        apply_pen(copy.data(), V, q, seq, scratch);
        lg = copy.data();
    }
    make_dist_from_logits(lg, V, q, d, eff_temp);
}

// Wave 9 zero-copy variant: applies penalties in-place on caller-owned logits buffer using (seq, extra_drafts) directly without copying seq or V-length logits.
void make_dist_inplace(float* lg_mut, int V, const SpecSampling& q, const int* seq_data, int seq_n, const int* extra_data, int extra_n, std::vector<int>& scratch, Dist& d, float eff_temp_override = -1.0f) {
    const float eff_temp = (eff_temp_override >= 0.0f) ? eff_temp_override : q.temperature;
    if (q.has_penalty() && q.pen_last_n != 0) {
        apply_pen_window(lg_mut, V, q, seq_data, seq_n, extra_data, extra_n, scratch);
    }
    make_dist_from_logits(lg_mut, V, q, d, eff_temp);
}

void make_dist_filtered(const gpu::FilteredLogitsRow& row, const SpecSampling& q, Dist& d, float eff_temp_override = -1.0f) {
    const float eff_temp = (eff_temp_override >= 0.0f) ? eff_temp_override : q.temperature;
    const int cnt = row.count;
    if (eff_temp <= 0.0f) {
        int best_id = row.ids[0];
        float best_v = row.vals[0];
        for (int i = 1; i < cnt; ++i) {
            const float v = row.vals[i];
            const int id = row.ids[i];
            if (v > best_v || (v == best_v && id < best_id)) { best_v = v; best_id = id; }
        }
        d.n = 1; d.idx[0] = best_id; d.pr[0] = 1.0;
        return;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    float val[64]{};
    int n = 0;
    for (int i = 0; i < cnt; ++i) {
        const float x = row.vals[i];
        const int id = row.ids[i];
        if (n == K && (x < val[n - 1] || (x == val[n - 1] && id >= d.idx[n - 1]))) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && (val[p - 1] < x || (val[p - 1] == x && d.idx[p - 1] > id))) {
            val[p] = val[p - 1];
            d.idx[p] = d.idx[p - 1];
            --p;
        }
        val[p] = x;
        d.idx[p] = id;
    }
    double z = 0;
    for (int i = 0; i < n; ++i) { d.pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / eff_temp); z += d.pr[i]; }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && d.pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += d.pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += d.pr[i];
    for (int i = 0; i < cut; ++i) d.pr[i] /= zc;
    d.n = cut;
}
}  // namespace


// ------------------------------------------------------------------------------------------------ the decoder (CLI and serve)
SpecDecoder::SpecDecoder(Q4Engine& e, Q4Mtp& m, int K) : eng_(e), mtp_(m), K_(K) {}

void SpecDecoder::reset() {
    mtp_.reset();
    mtp_pos_ = 0;
}

void SpecDecoder::resume_at(int start) {
    // the drafter's KV pool keeps the old rows of positions < start (dense attention reads them); a gap (a few plain-decoded tokens) only costs draft quality, so nothing is cleared
    if (start == 0) reset();
    else mtp_pos_ = start;
}

bool SpecDecoder::chunk(const int* ids, int n, int done, int next_tok, std::string& err) {
    nt_buf_.resize(static_cast<size_t>(n));
    if (n > 1) std::memcpy(nt_buf_.data(), ids + 1, static_cast<size_t>(n - 1) * sizeof(int));
    nt_buf_[n - 1] = next_tok;
    if (!mtp_.step(eng_.streams_dev(), nt_buf_.data(), n, done, nullptr, err)) return false;
    mtp_pos_ = done + n;
    return true;
}

bool SpecDecoder::start(const int* ids, int n, int done, int first_tok, std::string& err) {
    nt_buf_.resize(static_cast<size_t>(n));
    if (n > 1) std::memcpy(nt_buf_.data(), ids + 1, static_cast<size_t>(n - 1) * sizeof(int));
    nt_buf_[n - 1] = first_tok;
    int d1 = 0;
    if (!mtp_.step(eng_.streams_dev(), nt_buf_.data(), n, done, &d1, err)) return false;
    mtp_pos_ = done + n;
    if (!mtp_.spec_init(K_, err)) return false;
    return mtp_.spec_prime(eng_.pos(), d1, dr_, err);
}

void SpecDecoder::set_lookup(const LookupCfg& cfg, size_t capacity) {
    lk_ = cfg;
    lk_.max_t = std::min(16, std::max(2, lk_.max_t));
    hd_.reset(lk_.enabled() ? new HostDrafter(lk_, capacity) : nullptr);
}

// every window size once: the first window of a size runs eagerly (kernel warm-up), the second captures the graphs, the third launches them
bool SpecDecoder::warm(std::string& err) {
    if (!hd_) return true;
    if (!mtp_.spec_init(K_, err)) return false;
    for (int pass = 0; pass < 3; ++pass) {
        eng_.reset();
        mtp_.reset();
        int rep[40];
        std::vector<int> tmp(16);
        for (int i = 0; i < 16; ++i) tmp[i] = 1000 + 37 * i;
        // a 2-token prefill gives the windows a context; the drafter has no rows (only its warm-up matters)
        int am0 = -1;
        if (!eng_.forward(tmp.data(), 2, 1, nullptr, err, &am0)) return false;
        for (int n = 2; n <= lk_.max_t; ++n) {
            if (!eng_.window_ok(n)) continue;
            if (!eng_.spec_launch(tmp.data(), n, err)) return false;
            if (!mtp_.spec_enqueue_wait(eng_.spec_dev(), n, rep, err)) return false;
            eng_.spec_finish(std::max(1, std::min(rep[0], n)));
        }
    }
    eng_.reset();
    mtp_.reset();
    mtp_pos_ = 0;
    return true;
}

bool SpecDecoder::decode(std::vector<int>& seq, int& made, int limit, const SpecSampling& sp, std::mt19937_64& rng, const std::function<bool(int)>& emit,
                         const std::function<bool()>& cancelled, SpecStats* st, DecodeEnd& end, std::string& err) {
    using clk = std::chrono::steady_clock;
    const int K = K_, V = eng_.vocab();
    strata::core::PhaseSamplingState phase = sp.phase_enabled()
        ? strata::core::PhaseSamplingState::from_params(sp.think_temp, sp.answer_temp, sp.temperature, sp.think_start_id, sp.think_end_id)
        : strata::core::PhaseSamplingState::from_env();
    const bool sampled = force_host || sp.needs_host_sampling() || phase.may_sample_stochastic(sp.temperature);
    end = DecodeEnd::Done;
    if (!eng_.window_ok(K + 1)) { end = DecodeEnd::NeedPlain; return true; }
    const bool host_src = hd_ != nullptr;
    const int maxN = host_src ? std::max(K + 1, lk_.max_t) : K + 1;
    int win[16], rep[40];
    std::vector<float> win_lg, copy;
    std::vector<int> scratch, hist;
    static const bool lf_env_on = [] {
        const char* e = std::getenv("STRATA_Q4_LOGITS_FILTER_GPU");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    const bool use_gpu_filter = sampled && lf_env_on && !(sp.has_penalty() && sp.pen_last_n != 0);
    const bool legacy_spec_sample = spec_sample_legacy_enabled();
    float filter_max_temp = std::max(0.0f, sp.temperature);
    if (phase.enabled) filter_max_temp = std::max(filter_max_temp, std::max(phase.think_temp, phase.answer_temp));
    const float filter_margin = 20.0f * filter_max_temp;
    std::vector<gpu::FilteredLogitsRow> win_filt;
    if (use_gpu_filter) win_filt.resize(static_cast<size_t>(maxN));
    if (sampled && !use_gpu_filter) win_lg.resize(static_cast<size_t>(maxN) * V);
    Dist dist;
    if (host_src) hd_->rebuild(seq);
    auto adapt_w = strata::spec::AdaptiveDraftWidth::from_env(1, K);
    auto vocab_guard = strata::spec::AdaptiveDraftVocabGuard::from_env();
    if (phase.enabled && !legacy_spec_sample) {
        phase.init_from_prompt(seq);
    }
    if (vocab_guard.enabled) {
        for (int tok : seq) vocab_guard.observe_token(tok);
        mtp_.set_subset_active(vocab_guard.use_subset_vocab());
    }
    while (made < limit) {
        if (cancelled && cancelled()) { end = DecodeEnd::Cancel; return true; }
        if (eng_.pos() + K + 1 > eng_.opt.max_ctx || limit - made < K + 1) { end = DecodeEnd::NeedPlain; return true; }   // no room, or a window could produce tokens beyond the limit (they would be fed for nothing)
        const auto t0 = clk::now();
        win[0] = seq.back();   // the pending token: emitted and counted, not yet fed
        int N = K + 1, src = kSrcMtp;
        if (host_src) {
            hd_->sync(seq);
            const int room = std::min(std::min(maxN, limit - made), eng_.opt.max_ctx - eng_.pos());   // the widest window that cannot overrun the token limit or the context
            int tmp[16], match = 0, s2 = kSrcMtp;
            const int nd = room >= 2 ? hd_->propose(room - 1, tmp, &s2, &match) : 0;
            if (nd >= 1 && (nd >= 2 || !lk_.prefer_mtp_first) && eng_.window_ok(nd + 1)) {
                N = nd + 1;
                src = s2;
                for (int j = 0; j < nd; ++j) win[1 + j] = tmp[j];
            }
        }
        if (src == kSrcMtp) {
            int use = K;
            if (lk_.mtp_tau > 0.0f) {   // --mtp-conf / STRATA_MTP_CUM_P: keep drafts while cumulative survival prob >= mtp_tau
                float cum = 1.0f;
                use = 0;
                while (use < K && cum * dconf_[use] >= lk_.mtp_tau) cum *= dconf_[use++];
                use = std::max(1, use);
                N = use + 1;
            }
            if (adapt_w.enabled) {
                const int aw = std::min(use, adapt_w.next_draft_len(K));
                if (aw >= 1 && eng_.window_ok(aw + 1)) { use = aw; N = use + 1; }
            }
            for (int j = 0; j < use; ++j) win[1 + j] = dr_[j];
        }
        const int nd = N - 1;
        int keep = 1, next_tok = -1;
        if (!sampled) {
            if (mtp_.elastic_kv_enabled() && !mtp_.ensure_kv(eng_.pos() + N + std::max(0, K - 1), err)) return false;
            if (!eng_.spec_launch(win, N, err)) return false;
            if (!mtp_.spec_enqueue_wait(eng_.spec_dev(), N, rep, err)) return false;
            keep = rep[0];
            if (keep < 1 || keep > N) { err = "spec: bad accepted count " + std::to_string(keep); return false; }
            next_tok = rep[keep];   // the target's token of window row keep - 1
            if (st && src == kSrcMtp) {
                for (int j = 0; j <= std::min(keep - 1, nd - 1); ++j) st->tried[j]++;
                for (int j = 0; j < keep - 1; ++j) st->accepted[j]++;
            }
        } else {
            if (!eng_.spec_launch(win, N, err, true)) return false;
            bool row_filtered = false;
            if (use_gpu_filter) {
                if (!eng_.spec_logits_filtered(win_filt.data(), N, filter_margin, err)) return false;
                bool overflow = false;
                for (int r = 0; r < N; ++r) {
                    if (win_filt[r].count <= 0 || win_filt[r].count > gpu::kLogitsFilterCap) { overflow = true; break; }
                }
                if (!overflow) {
                    row_filtered = true;
                } else {
                    if (win_lg.size() < static_cast<size_t>(maxN) * V) win_lg.resize(static_cast<size_t>(maxN) * V);
                    if (!eng_.spec_logits(win_lg.data(), N, err)) return false;
                }
            } else {
                if (!eng_.spec_logits(win_lg.data(), N, err)) return false;
            }
            const int seq_n = static_cast<int>(seq.size());
            auto build_row_dist = [&](int row_idx, float eff_t) {
                if (row_filtered) {
                    make_dist_filtered(win_filt[row_idx], sp, dist, eff_t);
                } else if (legacy_spec_sample) {
                    make_dist(win_lg.data() + static_cast<size_t>(row_idx) * V, V, sp, hist, copy, scratch, dist, eff_t);
                } else {
                    make_dist_inplace(win_lg.data() + static_cast<size_t>(row_idx) * V, V, sp, seq.data(), seq_n, win + 1, row_idx, scratch, dist, eff_t);
                }
            };
            // lossless acceptance of the greedy drafts (point-mass proposals): draft d at row j is kept with probability p_j(d); a rejection draws from p_j without d; all kept: a bonus from the last row
            if (legacy_spec_sample) {
                hist = seq;   // penalties see the tokens up to the row's input
                if (phase.enabled) phase.init_from_prompt(hist);
            }
            for (int j = 0; j < nd; ++j) {
                build_row_dist(j, phase.effective_temp(sp.temperature));
                const int d = win[1 + j];
                if (st && src == kSrcMtp) st->tried[j]++;
                const double u = std::uniform_real_distribution<double>(0, 1)(rng);
                if (u < dist.prob_of(d)) {
                    if (st && src == kSrcMtp) st->accepted[j]++;
                    ++keep;
                    if (legacy_spec_sample) hist.push_back(d);
                    if (phase.enabled) phase.observe_token(d);
                    continue;
                }
                next_tok = dist.draw(rng, d);
                break;
            }
            if (next_tok < 0) {
                build_row_dist(nd, phase.effective_temp(sp.temperature));
                next_tok = dist.draw(rng);
            }
            if (phase.enabled && !legacy_spec_sample) phase.observe_token(next_tok);
            if (mtp_.elastic_kv_enabled() && !mtp_.ensure_kv(eng_.pos() + N + std::max(0, K - 1), err)) return false;
            if (!eng_.spec_commit_keep(keep, next_tok, err)) return false;
            if (!mtp_.spec_enqueue_wait(eng_.spec_dev(), N, rep, err)) return false;
        }
        eng_.spec_finish(keep);
        mtp_pos_ = eng_.pos();
        for (int j = 0; j < K; ++j) { dr_[j] = rep[17 + j]; std::memcpy(&dconf_[j], &rep[25 + j], sizeof(float)); }
        if (st) {
            ++st->rounds;
            st->verify_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            st->tokens += keep;
            st->width_sum += N;
            st->src_rounds[src]++;
            st->src_drafted[src] += nd;
            st->src_accepted[src] += keep - 1;
            if (src != kSrcMtp) { st->ext_rounds++; st->ext_drafted += nd; st->ext_accepted += keep - 1; }
        }
        // the tokens of this round: the kept drafts, then the new pending one.  All of them are fed / pending in the engine (so they go to seq), emission stops at the limit or when emit says so.
        int produced[17], np = 0;
        for (int j = 0; j < keep - 1; ++j) produced[np++] = win[1 + j];
        produced[np++] = next_tok;
        if (adapt_w.enabled && src == kSrcMtp) adapt_w.observe_accepted(keep - 1);
        for (int i = 0; i < np; ++i) {
            seq.push_back(produced[i]);
            if (vocab_guard.enabled) vocab_guard.observe_token(produced[i]);
        }
        if (vocab_guard.enabled) mtp_.set_subset_active(vocab_guard.use_subset_vocab());
        bool stop = false;
        for (int i = 0; i < np; ++i)
            if (!stop && made < limit) {
                ++made;
                if (!emit(produced[i])) stop = true;
            }
        if (stop) { end = DecodeEnd::Stopped; return true; }
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ CLI loops
bool spec_generate_greedy(Q4Engine& eng, Q4Mtp& mtp, const int* prompt, int P, int gen, int K, std::vector<int>& out, SpecStats& st, std::string& err, bool graphs) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (P < 1 || K < 1 || K > 3) { err = "spec: P >= 1 and 1 <= K <= 3"; return false; }
    st = SpecStats();
    st.K = K;
    out.clear();
    eng.reset();
    mtp.reset();
    const int maxt = eng.opt.max_tokens;
    int cur = -1, d[4] = {0, 0, 0, 0}, am[16];
    if (graphs && eng.window_ok(K + 1)) {
        SpecDecoder dec(eng, mtp, K);
        for (int done = 0; done < P;) {
            const int n = std::min(maxt, P - done);
            const bool last = done + n == P;
            if (!eng.forward(prompt + done, n, last ? 1 : 0, nullptr, err, last ? am : nullptr)) return false;
            if (last) {
                cur = am[0];
                if (!dec.start(prompt + done, n, done, cur, err)) return false;
            } else if (!dec.chunk(prompt + done, n, done, prompt[done + n], err)) {
                return false;
            }
            done += n;
        }
        const auto t_start = clk::now();
        std::vector<int> seq(prompt, prompt + P);
        seq.push_back(cur);
        out.push_back(cur);
        int made = 1;
        std::mt19937_64 rng(1);
        SpecDecoder::DecodeEnd end;
        if (!dec.decode(seq, made, gen, SpecSampling(), rng, [&](int t) { out.push_back(t); return true; }, nullptr, &st, end, err)) return false;
        while (end == SpecDecoder::DecodeEnd::NeedPlain && made < gen) {   // the last tokens one at a time
            int nxt = -1;
            if (eng.pos() + 1 > eng.opt.max_ctx) { err = "spec: context full"; return false; }
            if (!eng.forward(&seq.back(), 1, 1, nullptr, err, &nxt)) return false;
            seq.push_back(nxt);
            out.push_back(nxt);
            ++made;
        }
        st.emitted = static_cast<long>(out.size());
        st.total_ms = ms(t_start, clk::now());
        return true;
    }
    // eager cycle (forward_spec / spec_commit, the drafter steps on the host): the reference for the graph one
    std::vector<int> nt_buf;
    for (int done = 0; done < P;) {
        const int n = std::min(maxt, P - done);
        const bool last = done + n == P;
        if (!eng.forward(prompt + done, n, last ? 1 : 0, nullptr, err, last ? am : nullptr)) return false;
        nt_buf.resize(static_cast<size_t>(n));
        if (n > 1) std::memcpy(nt_buf.data(), prompt + done + 1, static_cast<size_t>(n - 1) * sizeof(int));
        nt_buf[n - 1] = last ? am[0] : prompt[done + n];
        if (last) cur = am[0];
        if (!mtp.step(eng.streams_dev(), nt_buf.data(), n, done, last ? &d[0] : nullptr, err)) return false;
        done += n;
    }
    const auto t_start = clk::now();
    int win[16];
    while (static_cast<int>(out.size()) < gen) {
        out.push_back(cur);
        if (static_cast<int>(out.size()) >= gen) break;
        const int q = eng.pos() - 1;   // the last fed position; d[0] was drafted from (R_q, cur)
        if (eng.pos() + K + 1 > eng.opt.max_ctx) { err = "spec: context full"; return false; }
        const auto t0 = clk::now();
        for (int j = 1; j < K; ++j)
            if (!mtp.step(mtp.last_stream(), &d[j - 1], 1, q + j, &d[j], err)) return false;
        const auto t1 = clk::now();
        win[0] = cur;
        for (int j = 0; j < K; ++j) win[1 + j] = d[j];
        if (!eng.forward_spec(win, K + 1, am, err)) return false;
        const auto t2 = clk::now();
        int a = 0;
        while (a < K && am[a] == d[a]) ++a;
        for (int j = 0; j <= std::min(a, K - 1); ++j) st.tried[j]++;
        for (int j = 0; j < a; ++j) st.accepted[j]++;
        const int n_keep = a + 1;
        if (!eng.spec_commit(n_keep, err)) return false;
        for (int j = 0; j < a && static_cast<int>(out.size()) < gen; ++j) out.push_back(d[j]);
        cur = am[a];
        ++st.rounds;
        if (static_cast<int>(out.size()) >= gen) { st.verify_ms += ms(t1, t2); st.mtp_ms += ms(t0, t1); break; }
        // refresh the drafter's KV with the TRUE residuals of the kept rows and draft step 1 of the next round from the last of them
        int nt[16];
        for (int i = 0; i + 1 < n_keep; ++i) nt[i] = win[i + 1];
        nt[n_keep - 1] = cur;
        if (!mtp.step(eng.streams_dev(), nt, n_keep, q + 1, &d[0], err)) return false;
        const auto t3 = clk::now();
        st.mtp_ms += ms(t0, t1) + ms(t2, t3);
        st.verify_ms += ms(t1, t2);
    }
    st.emitted = static_cast<long>(out.size());
    st.total_ms = ms(t_start, clk::now());
    return true;
}

bool spec_generate_sampled(Q4Engine& eng, Q4Mtp& mtp, const int* prompt, int P, int gen, int K, const SpecSampling& sp, std::vector<int>& out, SpecStats& st, std::string& err) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (P < 1 || K < 1 || K > 3) { err = "spec: P >= 1 and 1 <= K <= 3"; return false; }
    if (!eng.window_ok(K + 1)) { err = "spec sampling needs the window graphs"; return false; }
    st = SpecStats();
    st.K = K;
    out.clear();
    eng.reset();
    mtp.reset();
    const int V = eng.vocab();
    std::mt19937_64 rng(sp.seed ? sp.seed : std::random_device{}());
    std::vector<int> seq(prompt, prompt + P), scratch;
    std::vector<float> lg, copy;
    const int maxt = eng.opt.max_tokens;
    SpecDecoder dec(eng, mtp, K);
    dec.force_host = true;
    int cur = -1;
    Dist dist;
    for (int done = 0; done < P;) {
        const int n = std::min(maxt, P - done);
        const bool last = done + n == P;
        if (!eng.forward(prompt + done, n, last ? 1 : 0, last ? &lg : nullptr, err)) return false;
        if (last) {
            if (spec_sample_legacy_enabled()) make_dist(lg.data(), V, sp, seq, copy, scratch, dist);
            else make_dist_inplace(lg.data(), V, sp, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch, dist);
            cur = dist.draw(rng);
            if (!dec.start(prompt + done, n, done, cur, err)) return false;
        } else if (!dec.chunk(prompt + done, n, done, prompt[done + n], err)) {
            return false;
        }
        done += n;
    }
    const auto t_start = clk::now();
    seq.push_back(cur);
    out.push_back(cur);
    int made = 1;
    SpecDecoder::DecodeEnd end;
    if (!dec.decode(seq, made, gen, sp, rng, [&](int t) { out.push_back(t); return true; }, nullptr, &st, end, err)) return false;
    while (end == SpecDecoder::DecodeEnd::NeedPlain && made < gen) {   // the last tokens one at a time
        if (eng.pos() + 1 > eng.opt.max_ctx) { err = "spec: context full"; return false; }
        if (!eng.forward(&seq.back(), 1, 1, &lg, err)) return false;
        if (spec_sample_legacy_enabled()) make_dist(lg.data(), V, sp, seq, copy, scratch, dist);
        else make_dist_inplace(lg.data(), V, sp, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch, dist);
        const int nxt = dist.draw(rng);
        seq.push_back(nxt);
        out.push_back(nxt);
        ++made;
    }
    st.emitted = static_cast<long>(out.size());
    st.total_ms = ms(t_start, clk::now());
    return true;
}

}  // namespace strata::q4lite
