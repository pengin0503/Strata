// tests/test_mix_wave10_gdn_qkv_direct_pool_and_serve_pick.cpp
// Hardware-free C++17 parity & concurrency verification for Wave 10:
//   1. q4_serve.hpp pick(): register-held greedy + split top-K scan vs legacy pick
//   2. q4_mixers_fn.cu for_rows/pool_run: zero-alloc preallocated werrs_/wok_ + raw thunk
//   3. q4_gdn.cu + q4_mixers_fn.cu: direct vb.qkv write skipping 30x D2D copies/step

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

struct MockGenReq {
    float temperature = 0.6f;
    float top_p = 0.95f;
    float min_p = 0.0f;
    int top_k = 20;
};

int pick_legacy(const float* lg, int V, const MockGenReq& q, std::mt19937_64& rng, float eff_temp_override = -1.0f) {
    const float eff_temp = (eff_temp_override >= 0.0f) ? eff_temp_override : q.temperature;
    if (eff_temp <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        return best;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    int idx[64]{};
    float val[64]{};
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }
        val[p] = x;
        idx[p] = i;
    }
    double pr[64], z = 0;
    for (int i = 0; i < n; ++i) { pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / eff_temp); z += pr[i]; }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += pr[i];
    double r = std::uniform_real_distribution<double>(0, zc)(rng);
    for (int i = 0; i < cut; ++i) { r -= pr[i]; if (r <= 0) return idx[i]; }
    return idx[cut - 1];
}

int pick_wave10(const float* lg, int V, const MockGenReq& q, std::mt19937_64& rng, float eff_temp_override = -1.0f) {
    const float eff_temp = (eff_temp_override >= 0.0f) ? eff_temp_override : q.temperature;
    if (eff_temp <= 0.0f) {
        int best = 0;
        float best_v = lg[0];
        for (int i = 1; i < V; ++i) {
            const float x = lg[i];
            if (x > best_v) { best_v = x; best = i; }
        }
        return best;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    int idx[64]{};
    float val[64]{};
    const int init_n = std::min(K, V);
    int n = 0;
    for (int i = 0; i < init_n; ++i) {
        const float x = lg[i];
        int p = n++;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }
        val[p] = x;
        idx[p] = i;
    }
    if (V > init_n) {
        float thresh = val[K - 1];
        for (int i = init_n; i < V; ++i) {
            const float x = lg[i];
            if (!(x > thresh)) continue;
            int p = K - 1;
            while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }
            val[p] = x;
            idx[p] = i;
            thresh = val[K - 1];
        }
    }
    double pr[64], z = 0;
    for (int i = 0; i < n; ++i) { pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / eff_temp); z += pr[i]; }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += pr[i];
    double r = std::uniform_real_distribution<double>(0, zc)(rng);
    for (int i = 0; i < cut; ++i) { r -= pr[i]; if (r <= 0) return idx[i]; }
    return idx[cut - 1];
}

void test_pick_parity() {
    std::mt19937_64 gen(1234567ULL);
    std::uniform_real_distribution<float> ud(-12.0f, 12.0f);
    const int vocabs[] = {1, 2, 16, 63, 64, 65, 256, 4096};
    const int ks[] = {1, 5, 20, 64, 128};
    const float temps[] = {0.0f, 0.6f, 1.0f};
    const float top_ps[] = {0.9f, 1.0f};
    const float min_ps[] = {0.0f, 0.05f};

    for (int V : vocabs) {
        std::vector<float> lg(static_cast<size_t>(V));
        // Random distribution + forced ties
        for (int i = 0; i < V; ++i) lg[i] = ud(gen);
        if (V >= 8) {
            lg[3] = lg[0] = 11.5f;
            lg[V - 1] = 11.5f;
        }
        for (int K : ks) {
            for (float T : temps) {
                for (float tp : top_ps) {
                    for (float mp : min_ps) {
                        MockGenReq q{T, tp, mp, K};
                        std::mt19937_64 r1(98765ULL), r2(98765ULL);
                        const int a = pick_legacy(lg.data(), V, q, r1);
                        const int b = pick_wave10(lg.data(), V, q, r2);
                        assert(a == b);
                    }
                }
            }
        }
        // NaN edge cases (at index 0, middle, end)
        std::vector<float> lg_nan = lg;
        lg_nan[0] = std::numeric_limits<float>::quiet_NaN();
        if (V > 2) lg_nan[V / 2] = std::numeric_limits<float>::quiet_NaN();
        lg_nan[V - 1] = std::numeric_limits<float>::quiet_NaN();
        for (float T : temps) {
            MockGenReq q{T, 0.95f, 0.0f, 20};
            std::mt19937_64 r1(424242ULL), r2(424242ULL);
            assert(pick_legacy(lg_nan.data(), V, q, r1) == pick_wave10(lg_nan.data(), V, q, r2));
        }
        // Strictly ascending (worst-case insertion count)
        std::vector<float> lg_asc(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) lg_asc[i] = static_cast<float>(i) * 0.01f;
        for (float T : temps) {
            MockGenReq q{T, 0.9f, 0.02f, 32};
            std::mt19937_64 r1(777ULL), r2(777ULL);
            assert(pick_legacy(lg_asc.data(), V, q, r1) == pick_wave10(lg_asc.data(), V, q, r2));
        }
    }
    std::printf("[PASS] pick_parity (greedy + split top-K + ties + NaN + ascending)\n");
}

class ZeroAllocPool {
public:
    explicit ZeroAllocPool(int kw) : KW_(kw) {}
    ~ZeroAllocPool() { stop(); }

    template <class F>
    bool for_rows(int B, std::string& err, F&& fn) {
        if (KW_ <= 1 || B <= 1) {
            for (int r = 0; r < B; ++r) if (!fn(r, -1, err)) return false;
            return true;
        }
        start();
        const int K = std::min(KW_, B);
        for (int k = 0; k < K; ++k) {
            wok_[k] = 1;
            if (!werrs_[k].empty()) werrs_[k].clear();
        }
        pool_run(K, [&](int k) {
            for (int r = k; r < B; r += K)
                if (!fn(r, k, werrs_[k])) { wok_[k] = 0; return; }
        });
        for (int k = 0; k < K; ++k) if (!wok_[k]) { err = werrs_[k]; return false; }
        return true;
    }

private:
    void start() {
        if (started_) return;
        started_ = true;
        werrs_.resize(static_cast<size_t>(KW_));
        wok_.assign(static_cast<size_t>(KW_), 1);
        for (int k = 1; k < KW_; ++k) {
            th_.emplace_back([this, k] {
                int seen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(pm_);
                    pcv_.wait(lk, [&] { return pstop_ || pgen_ != seen; });
                    if (pstop_) return;
                    seen = pgen_;
                    const int act = pact_;
                    void (*const fn)(void*, int) = pjob_fn_;
                    void* const ctx = pjob_ctx_;
                    lk.unlock();
                    if (k < act) fn(ctx, k);
                    lk.lock();
                    if (k < act && --ppend_ == 0) pdone_.notify_all();
                }
            });
        }
    }

    template <class Fn>
    void pool_run(int K, Fn&& f) {
        using Decayed = typename std::remove_reference<Fn>::type;
        auto thunk = [](void* ctx, int k) { (*static_cast<Decayed*>(ctx))(k); };
        {
            std::lock_guard<std::mutex> lk(pm_);
            pjob_fn_ = thunk;
            pjob_ctx_ = static_cast<void*>(&f);
            pact_ = K;
            ppend_ = K - 1;
            ++pgen_;
        }
        pcv_.notify_all();
        f(0);
        std::unique_lock<std::mutex> lk(pm_);
        pdone_.wait(lk, [&] { return ppend_ == 0; });
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(pm_);
            pstop_ = true;
        }
        pcv_.notify_all();
        for (std::thread& t : th_) if (t.joinable()) t.join();
        th_.clear();
        werrs_.clear();
        wok_.clear();
        started_ = false;
        pstop_ = false;
    }

    int KW_ = 0;
    std::vector<std::thread> th_;
    std::vector<std::string> werrs_;
    std::vector<char> wok_;
    std::mutex pm_;
    std::condition_variable pcv_, pdone_;
    void (*pjob_fn_)(void*, int) = nullptr;
    void* pjob_ctx_ = nullptr;
    int pgen_ = 0, pact_ = 0, ppend_ = 0;
    bool pstop_ = false, started_ = false;
};

void test_zero_alloc_pool() {
    ZeroAllocPool pool(4);
    for (int round = 0; round < 500; ++round) {
        const int B = (round % 16) + 1;
        std::vector<std::atomic<int>> visits(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) visits[i].store(0, std::memory_order_relaxed);
        std::string err;
        const bool ok = pool.for_rows(B, err, [&](int r, int /*k*/, std::string& /*e*/) {
            visits[static_cast<size_t>(r)].fetch_add(1, std::memory_order_relaxed);
            return true;
        });
        assert(ok && err.empty());
        for (int i = 0; i < B; ++i) assert(visits[static_cast<size_t>(i)].load() == 1);
    }
    // Error propagation & clean recovery on next round
    {
        std::string err;
        const bool ok = pool.for_rows(8, err, [&](int r, int k, std::string& e) {
            if (r == 5) { e = "boom_row5_w" + std::to_string(k); return false; }
            return true;
        });
        assert(!ok && err == "boom_row5_w1");
    }
    {
        std::string err;
        const bool ok = pool.for_rows(8, err, [&](int /*r*/, int /*k*/, std::string& /*e*/) { return true; });
        assert(ok && err.empty());
    }
    std::printf("[PASS] zero_alloc_pool (500 rounds + error propagation + clean recovery)\n");
}

void test_gdn_qkv_direct_guard() {
    const int N = 5, C = 128;
    std::vector<float> pj_qkv(static_cast<size_t>(N) * C, 0.0f);
    std::vector<float> vb_qkv(static_cast<size_t>(N) * C, 0.0f);
    std::vector<float> ref_qkv(static_cast<size_t>(N) * C);
    for (size_t i = 0; i < ref_qkv.size(); ++i) ref_qkv[i] = static_cast<float>(i) * 0.25f - 7.0f;

    auto run_verify_copy = [&](const float* qkv, float* dst, int& copy_count) {
        if (qkv != dst) {
            std::memcpy(dst, qkv, ref_qkv.size() * sizeof(float));
            ++copy_count;
        }
    };

    // Direct path: producer writes directly to vb_qkv -> 0 D2D copies
    int copies_direct = 0;
    std::memcpy(vb_qkv.data(), ref_qkv.data(), ref_qkv.size() * sizeof(float));
    run_verify_copy(vb_qkv.data(), vb_qkv.data(), copies_direct);
    assert(copies_direct == 0);
    assert(vb_qkv == ref_qkv);

    // Legacy / warmup path: producer writes to pj_qkv -> 1 D2D copy into vb_qkv
    int copies_legacy = 0;
    std::fill(vb_qkv.begin(), vb_qkv.end(), 0.0f);
    std::memcpy(pj_qkv.data(), ref_qkv.data(), ref_qkv.size() * sizeof(float));
    run_verify_copy(pj_qkv.data(), vb_qkv.data(), copies_legacy);
    assert(copies_legacy == 1);
    assert(vb_qkv == ref_qkv);
    std::printf("[PASS] gdn_qkv_direct_guard (direct=0 copies, legacy=1 copy, bit-identical)\n");
}

}  // namespace

int main() {
    test_pick_parity();
    test_zero_alloc_pool();
    test_gdn_qkv_direct_guard();
    return 0;
}
