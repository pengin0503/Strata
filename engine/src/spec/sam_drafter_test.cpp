// src/spec/sam_drafter_test.cpp - Unit tests for SamDrafter, SamLookupSource, and CascadeRouter.
#include "strata/spec/sam_drafter.hpp"
#include "strata/spec/draft_source.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <cstdio>
#include <random>
#include <vector>

namespace {
int g_fails = 0;
#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fails; \
    } \
} while (0)
}  // namespace

int main() {
    using namespace strata::spec;

    {
        SamDrafter sam;
        const std::vector<int32_t> seq = {10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30, 40};
        sam.append(seq.data(), seq.size());
        CHECK(sam.match_len() == 4);
        const auto d = sam.draft(3);
        CHECK(d.size() == 3 && d[0] == 50 && d[1] == 60 && d[2] == 70);
    }

    {
        SamDrafter sam;
        SuffixDrafter sfx;
        std::vector<int32_t> code;
        code.insert(code.end(), {1, 2, 3});
        for (int i = 0; i < 20; ++i) code.push_back(100 + i);
        for (int r = 0; r < 8; ++r) {
            code.insert(code.end(), {1, 2, 3, 500 + r, 600 + r});
        }
        code.insert(code.end(), {1, 2, 3, 100, 101, 102, 103});
        sam.append(code.data(), code.size());
        sfx.append(code.data(), code.size());
        CHECK(sam.match_len() == 7);
        const auto d = sam.draft(4);
        CHECK(d.size() == 4 && d[0] == 104 && d[1] == 105 && d[2] == 106 && d[3] == 107);
    }

    {
        SamDrafter sam;
        const std::vector<int32_t> hist = {5, 6, 7, 8, 9, 10, 11, 42, 5, 6};
        sam.append(hist.data(), hist.size());
        const size_t sz_before = sam.size();
        const int ml_before = sam.match_len();
        const int32_t extra[] = {7, 8};
        int32_t out[4] = {};
        int m = 0;
        const int k = sam.propose_after(extra, 2, 3, out, &m);
        CHECK(k == 3 && m == 4 && out[0] == 9 && out[1] == 10 && out[2] == 11);
        CHECK(sam.size() == sz_before && sam.match_len() == ml_before);

        SamLookupSource src(sam);
        const int32_t tail[] = {5, 6, 7, 8};
        int32_t out2[4] = {};
        int m2 = 0, src_idx = -1;
        const int k2 = propose_from_sources(src, tail, 4, 2, 3, 3, out2, &m2, &src_idx);
        CHECK(k2 == 3 && m2 == 4 && src_idx == 0 && out2[0] == 9 && out2[1] == 10 && out2[2] == 11);
    }

    {
        SamDrafter sam(1024, 1024);
        for (int i = 0; i < 2500; ++i) sam.extend(i % 64);
        CHECK(sam.size() <= 1024);
        CHECK(sam.match_len() > 0);
        const auto d = sam.draft(4);
        CHECK(!d.empty());
        sam.reset();
        CHECK(sam.size() == 0 && sam.match_len() == 0);
    }

    CHECK(!cascade_should_skip_neural_draft(3, false));
    CHECK(cascade_should_skip_neural_draft(4, false));
    CHECK(!cascade_should_skip_neural_draft(5, true));
    CHECK(cascade_should_skip_neural_draft(6, true));

    {
        std::mt19937 rng(20261205);
        SamDrafter sam;
        std::vector<int32_t> hist;
        for (int step = 0; step < 500; ++step) {
            const int32_t t = (step % 25 < 10 && hist.size() > 20) ? hist[hist.size() - 20] : static_cast<int32_t>(rng() % 8);
            sam.extend(t);
            hist.push_back(t);
            const auto d = sam.draft(4);
            if (!d.empty()) {
                const int ml = sam.match_len();
                CHECK(ml > 0 && static_cast<size_t>(ml) < hist.size());
                bool found = false;
                const size_t pat_len = static_cast<size_t>(ml) + d.size();
                for (size_t i = 0; i + pat_len <= hist.size(); ++i) {
                    bool ok = true;
                    for (int j = 0; j < ml; ++j) {
                        if (hist[i + j] != hist[hist.size() - ml + j]) { ok = false; break; }
                    }
                    if (!ok) continue;
                    for (size_t j = 0; j < d.size(); ++j) {
                        if (hist[i + ml + j] != d[j]) { ok = false; break; }
                    }
                    if (ok) { found = true; break; }
                }
                CHECK(found);
            }
        }
    }

    if (g_fails == 0) std::printf("sam_drafter_test: OK\n");
    return g_fails == 0 ? 0 : 1;
}
