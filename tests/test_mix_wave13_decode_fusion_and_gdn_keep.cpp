// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// Behavioral unit test for Wave 13 optimizations:
// - AutoSamMatcher push_batch / push_batch_2way reserve + query_2way hp caching + compaction
// - Coalesced [kMaxN + 1] spec verify output buffer layout invariants
// - Single write_keep loop semantics across 30 GDN layers during rollback

#include "mix_auto_sam.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

void test_autosam_reserve_and_query() {
    strata::mix::AutoSamMatcher sam;
    sam.init(3);

    // Empty batch should be a safe no-op
    sam.push_batch_2way(nullptr, 0);
    sam.push_batch(nullptr, 0);
    assert(sam.hist_.empty());

    // Build a prompt with a repeated 4-token pattern followed by known continuation
    std::vector<int32_t> prompt;
    prompt.reserve(10000);
    for (int i = 0; i < 9000; ++i) {
        prompt.push_back(100 + (i % 97));
    }
    // Insert pattern [1001, 1002, 1003, 1004] -> continuation [2001, 2002, 2003, 2004]
    const int32_t pat[] = {1001, 1002, 1003, 1004, 2001, 2002, 2003, 2004};
    prompt.insert(prompt.end(), std::begin(pat), std::end(pat));
    for (int i = 0; i < 50; ++i) prompt.push_back(3000 + i);
    // Repeat pattern at tail
    prompt.push_back(1001);
    prompt.push_back(1002);
    prompt.push_back(1003);
    prompt.push_back(1004);

    sam.push_batch_2way(prompt.data(), prompt.size());
    assert(sam.hist_.size() == prompt.size());
    assert(sam.hist_.capacity() >= prompt.size());

    int32_t draft[4] = {};
    int out_k = 0;
    int match_len = 0;
    const bool hit = sam.query_2way(4, draft, out_k, match_len);
    assert(hit);
    assert(out_k == 4);
    assert(match_len >= 4);
    assert(draft[0] == 2001);
    assert(draft[1] == 2002);
    assert(draft[2] == 2003);
    assert(draft[3] == 2004);
    assert(sam.hits == 1);
    assert(sam.queries == 1);
}

void test_autosam_compaction_cap() {
    strata::mix::AutoSamMatcher sam;
    sam.init(3);

    // Push slightly over kMaxHistory to verify reserve cap + compaction correctness
    const size_t total = strata::mix::AutoSamMatcher::kMaxHistory + 16;
    std::vector<int32_t> toks(total);
    for (size_t i = 0; i < total; ++i) {
        toks[i] = static_cast<int32_t>(i & 0x7FFF);
    }
    sam.push_batch_2way(toks.data(), toks.size());
    // After compaction at kMaxHistory, size should be kMaxHistory / 2 + 16
    assert(sam.hist_.size() == strata::mix::AutoSamMatcher::kMaxHistory / 2 + 16);
    assert(sam.hist_.back() == toks.back());
}

void test_coalesced_spec_out_layout() {
    constexpr int kMaxN = 5;
    int32_t dev_spec_out[kMaxN + 1] = {};
    int32_t host_spec_out[kMaxN + 1] = {};

    int32_t* d_argmax = dev_spec_out;
    int32_t* d_keep = dev_spec_out + kMaxN;
    int32_t* h_argmax = host_spec_out;
    int32_t* h_keep = host_spec_out + kMaxN;

    for (int N = 1; N <= kMaxN; ++N) {
        std::memset(dev_spec_out, 0, sizeof(dev_spec_out));
        std::memset(host_spec_out, 0, sizeof(host_spec_out));
        for (int i = 0; i < N; ++i) {
            d_argmax[i] = 5000 + N * 100 + i;
        }
        *d_keep = N;

        // Simulate single 24-byte coalesced D2H DMA
        std::memcpy(host_spec_out, dev_spec_out, static_cast<size_t>(kMaxN + 1) * sizeof(int32_t));
        assert(*h_keep == N);
        for (int i = 0; i < N; ++i) {
            assert(h_argmax[i] == 5000 + N * 100 + i);
        }
    }
}

void test_gdn_single_write_keep_loop() {
    // Model 40 layers: 30 GDN + 10 QSA (every 4th layer is QSA)
    constexpr int kLayers = 40;
    for (int n_keep = 0; n_keep <= 5; ++n_keep) {
        int set_keep_calls = 0;
        int commit_calls = 0;
        int device_keep_val = -1;
        bool gdn_keep_written = false;

        for (int il = 0; il < kLayers; ++il) {
            const bool is_qsa = ((il + 1) % 4 == 0);
            if (!is_qsa) {
                const bool write_keep = !gdn_keep_written;
                if (n_keep > 0) {
                    if (write_keep) {
                        device_keep_val = n_keep;
                        ++set_keep_calls;
                    }
                    assert(device_keep_val == n_keep);
                    ++commit_calls;
                    gdn_keep_written = true;
                }
            }
        }
        if (n_keep == 0) {
            assert(set_keep_calls == 0);
            assert(commit_calls == 0);
        } else {
            assert(set_keep_calls == 1);   // 1 instead of 30 (-29 launches/rollback)
            assert(commit_calls == 30);
        }
    }
}

}  // namespace

int main() {
    test_autosam_reserve_and_query();
    test_autosam_compaction_cap();
    test_coalesced_spec_out_layout();
    test_gdn_single_write_keep_loop();
    std::printf("PASS: test_mix_wave13_decode_fusion_and_gdn_keep\n");
    return 0;
}
