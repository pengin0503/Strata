#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

#include "../include/strata/kernels/gfx1101_hipfire_verify.hpp"

using namespace strata::kernels::gfx1101;

static void test_q8x_verify_gfx1101() {
    assert(!is_q8x_verify_enabled());
    for (uint32_t b = 2; b <= 5; ++b) {
        assert((Q8xVerifyConfig::psx_bytes(b) % 256u) == 16u);
        assert(Q8xVerifyConfig::pdd_bytes(b) == 320u);
    }
    assert(Q8xVerifyConfig::use_persistent_v4(2048, 4));
    assert(Q8xVerifyConfig::use_persistent_v4(5120, 4));
    assert(!Q8xVerifyConfig::use_persistent_v4(8192, 4));
    assert(!Q8xVerifyConfig::use_persistent_v4(2048, 5));
    assert(Q8xVerifyConfig::persistent_grid_blocks(2048, 2, 30) == 60u);
    assert(Q8xVerifyConfig::persistent_grid_blocks(256, 2, 30) == 32u);
}

static void test_wmma_verify_attn_plan() {
    assert(!is_wmma_verify_attn_enabled());
    const auto p_mtp = plan_wmma_verify_attn_gfx1101(24, 2, 4, 32768);
    assert(p_mtp.qt == 3u && p_mtp.n_blk == 30u && p_mtp.lds_bytes == 45760u);

    const auto p_1row_long = plan_wmma_verify_attn_gfx1101(24, 2, 1, 65536);
    assert(p_1row_long.qt == 1u && p_1row_long.n_blk == 45u && p_1row_long.reduce_unroll == 6u);

    const auto p_kv4 = plan_wmma_verify_attn_gfx1101(24, 4, 4, 32768);
    assert(p_kv4.qt == 2u && p_kv4.n_blk == 22u);
}

static void test_bounded_arena_and_draft_vocab() {
    assert(!is_draft_vocab_compact_enabled());
    std::vector<ArenaMemberReq> reqs = {
        {"blk.1.attn_norm", 8192},
        {"blk.0.attn_norm", 100},
        {"blk.2.big_weight", 200ull * 1024 * 1024},
        {"blk.3.big_weight", 200ull * 1024 * 1024},
    };
    const auto plan = plan_bounded_arena(reqs, 256ull * 1024 * 1024);
    assert(plan.root_sizes.size() == 2u);
    assert(plan.placements[0].name == "blk.0.attn_norm" && plan.placements[0].offset == 0u);
    assert(plan.placements[1].offset == 256u);
    for (const auto& pl : plan.placements) {
        assert((pl.offset % 256u) == 0u);
    }

    std::vector<uint8_t> zero_mask(200, 0);
    zero_mask[10] = 1;
    zero_mask[20] = 1;
    zero_mask[30] = 1;
    std::vector<int32_t> cands;
    for (int32_t i = 0; i < 100; ++i) cands.push_back(i);

    const auto cmp = compact_draft_vocab_ids(cands, zero_mask, 64u);
    assert(cmp.pruned_zero_rows == 3u && cmp.kept_ids.size() == 97u && cmp.padded_rows == 128u);
}

int main() {
    test_q8x_verify_gfx1101();
    test_wmma_verify_attn_plan();
    test_bounded_arena_and_draft_vocab();
    std::cout << "v12_gfx1101_hipfire_verify_test: ALL PASSED\n";
    return 0;
}
