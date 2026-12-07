#include "strata/kernels/gemma_next_abi.hpp"
#include "strata/kernels/gemma4_rdna3_head512_fa.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace strata::kernels::gemma_next;

int g_failures = 0;

#define GN_CHECK(cond)                                                            \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

void set_env_portable(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) {
        unsetenv(k);
    } else {
        setenv(k, v, 1);
    }
#endif
}

void test_default_off_and_env_parsing() {
    set_env_portable("STRATA_GEMMA_NEXT_OPT", nullptr);
    GN_CHECK(!probe_gemma_next_opt_env());
    const char* falsy[] = {"", "0", "false", "true", "10", " 1", "1 ", "yes"};
    for (const char* f : falsy) {
        set_env_portable("STRATA_GEMMA_NEXT_OPT", f);
        GN_CHECK(!probe_gemma_next_opt_env());
    }
    set_env_portable("STRATA_GEMMA_NEXT_OPT", "1");
    GN_CHECK(probe_gemma_next_opt_env());
    set_env_portable("STRATA_GEMMA_NEXT_OPT", nullptr);
    GN_CHECK(!probe_gemma_next_opt_env());
}

void test_dynamic_head_dim_and_compact_kv() {
    const uint32_t dims[] = {128u, 256u, 512u, 768u, 1024u};
    for (uint32_t d : dims) {
        GN_CHECK(is_supported_head_dim(d));
        const auto plan = resolve_rdna3_tile_plan(d, LayerMixKind::GLOBAL_COMPACT_KV, KvPrecision::kFp16);
        GN_CHECK(plan.is_valid_gfx1101(true));
        GN_CHECK(plan.estimated_lds_bytes() <= 65536u);
        if (d >= 512u) {
            GN_CHECK(plan.chunk_qk == 1u && plan.chunk_pv == 1u);
            GN_CHECK(plan.use_wmma == 0u);
            GN_CHECK(plan.blocks_per_cu_by_lds() >= 4u);
        }
    }
    auto bad_wmma = resolve_rdna3_tile_plan(1024u, LayerMixKind::GLOBAL_COMPACT_KV, KvPrecision::kFp16);
    bad_wmma.use_wmma = 1u;
    GN_CHECK(!bad_wmma.is_valid_gfx1101(true));
    auto bad_fp8 = resolve_rdna3_tile_plan(512u, LayerMixKind::GLOBAL_COMPACT_KV, KvPrecision::kFp8E4M3);
    GN_CHECK(!bad_fp8.is_valid_gfx1101(true));
    auto bad_q4 = resolve_rdna3_tile_plan(512u, LayerMixKind::GLOBAL_COMPACT_KV, KvPrecision::kQ4_0);
    GN_CHECK(!bad_q4.is_valid_gfx1101(true));

    const auto c512 = CompactKvRowLayout::make(512u, 128u);
    GN_CHECK(c512.is_valid() && c512.compact_stride == 640u);
    GN_CHECK(std::fabs(c512.memory_reduction_ratio() - 0.375f) < 1e-6f);

    const auto c1024 = CompactKvRowLayout::make(1024u, 256u);
    GN_CHECK(c1024.is_valid() && c1024.compact_stride == 1280u);
    GN_CHECK(std::fabs(c1024.memory_reduction_ratio() - 0.375f) < 1e-6f);

    GN_CHECK(!CompactKvRowLayout::make(512u, 48u).is_valid());
}

void test_gemma4_and_gemma_next_abi_factories() {
    const auto abi12b = make_gemma4_12b_unified_abi(true);
    GN_CHECK(abi12b.validate());
    GN_CHECK(abi12b.count_mix(LayerMixKind::SWA) == 40u);
    GN_CHECK(abi12b.count_mix(LayerMixKind::GLOBAL_COMPACT_KV) == 8u);
    GN_CHECK(abi12b.spec.kind == SpecDraftKind::G_MTP_4L);
    GN_CHECK(abi12b.spec.resolve_draft_len(16u, false) == 0u);
    GN_CHECK(abi12b.spec.resolve_draft_len(128u, false) == 3u);
    GN_CHECK(abi12b.spec.resolve_draft_len(128u, true) == 2u);

    const auto abie4b = make_gemma4_e4b_abi();
    GN_CHECK(abie4b.validate());
    GN_CHECK(abie4b.count_mix(LayerMixKind::SHARED_KV) == 18u);
    GN_CHECK(abie4b.kv_dag.resolve_root_donor(41u) == 23u);
    GN_CHECK(abie4b.kv_dag.resolve_root_donor(40u) == 22u);
    GN_CHECK(abie4b.spec.clustered_vocab.effective_proj_rows() == 6144u);
    GN_CHECK(abie4b.spec.clustered_vocab.mac_reduction_factor() > 42.6);

    const auto g5 = make_gemma_next_preview_abi(1024u);
    GN_CHECK(g5.validate());
    GN_CHECK(g5.count_mix(LayerMixKind::LINEAR_GDN) == 32u);
    GN_CHECK(g5.count_mix(LayerMixKind::SWA) == 8u);
    GN_CHECK(g5.count_mix(LayerMixKind::GLOBAL_COMPACT_KV) == 8u);
    GN_CHECK(g5.linear_state_bytes_fp32(1u) > 0u);
    GN_CHECK(g5.mor.is_enabled() && g5.mor.effective_max_depth() == 3u);
    GN_CHECK(std::fabs(g5.mor.estimated_kv_factor() - (1.0f / 3.0f)) < 1e-5f);
    GN_CHECK(g5.spec.kind == SpecDraftKind::EAGLE3 && g5.spec.n_eagle_taps == 3u);
    GN_CHECK(g5.spec.resolve_draft_len(256u, false) == 4u);
    GN_CHECK(g5.spec.resolve_draft_len(256u, true) == 2u);
}

void test_dag_cycle_and_mor_guards() {
    CrossLayerKvDag dag{};
    dag.reset(16u);
    GN_CHECK(!dag.set_edge(4u, 4u));
    GN_CHECK(!dag.set_edge(4u, 8u));
    GN_CHECK(dag.set_edge(10u, 4u));
    GN_CHECK(dag.set_edge(14u, 10u));
    GN_CHECK(dag.validate_dag());
    GN_CHECK(dag.resolve_root_donor(14u) == 4u);

    MorDepthMetadata bad_mor{};
    bad_mor.routing_kind = MorRoutingKind::kExpertChoice;
    bad_mor.min_recursion_depth = 1u;
    bad_mor.max_recursion_depth = 3u;
    bad_mor.block_start_layer = 4u;
    bad_mor.block_end_layer = 20u;
    bad_mor.capacity_schedule = {0.5f, 0.8f, 0.2f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    GN_CHECK(!bad_mor.validate(32u));
}

}  // namespace

int main() {
    test_default_off_and_env_parsing();
    test_dynamic_head_dim_and_compact_kv();
    test_gemma4_and_gemma_next_abi_factories();
    test_dag_cycle_and_mor_guards();
    if (g_failures > 0) {
        std::fprintf(stderr, "gemma_next_abi_test: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("gemma_next_abi_test: ALL 4 SUITES PASSED\n");
    return 0;
}
