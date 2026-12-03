// src/core/arch_defaults.cpp - see include/strata/core/arch_defaults.hpp.
#include "strata/core/arch_defaults.hpp"
#include "strata/core/defaults_026.hpp"

#include "strata/kernels/gfx_arch.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch) {
    return arch_default_env(gcn_arch, strata::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch, bool defaults026) {
#if defined(_WIN32)
    return arch_default_env(gcn_arch, defaults026, true);
#else
    return arch_default_env(gcn_arch, defaults026, false);
#endif
}

std::vector<std::pair<std::string, std::string>> arch_default_env(const char* gcn_arch, bool defaults026, bool windows) {
    std::vector<std::pair<std::string, std::string>> t;
    if (strata::kernels::gfx_arch_is_gfx12(gcn_arch)) {
        // gfx1200 / gfx1201 (RDNA4): the PROMPT half of the gfx1151 table (reported exact on an R9700 in #1478, re-checked
        // bitwise in notes-142-amd.md) plus four decode switches measured one at a time on an R9700 in 0.2.7 (p620, IQ3_S,
        // engine 0.1.51, 8K prompt, rotated pairs): ATTN_LANECELL + ATTN_MERGE_V2 +1.9%, TSUM +1.9%, EXPDEC +0.6%, GDN_SPLIT
        // 0.0%; the four together +3.5% (3/3 pairs) with the answer md5 identical to the default.  The rest of the gfx1151
        // decode half stays out (PF_GEMM/PF_FUSED are bit-changing; Q8_PACKED, SH_STREAM and QFUSE were measured on other
        // cards only, and the whole half measured slower here when it was tried as one block).
        // STRATA_HCD_EXACT is left out: it needs the gfx1151 hipBLASLt tuning table, finds none on gfx12, says so on every start
        // and does nothing (measured: with and without it identical, 0.0 to +0.1%).
        // STRATA_GDN_CONVL2 is AMD-only on purpose: it is not bitwise on CUDA 13.3 sm_120 (#1522), and this table is never
        // consulted by a CUDA build.
        const char* off12 = std::getenv("STRATA_GFX12_DEFAULTS");
        if (off12 != nullptr && off12[0] == '0') return t;
        t = {
            {"STRATA_GDN_HEAD", "1"},
            {"STRATA_GDN_PP", "2"},
            {"STRATA_GDN_CONVL2", "1"},
            {"STRATA_GDN_NOY", "1"},
            {"STRATA_CVEC_FUSE", "1"},
        };
        if (defaults026) return t;   // STRATA_DEFAULTS=026: v0.2.6's table, the prompt half only
        // decode (bit-identical on the R9700 measurement above)
        t.push_back({"STRATA_ATTN_LANECELL", "1"});
        t.push_back({"STRATA_ATTN_MERGE_V2", "1"});
        t.push_back({"STRATA_TSUM", "1"});
        t.push_back({"STRATA_EXPDEC", "1"});
        return t;
    }
    // 2026-12-03 (gfx1101 / RX 7800 XT, pen's machine): a decode window is 2-8 rows, and the Sync pack's bf16
    // dense / HC / router GEMVs all go through bf16_gemv_fp32_mmvf_multi.  Its rows path reads the activations
    // once for four output rows instead of once per row, and is bit-identical to the multi kernel it replaces
    // (src/kernels/mmvf_rows_parity.cpp, captured under a graph too).  The upstream discrete-RDNA3 exact table
    // also carries this switch.  It is a gain only where measured, so it is on for gfx1101 alone here.
    //
    // Run 2 adds three more switches whose bit-identical/exact evidence is in this tree:
    //   ATTN_LANECELL  the decode attention score phase one cell per thread; scores are bit-identical and lose the
    //                  12 shuffle reductions per cell (qsa_decode_attn.cu:173, 914-916).
    //   QL_TQMIX_SMEM  the bih3/R1Q2 expert codebook read from LDS, staged once per block; the same 4 KiB entries,
    //                  so bitwise the same sums (iq_kernels.cu:2757-2762, 8851-8852).  This is the Sync pack's
    //                  resident-expert path, so it is the one switch here that is specific to this app.
    //   TSUM           the rows / fused-GR warp sums as one transposed butterfly, bitwise the same values
    //                  (native_bf16.cu:185, fused_gr.cu:2033, iq_kernels.cu:8938); the rows path needs MMVF_ROWS on.
    //
    // Run 3 adds the five exact, memory-neutral decode switches that run 2 held for this A/B (GFX11_INVENTORY.md
    // section 2.2); each file:line below was re-opened in this tree before it was added:
    //   ATTN_MERGE_V2  the attention partials merged by attn_merge_v2_kernel: "bitwise the same output"
    //                  (qsa_decode_attn.cu:935, read at :929; parity harness qsa_merge_daily_parity.cpp).  The
    //                  gfx12 table above already carries it.
    //   LFUSE          fewer launch boundaries around the shared expert and the KV append: the gate/up pair is
    //                  "bitwise the two calls" (shared_expert.cu:228), one KV append launch per window keeps
    //                  "every token's code ... the single launch's" (kv_q8.cu:30-32), and the gated combine uses
    //                  the same expression and order (native_moe.cu:34-38).
    //   GDN_SPLIT      the GDN step over 4 blocks per head: "Every column's arithmetic is the original's ...
    //                  bitwise equal" (verify_kernels.cu:393-401, 1255).  It is on in the gfx1151 table here
    //                  and measured 0.0% on the R9700 (the gfx12 note above), so its expected gain is neutral.
    //   PLE_BATCH      the verify window's PLE key / value projections at once: "every row's arithmetic is the
    //                  single-row call's" (verify.cpp:1525-1527, read at :1528); ple_key_ / ple_val_ are carved
    //                  unconditionally (verify.cpp:1130), so it allocates nothing.
    //   HEAD_MIX_MULTI the head's hyper-connection read for the window's rows in one launch: "bitwise the same
    //                  sums" (verify.cpp:412, mtp.cpp:1223; read at verify.cpp:416 and mtp.cpp:1120).  HIP has no
    //                  other default route to it (the code is opt-in there), which is why the A/B is its proof.
    // Off: STRATA_GFX11_DEFAULTS=0 (the whole set), STRATA_DEFAULTS=026 (v0.2.6), or the switch's own NAME=0;
    // a value the user sets always wins (apply_arch_defaults skips an existing variable).
    if (strata::kernels::gfx_arch_is(gcn_arch, "gfx1101")) {
        const char* off11 = std::getenv("STRATA_GFX11_DEFAULTS");
        if (defaults026 || (off11 != nullptr && off11[0] == '0')) return t;
        // 2026-12-03 PC A/B on RX 7800 XT (Sync-M, 64K, q4_0/k8v4, R7):
        // Dropped STRATA_GDN_SPLIT (400 error with Sync-M's --lookup-max-t 12: windows > 8 need batched GDN commit)
        // and STRATA_QL_TQMIX_SMEM (40.54 tok/s vs 42.45 tok/s A10 median, -4.5% regression).
        // Added STRATA_EXPERT_V2 (45.28 vs 43.67 tok/s on Sync-M k8v4 R7, +3.7%, zero VRAM cost, bitwise exact)
        // and STRATA_FUSE_HITS (45.58 tok/s, folds moe_hit_add into combine to eliminate redundant MoE read/write).
        t = {
            {"STRATA_MMVF_ROWS", "1"},        // 4-row bf16 GEMV: bit-identical, parity CTest (S25)
            {"STRATA_ATTN_LANECELL", "1"},    // decode attention scores, one cell per thread: bit-identical (S25)
            {"STRATA_ATTN_MERGE_V2", "1"},    // attention partial merge: bitwise the same output (run 3)
            {"STRATA_EXPERT_V2", "1"},        // exact expert kernel v2: +3.7% on RX 7800 XT, zero VRAM cost
            {"STRATA_TSUM", "1"},             // transposed butterfly sums: bitwise the same values (S26)
            {"STRATA_LFUSE", "1"},            // shared-expert / KV-append fusions: bitwise the calls they fold (run 3)
            {"STRATA_FUSE_HITS", "1"},        // fold moe_hit_add into combine: eliminates redundant MoE read/write
            {"STRATA_PLE_BATCH", "1"},        // window PLE key / value at once: the single-row arithmetic (run 3)
            {"STRATA_HEAD_MIX_MULTI", "1"},   // head hyper-connection multi read: bitwise the same sums (run 3)
        };
        return t;
    }
    if (!strata::kernels::gfx_arch_is_gfx1151(gcn_arch)) return t;
    const char* off = std::getenv("STRATA_GFX1151_DEFAULTS");
    if (off != nullptr && off[0] == '0') return t;
    // Exact (bitwise) on Aurora, each with its measured gain in aurora_s23.md:
    t = {
        // prompt
        {"STRATA_GDN_HEAD", "1"},        // the GDN recurrence, four lanes a column + the grid-stride norm (S23)
        {"STRATA_GDN_PP", "2"},          //   two columns per lane: 64K prompt +2.9% (stream A, round 2)
        {"STRATA_GDN_CONVL2", "1"},      // conv + q/k L2 norm in one kernel: 64K -0.3 s (stream A)
        {"STRATA_GDN_NOY", "1"},         // no dead FP32 store of the norm (stream A)
        {"STRATA_CVEC_FUSE", "1"},       // a steered layer's write, control vector and next norm in one pass (S23)
        {"STRATA_HCD_EXACT", "1"},       // the HC down GEMM in hipBLASLt solution 1176's k order: 64K +1.8% (stream S)
        {"STRATA_PF_PAD", "1"},          // padded GEMM row strides (acts with STRATA_PF_GEMM; inert without it) (S23)
        {"STRATA_TOPK_REG_MIN_BLOCKS", "4096"},   // the register top-k from 16K cells, not 28K: same ids; per 2,048 queries the ref takes 1.0 / 2.4 / 3.9 ms at 16K / 20K / 24K cells, the scan 0.87 / 0.93 / 1.00
        // decode
        {"STRATA_Q8_PACKED", "1"},       // the packed Q8_0 decode layout: +2.3% (S26)
        {"STRATA_Q6_PACKED", "1"},       // the packed Q6_K heads (S26)
        {"STRATA_MMVF_ROWS", "1"},       // bf16 multi-row GEMV, 4 rows per block (S25)
        {"STRATA_ATTN_LANECELL", "1"},   // decode attention scores, one cell per thread (S25)
        {"STRATA_EXPERT_V2", "1"},       // the grouped decode experts, IQ3_S gate/up + IQ4_NL down (S26)
        {"STRATA_TSUM", "1"},            // several warp sums as one transposed butterfly (S26)
        {"STRATA_LFUSE", "1"},           // fewer launches around the shared expert and the KV append (S26)
        {"STRATA_GDN_SPLIT", "1"},       // the GDN step over 4 blocks per head (S25/S26)
        {"STRATA_QFUSE", "1"},           // activation q8_1 images written by their producers (S26)
        {"STRATA_PLE_BATCH", "1"},       // the verify window's PLE key / value projections at once (S25)
        {"STRATA_SH_STREAM", "1"},       // the shared expert on its own stream: decode +1.8% / +6.7% (UD-Q4_K_XL) (140-m)
    };
    // 0.2.7: Windows gfx1151 leaves the shared-expert fork off (the HIP default).  Interleaved A/B on a Strix Halo Windows PC (Qwen
    // IQ3_S, engine 0.1.51, 9 chat answers each, 4K prompt): decode 43.9 / 43.6 / 43.2 tok/s with it, 48.3 / 46.0 / 46.6 without
    // (+6.9% median), prompts unchanged, the token ids identical either way (docs/STRIX_HALO_WINDOWS.md).  Linux gfx1151 keeps the
    // fork on until it is measured there.  STRATA_SH_STREAM=1 turns it back on; STRATA_DEFAULTS=026 keeps v0.2.6's table.
    if (windows && !defaults026) {
        for (auto it = t.begin(); it != t.end(); ++it) {
            if (it->first == "STRATA_SH_STREAM") { t.erase(it); break; }
        }
    }
    return t;
}

bool igpu_prompt_defaults_arch(const char* gcn_arch) {
    return strata::kernels::gfx_arch_is(gcn_arch, "gfx1103") || strata::kernels::gfx_arch_is(gcn_arch, "gfx1150") ||
           strata::kernels::gfx_arch_is(gcn_arch, "gfx1151");
}

bool igpu_prompt_set_enabled(const char* gcn_arch, bool windows) {
    const char* off = std::getenv("STRATA_IGPU_DEFAULTS");
    if (off != nullptr && off[0] == '0') return false;
    const char* e = std::getenv("STRATA_IGPU_PROMPT_SET");
    if (e != nullptr && e[0] == '1') return true;
    if (e != nullptr && e[0] == '0') return false;
    return kIgpuPromptSetDefaultOn && !windows && strata::kernels::gfx_arch_is(gcn_arch, "gfx1103");
}

bool igpu_uma_arena_default(const char* gcn_arch, bool integrated, bool windows, bool on) {
    if (!integrated) return false;
    const char* reg = std::getenv("STRATA_UMA_REGISTER");
    if (reg != nullptr && reg[0] == '1') return false;
    // 0.2.1.2: a Strix Halo (gfx1151) on Windows.  Registering the 47 GiB arena with the driver took ALL the free VRAM (91 GiB before,
    // 0 after; BIOS carve-out 64 GB + 32 GB shared): the expert cache got 0 slots and the engine exited ("the embedding buffer
    // failed"), 3 of 3 starts (notes-022-strix.md).  Unregistered, the arena is held by the working-set lock and the cache gets
    // 24,576 slots.  Independent of `on` (that is the 780M's opt-in).  STRATA_ARENA_PIN_GIB=N / 0 still registers it.
    if (windows) return strata::kernels::gfx_arch_is(gcn_arch, "gfx1151");
    return on && strata::kernels::gfx_arch_is(gcn_arch, "gfx1103");
}

std::vector<std::pair<std::string, std::string>> igpu_default_env(const char* gcn_arch, bool integrated) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!integrated || !igpu_prompt_defaults_arch(gcn_arch)) return t;
#if defined(_WIN32)
    const bool win = true;
#else
    const bool win = false;
#endif
    if (!igpu_prompt_set_enabled(gcn_arch, win)) return t;
    // Measured on a Radeon 780M (gfx1103, P2006, Q2_0, notes-153-igpu.md / notes-148-amd.md): prompts 109.5 -> 214.7 tok/s
    // with the first four, 233 with HC_UPMIX, decode unchanged.  Dense projections are 63% of a prompt's GPU time there.
    t = {
        {"STRATA_HIP_WMMA", "1"},      // the prompt attention on matrix cores
        {"STRATA_PF_GEMM", "1"},       // the prompt's FP16 projections on the 128 x 256 WMMA GEMM
        {"STRATA_PA_FAST", "1"},       // the prompt attention with single FP16 q and p
        {"STRATA_SELECT_WMMA", "1"},   // the block scorer on matrix cores
        {"STRATA_HC_UPMIX", "1"},      // the hyper-connection up projection with its epilogue
    };
    return t;
}

static void set_default(const std::pair<std::string, std::string>& kv) {
#if defined(_WIN32)
    _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
    setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
}

std::vector<std::string> apply_arch_defaults(const char* gcn_arch, bool integrated) {
    std::vector<std::string> set;
    for (const auto& kv : arch_default_env(gcn_arch)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
        set_default(kv);
        set.push_back(kv.first);
    }
    if (!set.empty()) {
        const bool g12 = strata::kernels::gfx_arch_is_gfx12(gcn_arch);
        const bool g11d = !g12 && strata::kernels::gfx_arch_is(gcn_arch, "gfx1101");
        std::fprintf(stderr, "strata: %s: %zu exact speed switches on by default (%s=0 turns "
                             "them off; a switch you set is kept): ",
                     g12 ? "gfx12 (RDNA4)" : g11d ? "gfx1101 (RDNA3)" : "gfx1151 (Strix Halo)", set.size(),
                     g12 ? "STRATA_GFX12_DEFAULTS" : g11d ? "STRATA_GFX11_DEFAULTS" : "STRATA_GFX1151_DEFAULTS");
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    std::vector<std::string> igpu;
    for (const auto& kv : igpu_default_env(gcn_arch, integrated)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;
        set_default(kv);
        igpu.push_back(kv.first);
    }
    if (!igpu.empty()) {
        std::fprintf(stderr, "strata: integrated GPU (%s): the matrix-core prompt set is on (1.6x to 2x faster prompts on a "
                             "Radeon 780M, the answers differ in the last bits): ", gcn_arch);
        for (size_t i = 0; i < igpu.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", igpu[i].c_str() + 7);
        std::fprintf(stderr, ".  Turn one off with NAME=0 (for example STRATA_HC_UPMIX=0), all of them with STRATA_IGPU_PROMPT_SET=0");
#if defined(_WIN32)
        std::fprintf(stderr, ".  Not yet tested on Windows");
#endif
        std::fprintf(stderr, "\n");
        set.insert(set.end(), igpu.begin(), igpu.end());
    }
    return set;
}

}  // namespace strata::core
