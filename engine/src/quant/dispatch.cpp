// src/quant/dispatch.cpp - kernel lookup: the best kernel of an arithmetic contract that this CPU can run.
// PR #19 Lane 03: hardened Zen 5 AVX-512 selection, safe ISA/contract fallback, null/cap guards.
#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "registry.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"

namespace strata::quant {
namespace {

constexpr int kMaxK = 32;

// Strictly opt-in environment switches (default OFF -> exact baseline behavior, Delta-KLD = 0).
bool env_flag_enabled(const char* name) noexcept {
    const char* raw = std::getenv(name);
    return raw != nullptr && std::strcmp(raw, "1") == 0;
}

bool strict_zen5_avx512_enabled() noexcept {
    return env_flag_enabled("STRATA_QUANT_AVX512_STRICT_VNNI");
}

bool safe_fallback_enabled() noexcept {
    return env_flag_enabled("STRATA_QUANT_SAFE_FALLBACK");
}

bool dot_x4_disabled() noexcept {
    return env_flag_enabled("STRATA_QUANT_NO_DOT_X4");
}

// Verifies that `isa` is at or below `max_isa` and safely runnable on this CPU.
// On Zen 5 (Ryzen 7 9700X) with strict VNNI mode opted in, requires the full
// AVX-512F/DQ/BW/VL + AVX-512 VNNI + AVX2 + BMI2 bundle before selecting Avx512,
// otherwise cleanly falling back to Avx2 -> Avx1 -> Scalar.
bool isa_runnable(Isa isa, Isa max_isa) noexcept {
    if ((int) isa > (int) max_isa) return false;
    if (!isa_ok(isa)) return false;
    if (isa == Isa::Avx512 && strict_zen5_avx512_enabled()) {
        const Caps& c = caps();
        return c.avx512 && c.avx512_vnni && c.avx2 && c.bmi2;
    }
    return true;
}

template <typename K, typename T, int N>
int gather(const T (&tables)[N], Type t, Arith a, const K** out, int cap, Type K::*field) noexcept {
    if (out == nullptr || cap <= 0) return 0;

    // Collect into a full scratch buffer first, sort best-ISA-first, and only then
    // truncate to `cap` so small caller buffers never drop higher-ISA (AVX-512) kernels.
    const K* scratch[kMaxK];
    int found = 0;
    for (const T& tb : tables) {
        if (tb.v == nullptr || tb.n <= 0) continue;
        for (int i = 0; i < tb.n; ++i) {
            const K& k = tb.v[i];
            if (k.fn == nullptr) continue;
            if (k.*field == t && k.arith == a && found < kMaxK) {
                scratch[found++] = &k;
            }
        }
    }

    // Best (widest hardware) first; preserve deterministic table order on ties.
    std::stable_sort(scratch, scratch + found, [](const K* x, const K* y) {
        return (int) x->isa > (int) y->isa;
    });

    const int n = found < cap ? found : cap;
    for (int i = 0; i < n; ++i) out[i] = scratch[i];
    return n;
}

int collect_dots(Type w, Arith a, const DotKernel** out, int cap) noexcept {
    // Widest hardware tables listed first for deterministic preference and zero truncation risk.
    const DotTable tables[] = {
#ifdef STRATA_QUANT_X86_TIERS
        avx512_dot_table(), avx2_dot_table(), avx_dot_table(),
#endif
#ifdef STRATA_QUANT_ARM_TIERS
        neon_dot_table(),
#endif
        generic_dot_table(),
    };
    return gather(tables, w, a, out, cap, &DotKernel::weight);
}

int collect_acts(Type act, Arith a, const ActKernel** out, int cap) noexcept {
    const ActTable tables[] = {
#ifdef STRATA_QUANT_X86_TIERS
        avx512_act_table(), avx2_act_table(), avx_act_table(),
#endif
#ifdef STRATA_QUANT_ARM_TIERS
        neon_act_table(),
#endif
        generic_act_table(),
    };
    return gather(tables, act, a, out, cap, &ActKernel::act);
}

const DotKernel* select_dot_for_arith(Type w, Arith a, Isa max_isa) noexcept {
    const DotKernel* v[kMaxK];
    const int n = collect_dots(w, a, v, kMaxK);
    for (int i = 0; i < n; ++i) {
        if (v[i] != nullptr && v[i]->fn != nullptr && isa_runnable(v[i]->isa, max_isa)) {
            return v[i];
        }
    }
    return nullptr;
}

const ActKernel* select_act_for_arith(Type act, Arith a, Isa max_isa) noexcept {
    const ActKernel* v[kMaxK];
    const int n = collect_acts(act, a, v, kMaxK);
    for (int i = 0; i < n; ++i) {
        if (v[i] != nullptr && v[i]->fn != nullptr && isa_runnable(v[i]->isa, max_isa)) {
            return v[i];
        }
    }
    return nullptr;
}

}  // namespace

int dot_kernels(Type w, Arith a, const DotKernel** out, int cap) noexcept { return collect_dots(w, a, out, cap); }

const DotKernel* dot_kernel(Type w, Arith a, Isa max_isa) noexcept {
    if (const DotKernel* k = select_dot_for_arith(w, a, max_isa)) return k;
    // Opt-in safe fallback ladder: if the requested SIMD arithmetic contract has no runnable
    // kernel at or below `max_isa`, gracefully fall back to Generic scalar reference.
    if (safe_fallback_enabled() && a != Arith::Generic) {
        return select_dot_for_arith(w, Arith::Generic, max_isa);
    }
    return nullptr;
}

const DotKernel* dot_kernel(Type w, Arith a) noexcept { return dot_kernel(w, a, best_isa()); }

const DotX4Kernel* dot_x4_kernel(Type w, Arith a, Isa max_isa) noexcept {
    if (dot_x4_disabled()) return nullptr;
#ifdef STRATA_QUANT_X86_TIERS
    const DotX4Table tables[] = {avx512_dot_x4_table(), avx2_dot_x4_table()};
    const DotX4Kernel* best = nullptr;
    for (const DotX4Table& tb : tables) {
        if (tb.v == nullptr || tb.n <= 0) continue;
        for (int i = 0; i < tb.n; ++i) {
            const DotX4Kernel& k = tb.v[i];
            if (k.fn == nullptr) continue;
            if (k.weight == w && k.arith == a && isa_runnable(k.isa, max_isa)) {
                if (!best || (int) k.isa > (int) best->isa) best = &k;
            }
        }
    }
    return best;
#else
    (void) w;
    (void) a;
    (void) max_isa;
    return nullptr;
#endif
}

const DotX4Kernel* dot_x4_kernel(Type w, Arith a) noexcept { return dot_x4_kernel(w, a, best_isa()); }

const ActKernel* act_kernel(Type act, Arith a, Isa max_isa) noexcept {
    if (const ActKernel* k = select_act_for_arith(act, a, max_isa)) return k;
    if (safe_fallback_enabled() && a != Arith::Generic) {
        return select_act_for_arith(act, Arith::Generic, max_isa);
    }
    return nullptr;
}

const ActKernel* act_kernel(Type act, Arith a) noexcept { return act_kernel(act, a, best_isa()); }

}  // namespace strata::quant
