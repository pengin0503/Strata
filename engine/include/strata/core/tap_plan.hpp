#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace strata::core::tap_plan {

enum class Style : int {
    Output = 0,      // Mean of hc streams after layer r's FFN write (Flash-Next default)
    BlockInput = 1,  // Mixed hidden state entering layer (r + 1)'s attention/GDN half (Qwen4 DFlash2)
};

inline bool parse_style(std::string_view s, Style& out) {
    if (s == "output") {
        out = Style::Output;
        return true;
    }
    if (s == "block-input" || s == "block_input") {
        out = Style::BlockInput;
        return true;
    }
    return false;
}

inline const char* style_name(Style s) {
    return s == Style::BlockInput ? "block-input" : "output";
}

inline int layer_of(int requested, Style s) {
    return s == Style::BlockInput ? (requested + 1) : requested;
}

inline bool valid_requested(int requested, Style s, int n_layers) {
    const int l = layer_of(requested, s);
    if (l < 0 || l >= n_layers) return false;
    if (s == Style::Output && l >= n_layers - 1) return false;
    return true;
}

// Returns the local execution layer indices owned by stage [lb, le) (le < 0 means unbounded).
inline std::vector<int> stage_layers(const std::vector<int>& requested, Style s, int lb, int le, int n_layers) {
    std::vector<int> out;
    out.reserve(requested.size());
    for (int r : requested) {
        if (!valid_requested(r, s, n_layers)) continue;
        const int l = layer_of(r, s);
        if (l >= lb && (le < 0 || l < le)) out.push_back(l);
    }
    return out;
}

// Offset into the concatenated tap vector for stage [lb, le).
inline size_t slot0(const std::vector<int>& requested, Style s, int lb, int n_layers) {
    size_t n = 0;
    for (int r : requested) {
        if (!valid_requested(r, s, n_layers)) continue;
        if (layer_of(r, s) < lb) ++n;
    }
    return n;
}

inline size_t total(const std::vector<int>& requested, Style s, int n_layers) {
    size_t n = 0;
    for (int r : requested) {
        if (valid_requested(r, s, n_layers)) ++n;
    }
    return n;
}

}  // namespace strata::core::tap_plan
