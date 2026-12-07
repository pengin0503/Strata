// src/q4lite/q4_env.hpp - shared environment-variable parsing helpers for q4lite.
#pragma once

#include <cstdlib>

namespace strata::q4lite {

inline bool env_is_one(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool env_starts_one(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1';
}

inline bool env_default_on(const char* name) {
    const char* v = std::getenv(name);
    return !(v != nullptr && v[0] == '0');
}

inline int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? std::atoi(v) : dflt;
}

inline bool env_set(const char* name) {
    return std::getenv(name) != nullptr;
}

}  // namespace strata::q4lite
