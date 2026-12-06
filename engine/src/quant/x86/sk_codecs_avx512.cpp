// src/quant/x86/sk_codecs_avx512.cpp - sk_codecs.cpp as the AVX-512 tier (strata::quant::sk::avx512), compiled with -mavx512f -mavx512bw -mavx512vl
// -mavx512dq -mavx512vnni (+ avx2, fma, f16c; MSVC /arch:AVX512, clang-cl also /clang:-mavx512vnni).  Called only after caps().avx512 && caps().avx512_vnni.
#if defined(_MSC_VER) && !defined(__clang__) && defined(__AVX512VL__) && !defined(__AVX512VNNI__)
#define __AVX512VNNI__ 1
#endif

#if !defined(_MSC_VER) && (!defined(__AVX512F__) || !defined(__AVX512BW__) || !defined(__AVX512VL__) || !defined(__AVX512VNNI__))
#error "sk_codecs_avx512.cpp needs AVX-512 F, BW, VL, and VNNI"
#endif

// GCC <= 12 <avx512fintrin.h> implements _mm512_undefined_* as `__Y = __Y`, triggering -W(maybe-)uninitialized under -Werror.
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wuninitialized"
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

#define STRATA_SK_TIER_AVX512 1
#define STRATA_SK_TIER_NS avx512
#include "../sk_codecs.cpp"

#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ <= 12)
#pragma GCC diagnostic pop
#endif
