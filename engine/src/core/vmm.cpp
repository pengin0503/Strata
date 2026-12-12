#include "strata/core/vmm.hpp"

#include <atomic>
#include <limits>

#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#endif

#if defined(STRATA_USE_HIP) && defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
namespace strata::core {
namespace {
struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
};

std::atomic<uint64_t> g_vmm_live_bytes{0};

bool vmm_env_disabled() {
    const char* off = std::getenv("STRATA_HIP_VMM");
    return off != nullptr && off[0] == '0';
}

uint64_t vmm_opt_in_max_bytes() {
    const char* cap_env = std::getenv("STRATA_VMM_MAX_MIB");
    if (cap_env == nullptr || cap_env[0] == '\0') return 0;
    char* endp = nullptr;
    const unsigned long long mib = std::strtoull(cap_env, &endp, 10);
    if (endp != cap_env && mib > 0 && mib <= ((std::numeric_limits<uint64_t>::max)() >> 20)) {
        return (uint64_t) mib << 20;
    }
    return 0;
}

void fail(const char* what, hipError_t e) {
    static std::atomic<int> n{0};
    if (n.fetch_add(1, std::memory_order_relaxed) < 8) {
        std::fprintf(stderr, "strata: HIP virtual memory: %s failed: %s\n", what, hipGetErrorString(e));
    }
    (void) hipGetLastError();
}

hipMemAllocationProp alloc_prop(int dev) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.requestedHandleType = hipMemHandleTypeNone;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}

const Api& api() {
    static Api& a = *new Api;   // never destroyed: the K/V pools and the cache release their chunks from static destructors
    static std::once_flag once;
    std::call_once(once, [] {
        if (hipGetDevice(&a.dev) != hipSuccess) { (void) hipGetLastError(); return; }
        int vmm = 0;
        if (hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, a.dev) != hipSuccess || !vmm) {
            (void) hipGetLastError();
            return;
        }
        const hipMemAllocationProp prop = alloc_prop(a.dev);
        size_t g = 0;
        if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityRecommended) != hipSuccess || g == 0) {
            (void) hipGetLastError();
            if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || g == 0) {
                (void) hipGetLastError();
                return;
            }
        }
        // Align chunk granularity to at least 2 MiB for gfx1101 huge-page TLB efficiency (multiple of reported granularity).
        const uint64_t want = 2ull << 20;
        a.gran = g >= want ? g : (want + g - 1) / g * g;
        a.ok = true;
    });
    return a;
}

void release_live_bytes(uint64_t gran) {
    uint64_t cur = g_vmm_live_bytes.load(std::memory_order_relaxed);
    while (cur >= gran && !g_vmm_live_bytes.compare_exchange_weak(cur, cur - gran, std::memory_order_relaxed)) {
    }
}
}  // namespace

bool vmm_available() { return !vmm_env_disabled() && api().ok; }
uint64_t vmm_granularity() { return (!vmm_env_disabled() && api().ok) ? api().gran : 0; }

VmmChunk vmm_chunk_new() {
    if (vmm_env_disabled()) return 0;
    const Api& a = api();
    if (!a.ok || a.gran == 0) return 0;
    const uint64_t max_bytes = vmm_opt_in_max_bytes();
    if (max_bytes > 0) {
        uint64_t cur = g_vmm_live_bytes.load(std::memory_order_relaxed);
        for (;;) {
            if (cur > max_bytes || a.gran > max_bytes - cur) {
                return 0;  // Clean OOM guardrail: refuse allocation past opt-in VMM ceiling
            }
            if (g_vmm_live_bytes.compare_exchange_weak(cur, cur + a.gran, std::memory_order_relaxed)) break;
        }
    } else {
        g_vmm_live_bytes.fetch_add(a.gran, std::memory_order_relaxed);
    }
    const hipMemAllocationProp prop = alloc_prop(a.dev);
    hipMemGenericAllocationHandle_t h = nullptr;
    if (const hipError_t e = hipMemCreate(&h, (size_t) a.gran, &prop, 0); e != hipSuccess || h == nullptr) {
        release_live_bytes(a.gran);
        fail("hipMemCreate", e != hipSuccess ? e : hipErrorMemoryAllocation);
        return 0;
    }
    return (VmmChunk) (uintptr_t) h;
}

void vmm_chunk_free(VmmChunk h) {
    const Api& a = api();
    if (h != 0 && a.ok) {
        const hipError_t e = hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
        if (e != hipSuccess) fail("hipMemRelease", e);
        release_live_bytes(a.gran);
    }
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    if (vmm_env_disabled()) return false;
    const Api& a = api();
    if (!a.ok || a.gran == 0 || bytes == 0) return false;
    // Overflow-safe ceiling chunk count and total byte size check.
    const uint64_t n = bytes / a.gran + (bytes % a.gran != 0 ? 1ull : 0ull);
    if (n == 0 || n > (std::numeric_limits<size_t>::max)() / a.gran) return false;
    const size_t total_bytes = (size_t) (n * a.gran);
    void* p = nullptr;
    // Request 2 MiB (granularity) VA alignment on gfx1101 for optimal huge-page TLB coalescing.
    if (const hipError_t e = hipMemAddressReserve(&p, total_bytes, (size_t) a.gran, nullptr, 0); e != hipSuccess || p == nullptr) {
        fail("hipMemAddressReserve", e != hipSuccess ? e : hipErrorMemoryAllocation);
        return false;
    }
    try {
        h_.assign((size_t) n, 0);
    } catch (...) {
        (void) hipMemAddressFree(p, total_bytes);
        (void) hipGetLastError();
        h_.clear();
        return false;
    }
    base_ = (unsigned long long) (uintptr_t) p;
    return true;
}

void VmmRange::release() {
    if (base_ == 0) {
        h_.clear();
        return;
    }
    const Api& a = api();
    if (a.ok && a.gran > 0) {
        for (size_t i = 0; i < h_.size(); ++i) {
            const VmmChunk h = h_[i];
            if (h == 0) continue;
            const hipError_t e = hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran);
            if (e != hipSuccess) fail("hipMemUnmap", e);
            h_[i] = 0;
            vmm_chunk_free(h);
        }
        if (!h_.empty()) {
            const hipError_t e = hipMemAddressFree((void*) (uintptr_t) base_, (size_t) ((uint64_t) h_.size() * a.gran));
            if (e != hipSuccess) fail("hipMemAddressFree", e);
        }
    }
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    if (!a.ok || base_ == 0 || h == 0 || i < 0 || i >= chunks() || h_[(size_t) i] != 0) return false;
    if (const hipError_t e = hipMemMap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0,
                                      (hipMemGenericAllocationHandle_t) (uintptr_t) h, 0);
        e != hipSuccess) {
        fail("hipMemMap", e);
        return false;
    }
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    if (!a.ok || base_ == 0 || lo < 0 || hi > chunks()) return false;
    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = a.dev;
    d.flags = hipMemAccessFlagsProtReadWrite;
    const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) lo * a.gran), (size_t) ((uint64_t) (hi - lo) * a.gran),
                                         &d, 1);
    const bool ok = e == hipSuccess;
    if (!ok) fail("hipMemSetAccess", e);
    return ok;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    if (lo < 0 || hi > chunks()) return false;
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i) || base_ == 0) return 0;
    const Api& a = api();
    if (!a.ok || a.gran == 0) return 0;
    const VmmChunk h = h_[(size_t) i];
    if (const hipError_t e = hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran);
        e != hipSuccess) {
        fail("hipMemUnmap", e);
        return 0;
    }
    h_[(size_t) i] = 0;
    return h;
}
}  // namespace strata::core
#else
namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {
    base_ = 0;
    h_.clear();
}
int64_t VmmRange::mapped_count() const { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::set_access(int64_t, int64_t) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
VmmChunk VmmRange::unmap(int64_t) { return 0; }
}  // namespace strata::core
#endif
