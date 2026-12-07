---
trigger: glob
globs:
  - "engine/**/*.cu"
  - "engine/**/*.cuh"
  - "engine/**/*.hpp"
  - "engine/**/*.cpp"
---

# RX 7800 XT (`gfx1101`) C++ / HIP Kernel Notes

Apply these lightweight checks when editing `engine/` code:

- **Default-OFF opt-in:** Gate new experimental kernels or fast paths behind an env var (default OFF) so the baseline stays bit-identical (`ΔKLD = 0`) until measured faster on real hardware.
- **Split decode vs. prefill when needed:** LDS-staged MoE kernels that win in decode/verify (`cap_entries <= 64`, e.g., `STRATA_EXP_MODE_DEC=7`) can regress long prefill (`p16k`). Gate by token/batch regime rather than forcing globally.
- **Watch VGPR pressure & WGP barriers:**
  - Keep WGP-safe `hip_lds_barrier()` (verified zero measurable overhead vs `__syncthreads()`).
  - Avoid wide per-thread register arrays that tank occupancy (e.g., `lm_head_lora_proj_b_kernel MAX_T=8` regressed `+0.4 ms/round`) and watch for AMDGPU flat-scratch spills.
- **Win11 Clang HIP + MSVC STL pitfall:** Avoid MSVC `<utility>` / Clang HIP mangled-name collisions (such as `std::min<int64_t>` inside `.cu` device/host code; use simple ternary or explicit helpers when needed).
- **Preserve boundaries:** Leave `ink_*` / `inkling2` files untouched unless asked, and keep `engine/src/split/` multi-GPU paths intact.
