// src/kernels/cuda/qsa_select_two_pass.cuh - HIP-exclusive stubs for two-pass QSA block scoring.
// Included by qsa_select.cu inside namespace strata::kernels.
#pragma once

// RX 7800 XT (gfx1101 / ROCm 10.2 / HIP): the two-pass TF32 scorer is not used on HIP;
// preserve all public API signatures and STRATA_SELECT_TWO_PASS diagnostic reporting.
bool qsa_two_pass_on() {
    static two_pass::RequestStatus status(std::getenv("STRATA_SELECT_TWO_PASS"));
    return status.on("HIP");
}
bool qsa_two_pass_check_on() { return false; }
int64_t qsa_two_pass_min_blocks() { return two_pass::kMinBlocksDefault; }
uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks) { return two_pass::layout(nq_cap, max_blocks).total; }
bool qsa_two_pass_keys(const float*, int64_t, int64_t, int64_t, void*, uint64_t, void*) { return false; }
bool qsa_block_scores_two_pass(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, int64_t,
                               const QsaShapes&, float*, void*, uint64_t, void*, int64_t) { return false; }
void qsa_two_pass_check(const float*, const int32_t*, const float*, const int32_t*, const int32_t*, int64_t, int64_t,
                        int64_t, int64_t, void*, void*) {}
bool qsa_two_pass_stats(unsigned long long*, bool, void*) { return false; }
