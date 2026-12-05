#pragma once

// Opt-in Gated DeltaNet Q/K -> V head pairing macro for Qwen4-35B-A3B HF repeat_interleave order.
// Default OFF (unmodified modulo pairing: head % h_k) unless compiled with -DSTRATA_GDN_PAIR_GROUPED.
// Ported from Niko1221/Strata commit a20c3b9738.

#if defined(STRATA_GDN_PAIR_GROUPED)
#define STRATA_GDN_QH(head, h_k, h_v) ((head) / ((h_v) / (h_k)))
#else
#define STRATA_GDN_QH(head, h_k, h_v) ((head) % (h_k))
#endif
