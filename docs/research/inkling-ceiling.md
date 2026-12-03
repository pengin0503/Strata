# Inkling 2 Mini on Strata / RX 7800 XT — decode ceiling and technique combinations

Desk research only. No code, no builds, no GPU runs. Written 2026-12-03.

**Target setup (from prior verified work):** Strata fork (`rx7800xt-opt`, engine 0.1.70),
Inkling 2 Mini, Abiray Unbound v3.1 GSQ-RCO **IQ3_S** pack, **11.64 GB** (MEASURED, pack
file size, prior work), RX 7800 XT (`gfx1101`, 60 CU, 16 GB VRAM, 64 MB Infinity Cache),
32 GB system RAM, Ryzen 7 9700X, Windows 11. Current decode **≈51.6 tok/s** (MEASURED,
pen's machine, prior work; the context length of that bench is not recorded in the
sources used here — this matters, see §1.4). Context 128K, KV is **fp8**, B=1 decode is
already captured as a single HIP graph (static code fact, `strata-fork-work4/INVESTIGATION.md` §0–§1).
Pen's priority: **VRAM/RAM reduction first, tok/s second.**

**Tagging rule used throughout:** every number is **MEASURED** (with source),
**ESTIMATE** (arithmetic from stated assumptions), or **HYPOTHESIS** (untested claim).

---

## 1. Bandwidth-bound ceiling for single-stream (B=1) decode

### 1.1 The hard numbers

| Quantity | Value | Tag / source |
|---|---|---|
| GDDR6 bandwidth, RX 7800 XT | **624 GB/s** | MEASURED (vendor spec: AMD product page, "Memory Bandwidth up to 624 GB/s"; 256-bit, 19.5 Gbps) |
| Infinity Cache | 64 MB, "effective bandwidth up to 2708 GB/s" | MEASURED (vendor spec, AMD product page) — only for cache-resident data |
| Current decode | 51.6 tok/s ⇒ **19.4 ms/token** | MEASURED (pen's machine, prior work) |
| Pack size | 11.64 GB | MEASURED (prior work) |

### 1.2 Model geometry (read from engine source, prior investigation)

All MEASURED from code (`ink_manifest.h`, `ink_gguf_loader.h`, via
`strata-fork-work4/INVESTIGATION.md` §1.2):

- Hidden `D = 2304`, expert intermediate `inter = 1152`
- **24 physical layers, 128 routed experts/layer, top-k = 8 experts/visit**
- **48 visits per token**: 12 prelude/coda visits + a 12-layer core visited **3 times**
  (looped architecture; pass count is GGUF metadata, not data-dependent)
- 40 SWA visits + 8 global visits; KV fp8; vocab `V = 200,058`
- Trunk (attention etc.) runs transcoded to **Q8** on gfx1101 (`trunk_q8=1`)

### 1.3 Active bytes per token — the assumption that decides everything

Decode at B=1 must stream, per token, every weight that participates. Estimates below
assume IQ3_S ≈ **3.06 bit/weight** nominal for expert tensors (ESTIMATE — GGUF IQ3_S
nominal rate; the pack's GSQ-RCO variant may differ slightly per tensor).

**Experts (ESTIMATE):**
- One expert = gate+up+down = 3 × 2304 × 1152 ≈ 7.96 M weights ≈ **3.05 MB** at 3.06 bpw.
  Cross-check: 24 × 128 = 3,072 experts × 3.05 MB ≈ **9.4 GB**, vs 11.64 GB pack —
  the remaining ≈2.3 GB is trunk + embed/unembed + drafter files. Consistent.
- Per token: 48 visits × 8 experts × 3.05 MB ≈ **1.17 GB/token**.
  Note the loop tax: the core's experts are re-streamed on each of the 3 passes
  (different routing, same weights — DRAM sees the bytes again unless they survive in
  the 64 MB Infinity Cache, which 3.05 MB × many experts will not).

**Trunk / attention (ESTIMATE):**
- Per visit ≈ 22–24 M weights (QKV/R/G ≈ 14 M, O-proj ≈ 7 M, router + loop controllers
  ≈ 1–2 M) at Q8 ≈ 1 B/weight ≈ **23 MB/visit** → × 48 visits ≈ **1.10 GB/token**.
- Caveat: controller weights (≈85 MB/token of reads, per prior investigation §2.1) and
  other hot trunk slices are largely Infinity-Cache hits, so the *DRAM* share of the
  trunk term is lower than 1.10 GB; the *latency/occupancy* cost is not.

**Unembed (ESTIMATE):** the logits GEMV reads the full vocab matrix every token:
200,058 × 2304 ≈ 461 M weights ≈ **0.17 GB** (at ~3 bpw) to **0.46 GB** (at Q8).
The engine's exact unembed dtype for this pack was not confirmed in this pass.

**KV reads (ESTIMATE, from pool geometry in prior investigation §2.2):**
fp8 K+V per token-position per visit = 8 KV-heads × 128 dim × 2 (K and V) × 1 B = 2 KB.
- SWA visits: window-bounded, ≈0.02 GB/token (small at any context).
- Global visits: 8 visits × context × 2 KB → **0.07 GB @ 4K, 0.54 GB @ 32K, 2.15 GB @ 128K**.

**Total active bytes/token (ESTIMATE):**

| Context | Experts | Trunk | Unembed | KV | **Total** | Ceiling @ 624 GB/s, 100% eff. | Ceiling @ 75% eff. |
|---|---|---|---|---|---|---|---|
| ~4K | 1.17 | 1.10 | 0.17–0.46 | 0.09 | **≈2.5–2.9 GB** | **215–250 tok/s** | 160–185 tok/s |
| 32K | 1.17 | 1.10 | 0.17–0.46 | 0.56 | **≈3.0–3.4 GB** | **185–210 tok/s** | 140–155 tok/s |
| 128K | 1.17 | 1.10 | 0.17–0.46 | 2.17 | **≈4.6–5.0 GB** | **125–135 tok/s** | 95–100 tok/s |

Efficiency note: 100% of peak GDDR6 bandwidth is never sustained by small GEMV kernels;
75% is already generous for this access pattern (ESTIMATE, standard roofline practice).

### 1.4 Where 51.6 tok/s sits against the ceiling

- At ~4K context, 51.6 tok/s × ≈2.7 GB/token ≈ **139 GB/s effective ≈ 22% of peak**
  (ESTIMATE). The gap is therefore **not** DRAM bandwidth: it is latency, occupancy and
  kernel efficiency across ≈1,060 small launches/token (static count, prior
  investigation §1.2) — even inside one graph, each node is a tiny GEMV on a 60-CU card.
- **Absolute physical bound:** even if everything except the irreducible expert +
  unembed stream (≈1.4 GB/token, ESTIMATE) were free and bandwidth were perfect,
  decode could not exceed ≈**440 tok/s** at short context. **A 100× decode
  (5,160 tok/s) is physically impossible on this GPU** — it would need ≈19 TB/s.
  100×-class gains exist only on other axes (cached-prefix TTFT, §2.2).
- Realistic combined headroom for single-stream decode: **≈2–4×** (ESTIMATE), i.e.
  roughly **100–200 tok/s** at short context, less at 128K. Anyone quoting more for
  B=1 on this card is double-counting (§3).

### 1.5 Prefill, for reference

Makdok's RDNA3 llama.cpp port: **≈3,000 tok/s prefill and ≈110 tok/s decode with
DSpark on an RX 7900 XTX** (MEASURED, third-party report, prior work; Q4_K_M, different
engine and model build). Scaling by compute (60 vs 96 CU) and bandwidth (624 vs
960 GB/s), a 7800 XT prefill in the **≈1,500–2,000 tok/s** range is an ESTIMATE for a
well-tuned GEMM path — prefill is compute/GEMM-bound, a different bottleneck from decode.

---

## 2. Technique by technique

### 2.1 Speculative decoding — MTP / DSpark / EAGLE class

**Status on this stack (static facts, prior work):** the engine already contains DSpark
draft graphs (one exec per draft length 1–7), DFlash 2 draft graphs, beam/tree verify,
`turbo_tail_skip` and `pass0_prune`. The Abiray pack ships a drafter file,
`dspark-Inkling-2-Mini-Q8_0.gguf` (MEASURED, pack file list in the recommendation doc).
So this is an **enable-and-measure** item, not a build item. Whether the 51.6 tok/s
baseline already includes DSpark is **not recorded** — if it does, the remaining gain
from this row is near zero and the ranking in §4 changes.

**Evidence (all MEASURED, other systems):**
- DSpark on DeepSeek-V4-Flash, llama.cpp, 1× B200, greedy: **1.91×** at draft depth 3,
  acceptance 0.764; 1.68× at depth 2 (HF drafter repo bench).
- DSpark on AMD Strix Halo (llama.cpp, mixed tasks): **1.39× overall** (best depth 3);
  per-category 1.14× (prose) to 1.96× (repetitive) — acceptance is workload-dependent.
- DSpark on Apple M5 Max (MLX, depth 2): **+17%** only, 2.6 tokens/verify, 85% acceptance.
- DeepSeek-V3 MTP (trained-in head): 85–90% second-token acceptance, **≈1.8×** TPS
  (DeepSeek-V3 technical report, arXiv:2412.19437).
- EAGLE-3: up to **6.5×**, τ up to 7.5 (arXiv:2503.01840) — on H100-class hardware,
  dense LLaMA targets, a drafter *trained on the target*. Treat as an upper-bound class
  reference, **not** a forecast for this MoE on gfx1101.

**Expected gain here (ESTIMATE): 1.3–1.9× decode** if DSpark is not already active,
centred ≈1.5×. Japanese prose is the risk case: acceptance on the Strix Halo bench was
lowest for prose/translation (1.14–1.22×), and there is no published acceptance data for
this drafter on Japanese (HYPOTHESIS: expect the low end for Japanese chat, the high end
for code/structured output).
**Why it can beat the §1 ceiling logic:** a verify pass streams the weights once for
W positions; accepted tokens per pass τ divides the per-token byte cost. It does not
raise bandwidth; it amortises it. The §1 ceiling for *verified* decoding rises by
roughly τ, minus draft cost and the extra KV/attention work per position.
**VRAM/RAM cost:** drafter weights resident (Q8_0 DSpark file; size not confirmed in
this pass — ESTIMATE a few hundred MB to ~1 GB class) + verify-window KV/scratch.
This **works against** pen's VRAM-reduction priority.
**Risk:** acceptance collapse on Japanese/thinking traces (gain → ~1.0×, draft cost can
make it net-negative); verify path changes summation order (GUT/GDN-style non-bitwise
behaviour is already documented in this engine family) — needs the existing
`--kld-eval` gate, not hash identity.

### 2.2 Persistent prefix KV cache (disk/RAM-backed, cross-session)

**What it is:** serialise the fp8 paged KV for a fixed prefix (system prompt, persona,
long reference doc) once; on later sessions, load it instead of prefilling.
Strata's KV pools are per-session today (static fact, prior investigation §2.2), so this
is new plumbing: page-table + pool serialisation, keyed by prefix token hash + model +
KV dtype (fail-closed on any mismatch — the same discipline as a build cache).

**Evidence (MEASURED, other systems):** SGLang RadixAttention reports prefix hit rates
of 50–99% across workloads, ≈1.7× lower TTFT in production Chatbot Arena serving, and
up to 6.4× throughput on structured multi-call workloads (SGLang paper, arXiv:2312.07104
and summaries). A small independent replication measured a cached 2,048-token prefix
cutting TTFT from 2,102 ms to 153 ms (**13.8×**, Qwen2.5-1.5B on a laptop GPU) with
identical first-token logits.

**Expected gain here:** **zero decode gain** — this attacks TTFT/prefill only. On the
prefill segment the gain is `prompt / (prompt − cached_prefix)`: a fully cached 32K
context makes that segment's cost ≈ the KV load time (2.0 GiB from NVMe ≈ well under a
second, ESTIMATE) versus ≈16–21 s of prefill at the §1.5 rates — i.e. **10–100× on the
TTFT segment is arithmetic, not hype (HYPOTHESIS until the load path is measured)**.
End-to-end session gain depends entirely on how much of pen's usage reuses a fixed long
prefix (HYPOTHESIS: high for a fixed persona/system prompt + reference docs, near zero
for fresh short chats).
**VRAM/RAM cost:** ≈**2.0 GiB per cached 128K prefix** (fp8 pool size, prior
investigation) held on disk; if staged in system RAM for instant load, the same again
in RAM. Costs RAM/disk, saves time — neutral-to-negative for pen's memory priority,
strongly positive for repeated-long-context use.
**Risk:** stale-prefix correctness (must key on exact token ids + weights version);
fp8 pool layout is engine-internal and version-fragile; WDDM/VRAM residency interplay on
load. No quality risk if the hash gate is exact — a hit reproduces the same KV bits that
prefill would have produced (modulo prefill nondeterminism, which the KLD harness can
check).

### 2.3 KV-cache quantization below fp8

Current state: KV is already **fp8** (≈2.09 GiB at 128K: 8 global visits dominate,
ESTIMATE from §1.3 geometry; prior investigation measured ≈2.0 GiB + ≈89 MB SWA).
Going below fp8 means ≈4-bit (KIVI-style asymmetric) or ≈3.5-bit (TurboQuant-style
rotation + residual).

**Evidence (MEASURED, papers):**
- TurboQuant (Google, arXiv:2504.19874, ICLR 2026): KV to 3.5 bit/value with reported
  quality neutrality on LongBench/NIAH/RULER (LongBench avg 50.06 = full-cache 50.06 on
  Llama-3.1-8B); ≥6× KV memory vs BF16; up to 8× attention-logit speed on H100 vs FP32
  keys. At 2.5 bit, marginal degradation (49.44).
- KIVI (arXiv:2402.02750, ICML 2024): 2-bit KV, near-lossless on Llama/Falcon/Mistral;
  2.6× lower *peak* memory; throughput gains (2.35–3.47×) come mostly from enabling
  larger batches — **not applicable at B=1** except through the KV-read term.

**Expected gain here (ESTIMATE):**
- VRAM: fp8 → 3.5-bit cuts KV ≈2.29×: 128K pool ≈2.09 GiB → ≈0.91 GiB, **saving
  ≈1.1–1.2 GiB VRAM** — the only technique in this report that directly serves pen's
  #1 priority. Alternatively the same VRAM buys ≈2.3× context (≈290K) — not recommended
  without quality data.
- Decode speed: only the KV-read term shrinks. At 128K: total active bytes
  ≈4.8 → ≈3.7 GB/token ⇒ **≈1.15–1.30× decode**. At 32K: ≈1.05×. At 4K: ≈1.00–1.02×
  (noise). Anyone quoting KIVI's 2–3× for this setup is importing a batch-serving
  number into a B=1 problem — fake (§3).
**VRAM/RAM cost:** negative cost (saves VRAM); small extra compute for
dequant/rotation in the attention kernel.
**Risk — the highest quality risk in this report:** Inkling's KV mode is
**training-determined** (prior work: loop count and KV-cache mode are set by training,
not free parameters), the model mixes SWA + global + ShortConv state, and neither
TurboQuant nor KIVI was evaluated on anything like it. fp8 may be load-bearing.
Gate: `--kld-eval` against an fp8 `--dump-ref` on Japanese + code corpora *before* any
speed claim; scope any trial to the 8 global visits only (they hold ≈96% of KV bytes),
leaving SWA/ShortConv state untouched.

### 2.4 Kernel fusion / graph-scope expansion

**Status (static facts, prior investigation §1, §2.1, §3):** the B=1 step is already
one HIP graph (≈1,063 launches captured); exactly one sync/token (the logits D2H wait)
remains and is algorithmic. What is left outside/inside:

| Item | Size | Tag |
|---|---|---|
| Descriptor uploads (4 × H2D, 16 B total) absorbed into the graph | ≈5–15 µs/token | ESTIMATE (prior inv. §1.5) |
| Full-logits D2H (≈800 KB, V=200,058) → argmax/top-128 path where sampling allows | saves ≈25–45 µs/token | ESTIMATE (prior inv. §1.5) |
| KV-pool pre-sizing (already landed, `c093f0d3`) removes ≈8 graph re-captures per 128K | removes multi-ms hitches, no throughput change | MEASURED as code change (prior work); hitch size ESTIMATE |
| A2 loop-controller fusion (4 kernels → 1 persistent or → 2), bit-exact design exists | **0.15–0.4 ms/token** (Design A) / 0.05–0.15 ms (Design B) | ESTIMATE (prior inv. §2.1, with weight-read floor ≈85 MB/token that fusion cannot remove) |

**Expected gain (ESTIMATE): ≈1.01–1.03× decode total** at 19.4 ms/token — *if* the
graph is actually hit on pen's PC. If the PC check (prior inv. §1.7) shows the graph is
**not** hit (e.g. a layer is host-offloaded, which also disables the graph), fixing
residency is worth **1–3 ms/token ≈ 1.05–1.18×** (ESTIMATE) and jumps this row to near
the top. That check is free and comes first (§4).
**VRAM/RAM cost:** ≈zero (pre-sizing trades a little VRAM headroom for stability).
**Risk:** low for the seam items (bit-exact by construction, hash-gated); Design A's
60-block software barrier has a residency/deadlock question under Windows WDDM
(unconfirmed, prior inv. §2.1) — Design B is the safe fallback.

### 2.5 Prefill hipBLASLt table for gfx1101

**Status:** no gfx1101 hipBLASLt tuning table ships in the Sync engine tree and the
upstream docs say the same for this arch (MEASURED as file absence, sync investigation
§3.4); prompt GEMMs therefore run plain hipBLAS. (The Inkling tree's table situation
was not separately re-verified in this pass — HYPOTHESIS: same gap.)

**Evidence (MEASURED, other cards, same engine family):**
- gfx1103 (Radeon 780M iGPU) community calibration: table alone took 4K-prompt
  processing **90 → 187 tok/s (2.08×)**; with exact switches + WMMA opt-ins, 277 tok/s;
  per-GEMM geometric mean 4.95× over 143 shapes (single machine, interleaved A/B).
- Counter-evidence: a rocBLAS table for gfx1030 in the same engine family measured
  **+1.3% prefill (within noise)** on an RX 6900 XT. The gain is arch- and
  shape-dependent; both data points are real.

**Expected gain here (ESTIMATE): prefill 1.2–2.0×, decode ≈1.00×.** Decode GEMVs are
not hipBLASLt's problem. Combined with §1.5, tuned prefill ≈1,500–2,000 tok/s class
becomes plausible, which is also what makes §2.2's "uncached" baseline honest.
**VRAM/RAM cost:** ≈zero (a text table + the existing 32 MiB GEMM workspace).
**Risk:** low — a wrong/stale table falls back per-shape; the table is keyed to the
exact hipBLASLt version, so a ROCm update silently disables it (documented behaviour).
Summation order changes with tuned solutions, so greedy outputs can differ in rare
suffixes (observed in the gfx1103 report) — parity is KLD-class, not hash-class.

### 2.6 Summary table

| Technique | Decode gain (EST.) | Prefill/TTFT gain | VRAM/RAM | Evidence strength | Main risk |
|---|---|---|---|---|---|
| Speculative (DSpark) | **1.3–1.9×** | ≈1.0× (draft adds prompt cost) | **+** drafter resident | Strong class evidence; none on this model/Japanese | Acceptance on Japanese |
| Persistent prefix KV | 1.00× | **10–100× on cached segment** (HYP.) | +2.0 GiB disk/RAM per prefix | Strong (RadixAttention) | Stale/layout fragility |
| KV quant < fp8 | 1.0–1.3× (ctx-dependent) | ≈1.0× | **−1.1–1.2 GiB VRAM @128K** | Strong on other models | Quality on this arch — KLD gate |
| Fusion / graph seams | 1.01–1.03× (1.05–1.18× if graph currently missed) | ≈1.0× | ≈0 | Static code facts | Low (Design A barrier) |
| hipBLASLt gfx1101 table | ≈1.00× | **1.2–2.0×** | ≈0 | Mixed: 2.08× (gfx1103) vs +1.3% (gfx1030) | Version-keyed staleness |

---

## 3. Real vs fake multiplication

Gains multiply only when they attack **different terms** of the per-token time.
Per-token time ≈ (weight bytes + KV bytes) / achieved bandwidth + latency/occupancy
losses. Anything that shrinks the same term twice is additive at best, and the §1
ceiling clamps the product regardless.

**Real (independent bottlenecks):**
- **Speculative × KV-quant:** spec divides the *weight* term by τ; KV-quant shrinks the
  *KV* term (which spec actually *grows* per pass, since a verify pass attends from W
  positions). Mostly independent; product is meaningful, then clamped by the ceiling
  computed with the new byte totals.
- **Speculative × fusion:** fusion removes fixed per-pass overhead; spec reduces the
  number of passes. Real but the fusion term is tiny (§2.4) — the product is ≈ the
  spec gain × 1.02, not a headline.
- **KV-quant × prefix cache (on memory):** a persistent prefix stored at 3.5-bit costs
  ≈0.9 GiB instead of 2.0 GiB. Real synergy — on the *storage* axis, not on speed.

**Fake (same bottleneck counted twice, or wrong axis):**
- **Kernel-efficiency × speculative, quoted naively:** "fix the 22% bandwidth
  utilisation (→4×) *and* add spec (→1.9×) = 7.6×" is fake. Spec's published gains were
  measured on engines whose per-pass cost already includes their inefficiency; as
  per-pass efficiency rises toward the bandwidth ceiling, the *absolute* tok/s from
  both combined is clamped by §1 (≈160–250 tok/s short-ctx, ≈100–135 at 128K).
  The honest combined forecast is **≈2–4× total decode** (ESTIMATE), not the product
  of the two headline numbers.
- **KIVI/TurboQuant throughput numbers (2.35–8×) × anything at B=1:** those gains are
  batch-size effects on serving stacks. At B=1 only the KV-byte term applies (§2.3).
- **Prefix cache × decode techniques:** disjoint phases. A 13.8× TTFT and a 1.5× decode
  do not multiply into a 20× session unless the session is TTFT-dominated; quote them
  per-phase.
- **hipBLASLt × decode techniques:** prefill-only × decode-only. Same rule.
- **EAGLE-3's 6.5× as a forecast:** measured against *vanilla* decoding on H100 with a
  trained drafter. Strata's baseline is already graph-captured and fused; the
  transferable planning number is the DSpark-on-AMD range (1.39–1.91×, MEASURED).

**Worked honest stack (ESTIMATE, short context, DSpark currently OFF):**
51.6 → ×1.5 (DSpark) → ×1.02 (fusion seams) → ×1.01 (KV quant @ short ctx) ≈
**≈79 tok/s (1.53×)**. At 128K the same stack with KV quant at 1.2× gives ≈1.85×.
Reaching the ≈3–4× zone additionally requires closing the kernel-efficiency gap
(achieved bandwidth 139 → 300+ GB/s), which is a kernel programme, not a technique
combination — and is exactly where pen's Phase 1/2 work already sits.

---

## 4. Ranked shortlist — 3 research directions

### #1 — DSpark on this model, this language (expected 1.3–1.9× decode)
Everything already exists: engine draft graphs + the pack's
`dspark-Inkling-2-Mini-Q8_0.gguf`. The open variable is acceptance on pen's real
workload, above all Japanese.
**Cheapest desk/verifiable next step (no GPU):** confirm from the engine docs/source
already in the local tree (a) which env/flags enable the DSpark path for the Inkling
backend, (b) whether the recorded 51.6 tok/s baseline ran with it on or off, and
(c) the drafter file's exact size (VRAM cost). Three file reads settle whether this is
a 1.5× opportunity or already spent. The follow-on PC step (acceptance logging on a
fixed Japanese + code prompt set) is then a configuration run, not a build.

### #2 — KV below fp8, global visits only (expected −1.1–1.2 GiB VRAM @128K; 1.15–1.30× decode @128K)
The only direction that pays pen's first priority (VRAM) *and* gives speed at the
context pen actually runs. Scoped to the 8 global visits (≈96% of KV bytes); SWA and
ShortConv state stay fp8.
**Cheapest desk/verifiable next step:** a paper-and-arithmetic pass — (a) extract the
exact pool geometry/dtype plumbing from the local engine source to confirm a second
KV dtype can be plumbed per-visit-class without touching the training-determined
parts, and (b) pre-register the acceptance gate using the existing harness
(`--dump-ref` at fp8, `--kld-eval` thresholds on Japanese + code corpora). If (a)
shows the dtype is global and hard-wired, this direction dies at desk stage for ~zero
cost — which is the point of checking first.

### #3 — gfx1101 hipBLASLt table + prefill audit (expected 1.2–2.0× prefill)
Prefill is the weakest measured link (≈3,000 tok/s was achieved on a bigger card with
a different engine; nothing tuned exists for gfx1101 in this stack), and the fix is a
calibration artefact, not code. It also raises the value of everything else: faster
uncached prefill makes §2.2's cache a choice rather than a necessity.
**Cheapest desk/verifiable next step:** enumerate the actual prefill GEMM shapes from
the model geometry already in hand (D=2304, inter=1152, V=200,058, chunk sizes from
the loader) and check them against the case list used by the gfx1103 calibration
(144 cases, T=64..16384) to confirm the tuning run, when it happens on the PC, covers
Inkling's shapes — plus confirm which BLAS library/version the Windows engine build
actually links (the gfx1030 lesson: a version-mismatched table is silently ignored).

**Explicitly not shortlisted:** persistent prefix KV (§2.2) — potentially the largest
*session-level* win, but it is gated on a usage question only pen can answer (how much
of real use reuses one fixed long prefix?) and it spends RAM, pen's scarce resource.
It should be decided by that answer, not by more desk research.

---

## Sources

- Prior local investigations (static code facts, geometry, graph/KV analysis):
  `~/workspace/strata-fork-work4/INVESTIGATION.md`;
  `~/workspace/sync-strata-investigation/INVESTIGATION.md` (§3.4 hipBLASLt gap, §6 memory arithmetic).
- AMD Radeon RX 7800 XT product page (bandwidth 624 GB/s, Infinity Cache 64 MB /
  effective 2708 GB/s): https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7800-xt.html
- DSpark measured benches: https://huggingface.co/Krhuz/DeepSeek-V4-Flash-0731-GGUF/blob/main/dspark/README.md (B200, 1.91× @ depth 3);
  https://huggingface.co/Lynxpda/DeepSeek-V4-Flash-0731-DSpark-Drafter-Q2_K_S-GGUF (Strix Halo, 1.39× overall);
  https://huggingface.co/mbrown-uno/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-MLX (M5 Max, +17% @ depth 2).
- DeepSeek-V3 technical report (MTP 85–90% acceptance, ≈1.8×): arXiv:2412.19437.
- EAGLE-3 (up to 6.5×, H100/dense targets): https://arxiv.org/html/2503.01840v2
- TurboQuant (3.5-bit KV, quality-neutral in paper, ≥6× KV vs BF16): arXiv:2504.19874.
- KIVI (2-bit KV, 2.6× peak memory, batch-driven throughput): https://arxiv.org/abs/2402.02750
- SGLang / RadixAttention (hit rates 50–99%, TTFT ≈1.7× production, up to 6.4×
  structured workloads): arXiv:2312.07104; replication notes at
  https://residual-stream.lvtan71.workers.dev/posts/sglang-radixattention-explained/
- hipBLASLt table evidence: gfx1103 community report (prompt 90 → 187 tok/s, table
  alone): https://git.shitpost.work/shitpost.work/GLM-PolyStrata/src/commit/7ec0290cc3f241ef4a96e7577ed13611a848ee40/bench/results/2026-10-12-community-gfx1103/README.md
  Counter-evidence (rocBLAS table, +1.3% on gfx1030): https://www.stratat.com/en/pulls/5910

TASK_DONE
