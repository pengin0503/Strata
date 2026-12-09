# lxe/inference-optimization 抽出 — gfx1101系 & Strata由来テクニック

- 抽出日: 2026-12-10 / 抽出元: https://github.com/lxe/inference-optimization (CC0, 全799件) 
- 抽出条件: (A) hardware に gfx11/gfx12 系（gfx1100/1103/1151, gfx1200/1201, RX 7900/9070, R9700, 780M, Strix Halo 等。gfx942/gfx950 の Instinct 専用は除外）または (B) projects に Strata 由来の観測記録を含む、の和集合
- **注意**: カタログに `gfx1101` / RX 7800 XT の明示タグは存在しない。gfx1101 は gfx11 系として括られている。本書の数値は全て他環境の実測であり、採否は `docs/RX7800XT_MEASURED_LEDGER.md` の実機実測が優先する
- 件数: 合計 58 件（両方 21 / Strata由来のみ 34 / gfx系のみ 3）

## 台帳との対応（主要4件）

- `hipblaslt-tuning-override-table` — 台帳の gfx1101 チューニング表不在→自作表で prefill +70% と同じ勝ち筋（カタログ側は MI325X 実測。ROCm リリース毎の再生成が必要）
- `hadamard-q4-and-k8v4-kv-formats` — Strata の K8V4/q4_0 KV そのもの。セル単価 576B vs 1,056B は VRAM 計算の検算に使える
- `rocm-host-memory-reclaim-and-queue-pitfalls` — 台帳の `GPU_MAX_HW_QUEUES` 罠（=1 で prefill −38.1%、=6 ハング）と隣接。userptr 回収ストール等は未確認項目
- `native-mtp-chained-self-speculation` — カタログは 1.6–3× を謳うが台帳の実測では `--spec 4` から逆行。数字は輸入せず手口のみ候補化する

## 抽出一覧

### Multi-token GEMV that reads each weight once for all verify tokens (gfx11/12系 / Strata由来)

- id: `multi-token-gemv-weight-reuse` / category: gemm-gemv / file: [techniques/gemm-gemv/multi-token-gemv-weight-reuse.md](https://github.com/lxe/inference-optimization/blob/main/techniques/gemm-gemv/multi-token-gemv-weight-reuse.md)
- hardware: RTX 3090 (sm_86); RTX 5090 (sm_120); RTX 2080 Ti (sm_75); AMD RDNA4 (gfx12, HIP)
- models: DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next (177B, 512 experts top-10), Qwen4-35B-A3B
- result: [other:strata / opt-in] bitwise identical to the default kernels; RTX 2080 Ti gate/up kernel -11/-20/-22/-23% at T = 1-4, decode +1.1% on a 131K layer split; Q2_0 down 0.78x in the micro-bench but ~10% slower in a 2080 Ti 131K decode, so off for CUDA down (checkout at 2af30ccaa)
- summary: For speculative-verify and draft batches of 2-16 tokens, apply every weight read to all T tokens inside one GEMV (and stage the tokens' activations once per CTA in shared memory, or share them across several rows per warp), instead of looping one-token GEMVs or re-reading activations per row.

### ROCm host-memory and queue pitfalls for offload engines on consumer Radeons (gfx11/12系 / Strata由来)

- id: `rocm-host-memory-reclaim-and-queue-pitfalls` / category: hardware-os / file: [techniques/hardware-os/rocm-host-memory-reclaim-and-queue-pitfalls.md](https://github.com/lxe/inference-optimization/blob/main/techniques/hardware-os/rocm-host-memory-reclaim-and-queue-pitfalls.md)
- hardware: Radeon AI PRO R9700 (gfx1201); RX 9070 XT (gfx1201); RX 6800 (gfx1030); Radeon 780M (gfx1103); Strix Halo (gfx1151); RX 7900 XTX (gfx1100)
- models: Qwen3.8-Flash-Next (GSQ-RCO and Unsloth packs)
- result: [other:strata / default] Queue priming at start: about half of fresh Linux starts had read prompts 10-23% slower (4K 1,980 vs 2,290 tok/s on an R9700), fixed with identical answers (0.2.1); verify timeouts on two R9700 (ROCm 7.2, #750) and an RX 6800 with --mmap-experts (ROCm 7.2.4, 31 GiB RAM, #920) cleared by one env var each
- summary: On consumer Radeons under ROCm, an engine that keeps experts in host RAM and maps GPU queues can stall or reset for host-side reasons: the kernel suspends the GPU queues while it reclaims host pages pinned through a KFD userptr (verify timeouts, worked around with HSA_USERPTR_FOR_PAGED_MEM=0 or GPU_PINNED_MIN_XFER_SIZE=1048576), large pinned allocations fail with RAM free, a cgroup MemoryHigh counts the page cache the mapped experts live in, a desktop on the same card gets its VRAM evicted, and 

### Hadamard-rotated 4-bit KV (q4_0) and asymmetric K8V4 (8-bit keys, rotated 4-bit values) (gfx11/12系 / Strata由来)

- id: `hadamard-q4-and-k8v4-kv-formats` / category: kv-cache / file: [techniques/kv-cache/hadamard-q4-and-k8v4-kv-formats.md](https://github.com/lxe/inference-optimization/blob/main/techniques/kv-cache/hadamard-q4-and-k8v4-kv-formats.md)
- hardware: RTX 3090 (sm_86); RTX 2060 SUPER 8 GB; consumer NVIDIA sm_60-sm_121; AMD HIP gfx11/gfx12
- models: Qwen3.8-Flash-Next, Qwen3.8 Coder
- result: [other:strata / opt-in] q4_0 (Strata 0.1.8, bench 2026-09-27): ~4% faster at 128K, PPL +8-12% on long documents, needles pass. k8v4 (0.1.25, RTX 3090, Coder, 198K context): output 85 -> 99 tok/s, same needles, prompts 2-5% slower
- summary: Strata offers int8 KV by default, q4_0 KV that rotates K and V with an orthonormal 256-point Walsh-Hadamard before ggml q4_0 rounding (576 B vs 1,056 B per cell), and K8V4, which keeps keys at int8 and stores only values as rotated q4_0 (23% less than int8), spending the freed VRAM on expert-cache slots.

### Prompt-boundary checkpoints (turn boundary, near-tail, root) with exact-retry logit reuse (gfx11/12系 / Strata由来)

- id: `prompt-boundary-checkpoints-exact-retry` / category: kv-cache / file: [techniques/kv-cache/prompt-boundary-checkpoints-exact-retry.md](https://github.com/lxe/inference-optimization/blob/main/techniques/kv-cache/prompt-boundary-checkpoints-exact-retry.md)
- hardware: RTX 3090 (sm_86); RTX 5090 (sm_120); H100 (sm_90a); H200 (sm_90a); B200 (sm_100a); MI325X (gfx942); consumer NVIDIA sm_60-sm_121 and AMD gfx11/gfx12 (Strata)
- models: DeepSeek-V4.1-Flash-1017, Qwen3.5 0.8B-9B, Qwen3.8-27B, Qwen3.8-Flash-Next, Nanbeige4.3-33B
- result: [other:strata / opt-in] 2x RTX 3080 20 GB, Qwen3.8-Flash-Next IQ3_S: first 100-record edit 17.236 -> 11.527 s (-33.1%, combined with 16K -> 32K chunks); reused prefix 22,016 -> 32,831 tokens
- summary: Keep a bounded set of snapshots of the non-append-only state (window rings, compressor carry, counters, recurrent state) at the places agents diverge, such as just before the last message, near the prompt tail and at the system-prompt root, so a new request restores the newest checkpoint at or before its common prefix, and an exact retry also reuses the saved final logits and prefills nothing.

### Chunked WY-form gated delta rule prefill on tensor cores (gfx11/12系 / Strata由来)

- id: `gdn-chunked-wy-tensor-core-prefill` / category: linear-attention-ssm / file: [techniques/linear-attention-ssm/gdn-chunked-wy-tensor-core-prefill.md](https://github.com/lxe/inference-optimization/blob/main/techniques/linear-attention-ssm/gdn-chunked-wy-tensor-core-prefill.md)
- hardware: RTX 3090 (sm_86); V100-SXM2 (sm_70, Strata negative result); RTX 5090 (sm_120a); H100 (sm_90a); H200 (sm_90a); B200 (sm_100a); MI325X (gfx942); RTX 3060 / RTX 5070 (Strata); Radeon 8060S gfx1151 (Strata, HIP WMMA)
- models: Qwen3.5 0.8B-9B, Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Twin-Turbo-709 (Qwen3.8-27B fine-tune)
- result: [other:strata / opt-in] RTX 5090 1.8x on the recurrence; RTX 3060 0.73x and RTX 5070 0.87x (slower); Radeon 8060S 1.6x recurrence. Earlier 64-token FlashQLA-style chunk kernel (STRATA_GDN_CHUNK=1 wmma / 2 FMA, 2026-10-02) on a V100-SXM2-16GB: wmma 4.57 ms and FMA 6.67 ms vs 1.04 ms for the recurrence per layer at T=1024, 17.7 vs 3.60 ms at T=4096 (left opt-in only)
- summary: Run a prompt's Gated DeltaNet recurrence in 16-64 token chunks using the WY / UT-transform form, so the work inside a chunk becomes a few small tensor-core matmuls plus one triangular solve instead of a serial per-token update; FP32-grade accuracy comes from bf16/f32 accumulation or a hi/lo FP16 split, and the payoff depends on SM count and shared-memory budget.

### Per-architecture bitwise-exact default switch sets with identity gate (gfx11/12系 / Strata由来)

- id: `bitwise-exact-switch-sets` / category: methodology / file: [techniques/methodology/bitwise-exact-switch-sets.md](https://github.com/lxe/inference-optimization/blob/main/techniques/methodology/bitwise-exact-switch-sets.md)
- hardware: RTX 3060 / A4000 / 3090 (sm_86); Tesla P100 (sm_60); V100 (sm_70); RTX 50 / RTX PRO Blackwell (sm_120); GB10 DGX Spark (sm_121); AMD HIP (gfx11/gfx12)
- models: Qwen3.8-Flash-Next
- result: [other:strata / default] identity gate IDENTICAL with each whole per-architecture table on; individual switches gained small amounts, e.g. STRATA_CPU_IQ_ALL_EXACT1 +0.4 to +2.5% end to end (default only on sm_86)
- summary: Classify every speed switch as bit-exact (its token ids equal the default's on a fixed identity gate of 10 prompts plus 4K/20K exact-prompt runs) or rounding-level, measure each with interleaved off/on pairs of fresh engines per GPU architecture, turn on by default only the exact ones that were faster on that compute capability, and keep everything else opt-in; separately document the controls needed for byte-identical repeats.

### KVA: approximate late-layer state for long cold prompts (gfx11/12系 / Strata由来)

- id: `approximate-late-layer-state-long-prompts` / category: model-specific / file: [techniques/model-specific/approximate-late-layer-state-long-prompts.md](https://github.com/lxe/inference-optimization/blob/main/techniques/model-specific/approximate-late-layer-state-long-prompts.md)
- hardware: Tesla P100 16 GB (sm_60); RTX 5070; Radeon AI PRO R9700 (gfx12); consumer NVIDIA and AMD HIP GPUs
- models: Qwen3.8-Flash-Next
- result: [other:strata / opt-in] split 36 + 2,048-token tail: P100 IQ3_XXS prompt 323.8 -> 363.5 tok/s at 14K, 336.1 -> 401.9 at 30K; R9700 IQ3_S 27K prompt 2411 -> 3086 tok/s but decode 94.7 -> 84.3 tok/s; split 24 dropped facts and failed agent runs
- summary: Strata's opt-in KVA reads a long cold prompt exactly through layers 0-35 of Qwen3.8-Flash-Next, then for layers 36-47 builds only what later tokens read (GDN recurrent and conv state, QSA K/V pages, indexer keys) while skipping attention output, out-projection and the whole MoE half, and reads the last 2,048 positions fully; prompt speed rises 11-28% at 14K-30K tokens at a measured quality cost.

### Adaptive GPU expert cache over a RAM copy of all experts (gfx11/12系 / Strata由来)

- id: `adaptive-gpu-expert-cache` / category: moe / file: [techniques/moe/adaptive-gpu-expert-cache.md](https://github.com/lxe/inference-optimization/blob/main/techniques/moe/adaptive-gpu-expert-cache.md)
- hardware: RTX 3090 (sm_86) on PCIe 4.0 x16; 2x RTX 3090 + i7-12700K + 128 GB DDR4-3200 (the test machine); RTX 5090 (sm_120) + 128 GB DDR5; RTX 5070 / 5090 / RTX PRO 5000; AMD gfx11/gfx12 (Strata)
- models: DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next
- result: [other:strata / default] Third-party engine the project team ran on the test machine from 2026-10-03: RTX 5070 12 GB + Ryzen 5 7600 Q2_0 decode 87.3 tok/s at 1K context; STRATA_ADAPT_FETCH=2 on RTX PRO 5000 (16% of experts cached) +10.2% decode, hit rate 54-61% -> 71-78%
- summary: Treat a GPU's routed-expert slots as a cache that follows the conversation: per-expert usage scores decayed every token (seeded from calibration routing) pick a few same-size replacements per token, copied from a full pinned-RAM copy on a side stream and committed between tokens, with an admission margin against thrash; on these machines the hit rate is set by capacity, not by the eviction rule.

### CPU/GPU split of RAM-resident expert work (gfx11/12系 / Strata由来)

- id: `cpu-gpu-split-of-ram-resident-experts` / category: moe / file: [techniques/moe/cpu-gpu-split-of-ram-resident-experts.md](https://github.com/lxe/inference-optimization/blob/main/techniques/moe/cpu-gpu-split-of-ram-resident-experts.md)
- hardware: RTX 3090 (sm_86) on PCIe 4.0 x16; 2x RTX 3090 + i7-12700K + 128 GB DDR4-3200 (the test machine); RTX 5090 (sm_120); consumer NVIDIA sm_60-sm_121 and AMD gfx11/gfx12 (Strata); Ryzen 5 7600
- models: DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next
- result: [other:strata / default] PCIe share rule on RTX PRO 6000 (12 GB free): one card with 4 pool workers 56 -> 79 tok/s, 2 workers 31 -> 63, 32 workers unchanged; 2 x 12 GB layer split +12%; STRATA_PCIE_BALANCE A4000 +5.6%, others -1.3 to -1.6%
- summary: At batch 1 let the CPU compute RAM-resident experts in place at DRAM bandwidth instead of copying them to the GPU, give the GPU a measured share of the misses only when its link and the CPU's speed say so (Strata: share = L/(L+kR)) or during prefill where one copy serves many rows, and skip the GPU's CPU wait in layers with no CPU-owned pick.

### dp4a INT8 expert GEMV kernels with staged q8 activations (gfx11/12系 / Strata由来)

- id: `dp4a-int8-expert-kernels` / category: moe / file: [techniques/moe/dp4a-int8-expert-kernels.md](https://github.com/lxe/inference-optimization/blob/main/techniques/moe/dp4a-int8-expert-kernels.md)
- hardware: RTX 3090 (sm_86) x2: GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4; RTX 2080 Ti (sm_75); RDNA4 gfx1200/gfx1201 (HIP)
- models: Qwen3.8-Flash-Next (177B), DeepSeek-V4.1-Flash-1017
- result: [other:strata / opt-in] Bitwise identical to the default kernels; fixes an extra verify-window entry costing ~60% of a whole expert (1.6 vs 2.6 us) on an RTX 2080 Ti at 131K decode
- summary: Run routed-expert decode GEMVs as integer dot products (dp4a on 8-bit activations quantized per 128-input group), stage the expert group's activation blocks in shared memory so every weight part is applied to all tokens that picked the expert without scattered global loads, size grids to the experts actually active, and fuse the post-processing into the GEMV's last block.

### Route tail skip for missed low-rank experts (gfx11/12系 / Strata由来)

- id: `route-tail-skip-missed-experts` / category: moe / file: [techniques/moe/route-tail-skip-missed-experts.md](https://github.com/lxe/inference-optimization/blob/main/techniques/moe/route-tail-skip-missed-experts.md)
- hardware: RTX 5090 (sm_120); RTX 3060 12 GB (sm_86); RTX A4000 16 GB (sm_86); AMD HIP gfx1200/gfx1201
- models: Qwen3.8-Flash-Next, GLM-5.3-Flash (Xolotl)
- result: [other:strata / rejected] RTX 5090 UD-Q4_K_XL DFlash2 --spec 6: decode 73.4 -> 94.5 tok/s, KL 0.01260, top-1 97.30%; off by default since 0.2.17
- summary: When an expert is not on the GPU and every token of the verify window routes it at rank 7 or lower, Strata neither copies nor computes it and drops its weight; on an RTX 5090 with Qwen3.8-Flash-Next this raised decode 73.4 -> 94.5 tok/s at KL 0.0126 against exact routing, and Strata turned it off by default in 0.2.17 because answers change.

### Elastic KV that grows into VRAM on demand while the expert cache returns slots (gfx11/12系 / Strata由来)

- id: `elastic-kv-shared-with-expert-cache` / category: offload-memory / file: [techniques/offload-memory/elastic-kv-shared-with-expert-cache.md](https://github.com/lxe/inference-optimization/blob/main/techniques/offload-memory/elastic-kv-shared-with-expert-cache.md)
- hardware: GPUs with ~24 GB or less; RTX 5070 / RTX A6000 / Radeon AI PRO R9700 (Strata measurements); RTX 3090 (sm_86) (qfnx plan); Blackwell sm_120 and DGX Spark sm_121 (Basalt)
- models: Qwen3.8-Flash-Next
- result: [other:strata / opt-in] --kv-grow on Radeon AI PRO R9700, Q2_0, --max-context 196608: expert slots 6,213 -> 7,968, decode 96.3 -> 98.5 tok/s (5/5 pairs); at 262144 the default engine did not start, --kv-grow started with 7,877 slots at 94.4 tok/s
- summary: Instead of reserving VRAM for the full context's KV up front, map KV memory only for the cells requests actually reach (CUDA/HIP virtual memory management) and let the GPU expert cache use the rest, handing slots back as the context grows; a sibling mechanism segments the expert cache so VRAM can be lent to other programs at runtime.

### KV streaming: full KV in host RAM with only the attended window resident in VRAM (gfx11/12系 / Strata由来)

- id: `kv-streaming-resident-window` / category: offload-memory / file: [techniques/offload-memory/kv-streaming-resident-window.md](https://github.com/lxe/inference-optimization/blob/main/techniques/offload-memory/kv-streaming-resident-window.md)
- hardware: consumer NVIDIA GPUs (sm_60-sm_121); AMD HIP (gfx11/gfx12); 2x modified RTX 3080 20 GB (sm_86) on PCIe 3.0 (prefetch validation)
- models: Qwen3.8-Flash-Next
- result: [other:strata / default] KV prefetch on 2x RTX 3080 20 GB, IQ3_S, 131,072 context, 32,768 resident cells: prefill 32K 16.989 -> 16.082 s, 64K 32.604 -> 31.259 s; no 8K or decode gain
- summary: For long contexts, keep the whole KV cache in host RAM (about 13.7 KB per token for Qwen3.8-Flash-Next) and only a resident window of the cells attention reads most in VRAM, so the freed VRAM holds more experts; an opt-in prefetch uploads the next attention layer's cached prefix on a side stream while the current layer computes.

### Low-RAM expert modes: mmap, resident complement, ranked RAM budget (gfx11/12系 / Strata由来)

- id: `low-ram-expert-modes-resident-complement` / category: offload-memory / file: [techniques/offload-memory/low-ram-expert-modes-resident-complement.md](https://github.com/lxe/inference-optimization/blob/main/techniques/offload-memory/low-ram-expert-modes-resident-complement.md)
- hardware: PCs with 32-64 GB RAM; consumer NVIDIA (sm_60-sm_121) and AMD HIP (gfx11/gfx12) per Strata; RTX 3060 12 GB; RTX 5070; RTX 5090 32 GB with 64 GB DDR5; 2x 16 GB GPUs with 32 GB RAM; NVMe
- models: Qwen3.8-Flash-Next (Swift 1.5 IQ3_S / IQ3_XXS / IQ2_XS packs, Unsloth UD-Q4_K_XL)
- result: [other:strata / default] RAM budget on a 12 GB card in a 63 GB PC: IQ3_S at 128K 9.4 -> 25-28 tok/s (mapped, resident complement and RAM budget modes are picked by setup)
- summary: When host RAM cannot hold every expert next to the OS, copy into RAM only the experts the GPU cache lacks (resident complement) or the N GiB the routing profile ranks hottest, read the rest from the model files through the OS page cache, optionally let the RAM copy follow the conversation, and on cache exchanges rotate buffer ownership instead of memcpy.

### Prefill CPU share: CPU computes few-token experts while PCIe streams the rest (gfx11/12系 / Strata由来)

- id: `prefill-cpu-share-few-token-experts` / category: prefill-batching / file: [techniques/prefill-batching/prefill-cpu-share-few-token-experts.md](https://github.com/lxe/inference-optimization/blob/main/techniques/prefill-batching/prefill-cpu-share-few-token-experts.md)
- hardware: 2x RTX 3090 (GPU0 x16 ~24.6 GB/s, GPU1 x4 3.3 GB/s); i7-12700K + 128 GB DDR4-3200 (~42.4 GB/s measured); consumer NVIDIA sm_60-sm_121 and AMD HIP gfx11/gfx12 (Strata)
- models: DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next
- result: [other:strata / default] author: 512 tokens -28 to -34% and 1,000 tokens -20 to -26% prompt time (RTX 3060 / P100 / RTX 5070), mean KL 0.004; 2K-16K unchanged
- summary: In a prefill chunk, give the CPU the host-resident experts that only a few tokens route to (fewest first) until its estimated or measured finish time matches the PCIe stream's, so CPU compute and expert streaming run in parallel; in dsx this cut 60-token server turns from 1137 to 738 ms.

### Prefill expert streaming from host RAM through rotating VRAM staging buffers (gfx11/12系 / Strata由来)

- id: `prefill-expert-streaming-staging-buffers` / category: prefill-batching / file: [techniques/prefill-batching/prefill-expert-streaming-staging-buffers.md](https://github.com/lxe/inference-optimization/blob/main/techniques/prefill-batching/prefill-expert-streaming-staging-buffers.md)
- hardware: 2x RTX 3090 (sm_86) on the test machine; GPU0 PCIe 4.0 x16 (24.7 GB/s measured); GPU1 x4; i7-12700K; 128 GB DDR4-3200; RTX 5070 12 GB (Strata); Radeon AI PRO R9700 gfx12 (Strata)
- models: DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next
- result: [other:strata / default] docs claim: Qwen3.8-Flash-Next Q2_0 prompt 2,171 tok/s at 32K on RTX 5070 12 GB + 64 GB DDR5; gfx12 ring tuning +16% at 4K on R9700, bit-identical; gfx12 32K chunks 20K +12%
- summary: During chunked prefill, copy only the routed experts that no GPU holds from a pinned host arena into a ring of event-gated VRAM staging buffers (four in dsx), so each copy overlaps the grouped GEMM of the expert before it, and order each layer's work so the copies start without the host blocking first.

### Lookup-free small-codebook decode via byte permute (prmt / v_perm) (gfx11/12系 / Strata由来)

- id: `byte-permute-register-lut-decode` / category: quant-weights / file: [techniques/quant-weights/byte-permute-register-lut-decode.md](https://github.com/lxe/inference-optimization/blob/main/techniques/quant-weights/byte-permute-register-lut-decode.md)
- hardware: AMD Instinct MI325X (gfx942, CDNA3); RTX 5090 (sm_120a); H100 (sm_90a); H200 (sm_90a); B200 (sm_100a); AMD Strix Halo / RDNA (gfx11, Lucebox); Radeon AI PRO R9700 / RX 9070 XT (gfx1201, Strata); RX 5700 XT (gfx1010, Strata)
- models: DeepSeek-V4.1-Flash-1017, Qwen3.5 0.8B-9B, Qwen3.8-27B, Qwen3.8-Flash-Next (Strata)
- result: [other:strata / default] R9700 (gfx1201) decode 46.0 -> 53.0 tok/s (+15%, 4K prompt) from __byte_perm compiling to one v_perm_b32; RX 9070 XT +5-7%; 2x RX 5700 XT (gfx1010) Q2_0 decode 22.38 -> 28.77 tok/s with the SDWA byte-select integer dot (12 of 12 pairs, contributor Keoian)
- summary: Keep a codebook of up to 8 one-byte levels in two 32-bit registers and turn four codes into four tensor-core-ready bytes with one byte-permute instruction (__byte_perm / PRMT on NVIDIA, v_perm_b32 on AMD), so FP8 codebooks, MXFP4 on gfx942 and llama.cpp's 16-entry IQ4_NL table decode at ALU cost with no memory table.

### Gyro rotor quants - trellis-coded GGUF experts in a Hadamard-rotated basis (TQ2_T, TQK6, TQK7) (gfx11/12系 / Strata由来)

- id: `gyro-hadamard-trellis-gguf-experts` / category: quant-weights / file: [techniques/quant-weights/gyro-hadamard-trellis-gguf-experts.md](https://github.com/lxe/inference-optimization/blob/main/techniques/quant-weights/gyro-hadamard-trellis-gguf-experts.md)
- hardware: RTX 3060 12 GB (sm_86); RTX 5090 (sm_120); RTX 3090; Radeon AI PRO R9700 (gfx1201); Strix Halo (gfx1151); Tesla P100 (sm_60); Intel Arc A750 (SYCL); Apple Silicon (Metal)
- models: Qwen3.8-Flash-Next (agentionai Gyro-S TQ1_0, Gyro-M TQ2_0, Gyro-L pair trellis)
- result: [other:strata / opt-in] RTX 3060 12 GB, engine 0.2.2: Gyro-S 62.5 tok/s and Gyro-M 54.8 against Q2_0 65.5 / 64.5 (7% and 16% slower); KL at the same GPU bytes: Gyro-M 0.159 vs Q2_0 0.312, Gyro-M 0.157 vs IQ3_XXS level, Gyro-S 0.268 vs IQ2_XS 0.236 with 24% fewer bytes; reasoning set Gyro-M 49/60 vs Q2_0 57/60
- summary: agentionai's Gyro files store Qwen3.8-Flash-Next's routed experts as trellis-coded GGUF blocks in a Hadamard-rotated basis; Strata reads them unchanged by folding the Hadamard into a 1.5 GB dense pack, decodes them on GPU with a 4 KB int8 codebook staged in shared memory and on CPU with its own AVX2/AVX-512 kernels, and gets IQ3_XXS-level KL in about 20% less memory at 7-21% lower decode speed.

### Weight-only Q8_0 hyper-connection weights with exact INT8->FP16 MMA (gfx11/12系 / Strata由来)

- id: `hyper-connection-q8-weight-only` / category: quant-weights / file: [techniques/quant-weights/hyper-connection-q8-weight-only.md](https://github.com/lxe/inference-optimization/blob/main/techniques/quant-weights/hyper-connection-q8-weight-only.md)
- hardware: RTX 3090 (sm_86) x2; GPU0 PCIe 4.0 x16; GPU1 PCIe 3.0 x4 via PCH; no NVLink/P2P; Strix Halo (gfx1151), RDNA4 (gfx12), RTX A4000 (Strata)
- models: Qwen4-35B-A3B, Qwen3.8-Flash-Next (Strata)
- result: [other:strata / default] Strix Halo decode about +9% (+7.9% to +10.7% across json, code, tool call, chat and agent prompts); KL vs bf16 read over 4,995 forced positions 0.0251, top-1 95.4% (RTX A4000, IQ3_XXS), the same level as bf16 with experts computed on CPU instead of GPU (0.0228, 95.4%)
- summary: Quantize Qwen4's 81 BF16 hyper-connection down/up matrices to per-32 Q8_0 on the GPU at load, keep the activations FP16, and convert the INT8 weights to FP16 exactly in registers (byte-permute into 0x64xx, subtract 1152) for FP16 mma.sync; this frees ~300 MiB of GPU0 and cuts both HC kernels by about 30% with no measurable teacher-KL change, while INT8 activations (W8A8) were measured and rejected.

### Exact speculative sampling (min(1,p/q) accept, residual resample) (gfx11/12系 / Strata由来)

- id: `exact-speculative-rejection-sampling` / category: sampling / file: [techniques/sampling/exact-speculative-rejection-sampling.md](https://github.com/lxe/inference-optimization/blob/main/techniques/sampling/exact-speculative-rejection-sampling.md)
- hardware: AMD Instinct MI325X (gfx942); 8x V100-SXM2-32GB (sm_70); 2x RTX 3090 (sm_86); RTX 3060; Radeon 8060S
- models: DeepSeek-V4.1-Flash-1017, Qwen4-35B-A3B, Qwen3.8-Flash-Next
- result: [other:strata / rejected] sampled drafting raised acceptance (Radeon 8060S 52.8% -> 59.9%, 41.1 -> 44.9 tok/s) but on an RTX 3060 decode stayed 43.3 vs 42.8 tok/s, inside run-to-run spread; kept opt-in
- summary: Let sampled (temperature > 0) requests speculate too: accept each draft token with probability min(1, p/q) and on rejection resample from normalized max(p - q, 0), so the output is distributed exactly as plain sampling; with one-hot drafts (argmax, MTP-greedy or prompt lookup) this reduces to keeping d with probability p(d) and otherwise sampling from p with d removed.

### Native MTP-layer self-speculation chained for multiple drafts (gfx11/12系 / Strata由来)

- id: `native-mtp-chained-self-speculation` / category: speculative / file: [techniques/speculative/native-mtp-chained-self-speculation.md](https://github.com/lxe/inference-optimization/blob/main/techniques/speculative/native-mtp-chained-self-speculation.md)
- hardware: RTX 3090 (sm_86); RTX 5090 (sm_120a); H100 (sm_90a); H200 (sm_90a); B200 (sm_100a); MI325X (gfx942); consumer NVIDIA sm_60-sm_121 and AMD gfx11/gfx12 (Strata)
- models: Qwen3.5 0.8B-9B, Qwen3.8-27B, Qwen3.8-27B-Twin-Turbo-709 (DavidAU full-rank merge), Qwen3.8-Flash-Next, Qwen4-35B-A3B
- result: [other:strata / default] Qwen3.8-Flash-Next on consumer GPUs: 2.4-3.2 tokens per pass, answers 1.6-1.8x sooner; alesha-pro's 4x3090 case: --spec-min-p 0.5 vs 0.35 +8-15%, Cyrillic draft vocab acceptance 32% -> 54% and 78-81 -> 94-101 tok/s
- summary: Use the checkpoint's own one-layer multi-token-prediction (MTP) head recursively, feeding its output back in and keeping its own KV cache in sync with every main step, to draft K tokens that the full model verifies in one CUDA-graphed step; on Qwen3.5/3.8/4 models it gave 1.6x to 3x single-stream decode across five engines.

### Indexer block scorer with verify-window queries held in registers (Strata由来)

- id: `indexer-block-scorer-queries-in-registers` / category: attention-kernels / file: [techniques/attention-kernels/indexer-block-scorer-queries-in-registers.md](https://github.com/lxe/inference-optimization/blob/main/techniques/attention-kernels/indexer-block-scorer-queries-in-registers.md)
- hardware: RTX 2080 Ti (sm_75); RTX 3060 (sm_86); RTX A4000 (sm_86)
- models: Qwen3.8-Flash-Next
- result: [other:strata / default] 131K context, us per qsa_block_scores call T=1..4: RTX 2080 Ti 47.2/56.9/78.2/101.2 -> 36.2/38.0/49.2/54.6; RTX 3060 73.4/109.4/151.9/193.5 -> 63.3/75.5/98.0/130.2; end to end +3.2% and +0.1% decode, identical text
- summary: In a sparse-attention block scorer that runs for the 1-4 queries of a decode verify window, keep every query's slices in registers for the whole kernel and reduce the indexer heads' lane products with a 6-shuffle scatter instead of 20 shuffles, removing the per-row shared-memory and shuffle issue while staying bitwise identical to the old kernel.

### SageAttention-style INT8 QK prefill attention (Strata由来)

- id: `int8-qk-sageattention-prefill` / category: attention-kernels / file: [techniques/attention-kernels/int8-qk-sageattention-prefill.md](https://github.com/lxe/inference-optimization/blob/main/techniques/attention-kernels/int8-qk-sageattention-prefill.md)
- hardware: RTX 3090 (sm_86, 250 W cap); RTX 5090 (sm_120); RTX PRO 5000 Blackwell (sm_120); RTX A4000 (sm_86)
- models: Qwen3.8-27B (W4A16 AutoRound), Qwen3.8-27B-TWIN-TURBO-709 (AWQ), Nanbeige4.3-33B, Qwen3.8-Flash-Next
- result: [other:strata / default] +1.1% to +1.8% prompt at 8K/16K on an RTX PRO 5000 and 2x RTX A4000; +2.5% prompt in the 0.1.45 opt-in measurement on RTX 3060 / A4000
- summary: Run QK^T of prefill/prompt attention on INT8 tensor cores (twice the FP16 MMA rate on Ampere-class cards) with per-row Q scales and K smoothed by its per-head channel mean (softmax-invariant), keeping P.V in BF16 or, optionally, INT8 with per-row probability scales; gains grow with context as attention's share of prefill grows.

### Native ggml k-quant and i-quant CPU expert kernels (IQ1_S, IQ2_XXS/XS/S, IQ3_XXS, Q2_K, Q3_K) (Strata由来)

- id: `ggml-kquant-iquant-cpu-expert-kernels` / category: cpu-kernels / file: [techniques/cpu-kernels/ggml-kquant-iquant-cpu-expert-kernels.md](https://github.com/lxe/inference-optimization/blob/main/techniques/cpu-kernels/ggml-kquant-iquant-cpu-expert-kernels.md)
- hardware: i7-12700K AVX2 + AVX-VNNI + 128 GB DDR4 (the test machine); AMD EPYC 9V74 VM (AVX-512 VNNI); 2x RTX 3090 + 64-core EPYC; Ryzen 5 7600 (AVX-512); x86 AVX2 / AVX-VNNI / AVX-512 VNNI generally
- models: DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next
- result: [other:strata / default] AVX-VNNI row forms same bits and 4-25% faster rows; 512-bit VNNI Q4_K/Q5_1/Q8_0 rows only for groups of >= 8 tokens (2-7 token groups ran 1-6% slower); STRATA_IQ_MT_MIN=1 costs IQ3_S decode 1-3% on a Ryzen 7600
- summary: Run routed experts from published GGUF quants (Unsloth UD mixes) in their native ggml block formats on the CPU: expand codes, scales and sign masks in registers, look up IQ codebook rows from L1-resident tables (pre-signed where it saves a lookup), dot with int8 activations by maddubs/madd or VNNI, and check bit-identity against ggml's own C decoders.

### Give every busy-spinning thread its own core (coordinator off the GPU launch core) (Strata由来)

- id: `spinning-threads-own-physical-core` / category: cpu-kernels / file: [techniques/cpu-kernels/spinning-threads-own-physical-core.md](https://github.com/lxe/inference-optimization/blob/main/techniques/cpu-kernels/spinning-threads-own-physical-core.md)
- hardware: i7-12700K (8 P-cores with SMT + 4 E-cores) + 2x RTX 3090 + 128 GB DDR4 (the test machine); hybrid Intel CPUs under Windows (Strata); RTX 5090 workstation (qfnx local)
- models: DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next
- result: [other:strata / default] Host thread moved off the core that receives GPU interrupts (Windows): one layer-split box from a +-6% swing to steady and 8% faster
- summary: In a CPU/GPU MoE pipeline, pin the GPU-enqueue thread, the CPU-expert coordinator that spins on handoff flags, and the expert workers to separate CPUs, with helpers elsewhere; in dsx all of them had inherited one CPU, the coordinator saw routed picks up to 1.5 ms late in every layer, and fixing the placement (with the pool grown from 8 to 14 threads) took decode from 12.5 to 20.3 tok/s.

### hipBLASLt per-shape tuning override table for decode batch sizes (Strata由来)

- id: `hipblaslt-tuning-override-table` / category: gemm-gemv / file: [techniques/gemm-gemv/hipblaslt-tuning-override-table.md](https://github.com/lxe/inference-optimization/blob/main/techniques/gemm-gemv/hipblaslt-tuning-override-table.md)
- hardware: AMD Instinct MI325X (gfx942, 304 CUs)
- models: Qwen3.5 9B, Qwen3.8-27B
- result: [other:strata / default] Prompt (prefill) GEMMs on consumer Radeons, plain hipBLAS -> table: RX 7900 XTX 1.7K / 6.5K prompts 682 -> 1,038 / 857 -> 1,524 tok/s, 131K prompt 926 -> 1,687; R9700 32K 638 -> 1,177; RX 9060 XT 2,374 / 65K / 130K tokens 1.50x / 1.99x / 1.98x; Radeon 780M 4K 90 -> 187 tok/s; Strix Halo 3.1-14.1x per GEMM (median 6.2x)
- summary: hipBLASLt's heuristic ran some decode-sized BF16 products on MI325X at a third of the bandwidth they can reach, so pocket-engine logs the exact (m, n, k) shapes its decode graphs replay, benchmarks every hipBLASLt solution for each offline, bundles the fastest per shape in a table keyed by GPU arch and CU count, and points HIPBLASLT_TUNING_OVERRIDE_FILE at it at startup; the table must be regenerated for each ROCm release.

### INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches (Strata由来)

- id: `int8-mma-small-batch-verify-gemm` / category: gemm-gemv / file: [techniques/gemm-gemv/int8-mma-small-batch-verify-gemm.md](https://github.com/lxe/inference-optimization/blob/main/techniques/gemm-gemv/int8-mma-small-batch-verify-gemm.md)
- hardware: RTX 3090 (sm_86); RTX 5090 (sm_120); Intel Arc Pro B70 (Battlemage, Xe2)
- models: DeepSeek-V4.1-Flash-1017, Qwen4-35B-A3B, Qwen3.8-Flash-Next
- result: [other:strata / default] Intel B70: replaces a dequant-to-FP16 + oneMKL chain of ~38 us per expert (23% of a 4K prompt), reading 2.1 MB per expert instead of 9.8 MB written and read back; KL vs FP16 path mean 0.0002 nats. CUDA: Strata reports ~3,000 tok/s 4K prefill on one 3090 (UD-IQ4_XS)
- summary: When 2-8 tokens share a matrix or an expert (speculative verify, MTP drafts, short prefill groups), decode each quantized weight once into an int8 tile and run mma.sync m16n8k32 with the tokens as the 8 MMA columns and int8 activations, so weight decode and weight reads stop growing with the token count; dsx repacks GGUF experts at upload into fragment layouts for this, q4x uses it for Q8 dense projections, and Strata does the same on Intel XMX DPAS.

### Interleaved q8_1 small-batch matvec with per-architecture rows-per-warp tables (Strata由来)

- id: `interleaved-small-batch-mmvq-per-arch-tables` / category: gemm-gemv / file: [techniques/gemm-gemv/interleaved-small-batch-mmvq-per-arch-tables.md](https://github.com/lxe/inference-optimization/blob/main/techniques/gemm-gemv/interleaved-small-batch-mmvq-per-arch-tables.md)
- hardware: RTX 3060 (sm_86); RTX A4000 (sm_86); RTX 5070 (sm_120); RTX PRO 5000 Blackwell (sm_120, 110 SMs); RTX 4070 / 4080 (sm_89); CMP 170HX (sm_80); V100-SXM2 (sm_70); RTX 2080 Ti (sm_75); Tesla P100 / P40 (sm_60 / sm_61)
- models: Qwen3.8-Flash-Next
- result: [other:strata / default] sm_120 RTX PRO 5000, Q5_K head at 5 tokens 899 -> 491 us; a table cell is non-zero only if it takes at least 3% off the plain kernel (on the worse of two cards for the shared table)
- summary: Strata's decode and verify windows run 2-8-token dense projections through a matvec that reads an interleaved copy of the q8_1 activations (one load fetches the same int of every token) and takes 1, 2 or 4 weight rows per warp, or falls back to the plain kernel, according to a table measured per GPU class, quant type, token count and matrix-row class; every choice is bitwise identical, so a table only changes speed.

### gpu-unlock: lift GeForce Ampere half-rate FP32-accumulate tensor MMA (Strata由来)

- id: `geforce-fp32-accumulate-tensor-unlock` / category: hardware-os / file: [techniques/hardware-os/geforce-fp32-accumulate-tensor-unlock.md](https://github.com/lxe/inference-optimization/blob/main/techniques/hardware-os/geforce-fp32-accumulate-tensor-unlock.md)
- hardware: RTX 3090 (GA102, sm_86); RTX 3090 Ti
- models: DeepSeek-V4.1-Flash-1017 (dsx prefill), Qwen3.8-Flash-Next (Strata, @superalesha's report)
- result: [other:strata / experimental] Reported BF16 tensor 82 -> 155 TFLOPS, cuBLAS GEMM 64 -> 99 TFLOPS, real prefill +10-12%, outputs byte-identical (not independently confirmed; x.com returned 402)
- summary: A Linux kernel module (Zagitta/gpu-unlock) that runs from initramfs before the NVIDIA driver uses the CMP 90HX unlocker's V67 Booter exploit to open the PLM and set GA102 speed-selector registers, doubling FP16/BF16 tensor math with FP32 accumulation on RTX 3090s; for dsx it is a prefill-only lever, budgeted from nsys traces at 2.5-9% on a 3000-token prefill and 0 on decode, and was dropped.

### Match kernel readahead to the access pattern of mapped weight files (Strata由来)

- id: `readahead-tuning-for-mapped-weights` / category: hardware-os / file: [techniques/hardware-os/readahead-tuning-for-mapped-weights.md](https://github.com/lxe/inference-optimization/blob/main/techniques/hardware-os/readahead-tuning-for-mapped-weights.md)
- hardware: 2x RTX 3090 (GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4) + i7-12700K + 128 GB DDR4-3200, NVMe (the test machine); RX 6900 XT 16 GB + Ryzen 9 9950X + 32 GB RAM, two NVMe SSDs in RAID0 (Strata author's PC)
- models: DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next (Strata; agentionai Gyro-M GGUF quant in the readahead test)
- result: [other:strata / opt-in] RX 6900 XT, 29.9 GiB experts.bin on RAID0, cold page cache: five follow-up turns 65.2 / 76.2 s -> 23.5-28.4 s; major faults per turn 15,000-1,350,000 -> 73,000-115,000; 800-token answer at 24K 32.8 / 43.9 -> 42.0-52.2 tok/s
- summary: Tell the kernel how each mmapped weight region is read: MADV_RANDOM on hash-indexed embedding tables (Engram) so each row fault reads one page instead of a readahead window, and MADV_SEQUENTIAL on streamed expert files so faults read a full window instead of 4 KiB once the kernel has given up on readahead; dsx's one-line MADV_RANDOM fix took GGUF-Engram prefill from 262 to 289 tok/s, and Strata's opt-in MADV_SEQUENTIAL cut five follow-up turns from 65-76 s to 23.5-28.4 s.

### Single-source CUDA kernels on AMD via a hip_compat layer and per-backend primitive headers (Strata由来)

- id: `single-source-cuda-on-hip` / category: hardware-os / file: [techniques/hardware-os/single-source-cuda-on-hip.md](https://github.com/lxe/inference-optimization/blob/main/techniques/hardware-os/single-source-cuda-on-hip.md)
- hardware: MI325X (gfx942); MI300X (gfx942); RTX 5090 (sm_120); H100 (sm_90a); B200 (sm_100a); Instinct MI50 / MI60, Radeon VII (gfx906, Strata)
- models: Qwen3.5 0.8B-9B, Qwen3.8-27B, Qwen3.8-Flash-Next (Strata)
- result: [other:strata / experimental] Community-tested on 2x MI50 16 GB (engine 0.1.43.1, IQ3_XXS, 131K, layer split): 49.2 tok/s decode serial, 66.9 tok/s with --pipeline-windows 2 (+36%), +2% more and 353 -> 371 tok/s prompt with --trim-stage-weights; each gfx906 kernel variant checked bitwise against the CUDA layout
- summary: Build the same CUDA kernel sources for AMD gfx942 with hipcc: a compatibility header maps CUDA names to HIP, runs every warp primitive inside a 32-lane half of the 64-lane wavefront, and emulates mma.sync and ldmatrix fragments with shuffles, while a Rust shim gives the host code cudarc's names backed by HIP and hipBLAS, so one engine runs on NVIDIA and MI325X and only the hot kernels get AMD-native rewrites.

### Size the VRAM cache below the card under Windows WDDM (sysmem fallback silently pages the excess) (Strata由来)

- id: `wddm-sysmem-fallback-vram-budget` / category: hardware-os / file: [techniques/hardware-os/wddm-sysmem-fallback-vram-budget.md](https://github.com/lxe/inference-optimization/blob/main/techniques/hardware-os/wddm-sysmem-fallback-vram-budget.md)
- hardware: RTX 4080 SUPER 32 GB (Windows); RTX 5080 16 GB (Windows); RTX 5090 (WDDM); RTX 4090 D
- models: Qwen3.8-Flash-Next (IQ3_S, UD-IQ4_XS)
- result: [other:strata / default] RTX 4080 SUPER, IQ3_S, 1M context: fixed 11,631-slot cache with 0 MiB free 13.7 / 14.7 tok/s; auto 11,178 slots with 217 MiB free 102.1 / 122.3; RTX 5090: 0 MiB free 80-115 tok/s vs 205-230 with 900 MiB or more free
- summary: Under Windows WDDM an over-sized fixed VRAM allocation does not fail: the NVIDIA driver pages the excess to system memory, the start looks normal and only decode collapses (13.7 against 102 tok/s, 453 expert slots apart), so Strata sizes its expert cache from free VRAM measured after the slots are written, keeps a reserve, warns when free VRAM at a request is under 512 MiB-1 GiB, can read the whole card's free VRAM through NVML, and recommends the 'Prefer No Sysmem Fallback' driver setting.

### Side-stream graph branches for independent decode work (Strata由来)

- id: `side-stream-graph-branches` / category: launch-fusion / file: [techniques/launch-fusion/side-stream-graph-branches.md](https://github.com/lxe/inference-optimization/blob/main/techniques/launch-fusion/side-stream-graph-branches.md)
- hardware: 8x V100-SXM2-32GB (sm_70); H200 (sm_90a); RTX 3090 (sm_86); RTX 3060 / A4000 (sm_86); sm_75; sm_120
- models: DeepSeek-V4.1-Flash-1017, Muse Spark Open 816B-A42B NVFP4 (challenge decode_layer and prefill_layer), Qwen3.8-Flash-Next (Strata)
- result: [other:strata / default] bit-exact, on by default on sm_86; Strata's docs say it was A/B-measured on RTX 3060 and A4000 with larger gains on Turing, but no number reached our harvest
- summary: Put work that only a later kernel reads (shared-expert slice, hyper-connection mixes, indexer and compressor chain, a small-expert kernel) on a second stream captured as a parallel branch of the CUDA graph, so the main stream's critical path gets shorter; it won on V100 and in an H200 prefill layer, and lost in H200 decode where branches fight for SMs and each join breaks the PDL chain.

### Half-precision (FP16/BF16) Gated DeltaNet recurrent state with FP32 math (Strata由来)

- id: `gdn-state-half-precision-storage-fp32-math` / category: linear-attention-ssm / file: [techniques/linear-attention-ssm/gdn-state-half-precision-storage-fp32-math.md](https://github.com/lxe/inference-optimization/blob/main/techniques/linear-attention-ssm/gdn-state-half-precision-storage-fp32-math.md)
- hardware: RTX 3090 (sm_86); RTX 5090 (sm_120a); H100 (sm_90a); H200 (sm_90a); B200 (sm_100a); MI325X (gfx942)
- models: Qwen3.8-27B (W4A16 AutoRound and Twin-Turbo AWQ), Qwen3.5 0.8B-9B, Qwen4-35B-A3B, Qwen3.8-Flash-Next
- result: [other:strata / rejected] PPL 8.552 (FP32 state) -> 8.710 (FP16) / 8.797 (BF16) on Qwen4-35B-A3B, as quoted by the q4x agent
- summary: Store the per-sequence Gated DeltaNet recurrent state in FP16 or BF16 between steps, load it into FP32 registers, do the delta-rule update in FP32 and round once on store; this halves state memory and traffic, so concurrency stops being bounded by the state.

### Hybrid MoE deployment recipe on 2x RTX 3090 (layer split, int8 KV window, ranked expert cache, drafting, mmap PLE table) (Strata由来)

- id: `dual-3090-hybrid-moe-deployment-recipe` / category: model-specific / file: [techniques/model-specific/dual-3090-hybrid-moe-deployment-recipe.md](https://github.com/lxe/inference-optimization/blob/main/techniques/model-specific/dual-3090-hybrid-moe-deployment-recipe.md)
- hardware: 2x RTX 3090 (sm_86); GPU0 PCIe 4.0 x16; GPU1 PCIe 3.0 x4 via chipset; x86 host with DDR4
- models: Qwen3.8-Flash-Next IQ3_S, OrcaRouter Qwen3.8-Flash-Next Uncensored IQ3_XXS (huihui refusal vector), BigFreakyGoon-9000 Q4_K_M
- result: [other:strata / default] OrcaRouter IQ3_XXS decode 110.2 tok/s weighted (vector off) / 115.8 (vector on), 4/4 exact checks; BFG9000 Q4_K_M 1,817-token prompt at 731.8 tok/s, 124,986-token recall prompt at 1,789.8 tok/s
- summary: How the project team ran the third-party Strata engine for Qwen3.8-Flash-Next derivatives on the test machine (2x RTX 3090, one card on PCIe 3.0 x4): auto layer split priced by a PCIe probe, int8 KV with a 32K-cell resident window in VRAM and the rest in pinned RAM, a profile-ranked expert cache filling the remaining VRAM, MTP spec 4 (later DFlash2), the 32.78 GiB PLE table read through mmap, at 128K context.

### Engram prefill: per-chunk row dedup and chunk-start prefetch (Strata由来)

- id: `engram-prefill-chunk-dedup-and-prefetch` / category: model-specific / file: [techniques/model-specific/engram-prefill-chunk-dedup-and-prefetch.md](https://github.com/lxe/inference-optimization/blob/main/techniques/model-specific/engram-prefill-chunk-dedup-and-prefetch.md)
- hardware: 2x RTX 3090 (sm_86); i7-12700K; 128 GB DDR4-3200; NVMe
- models: DeepSeek-V4.1-Flash-1017, Qwen4-35B-A3B (Strata PLE variant)
- result: [other:strata / default] unmeasured here: next chunk's host-RAM PLE rows gathered on a background thread, PLE projections as two full-chunk GEMMs
- summary: Engram (n-gram memory) rows depend only on token ids, so dsx's prefill gathers each chunk's rows once per distinct id (sort + dedup, 32 reader threads; 3x fewer reads) and, since 2026-10-26, hashes and gathers both Engram layers' rows on a helper thread at chunk start so the layer loop never waits; 8K prefill on 2x RTX 3090 went 918 -> 954 tok/s cold and 1,001 -> 1,016 warm on a repetitive prompt, 792 -> 866 and 919 -> 937 on a code prompt, with byte-identical logits.

### Low-rank 4-stream hyper-connection kernels with token-count path selection (CUDA-core T=1, BF16/INT8 MMA small-M) (Strata由来)

- id: `low-rank-hyper-connection-tensor-core-kernels` / category: model-specific / file: [techniques/model-specific/low-rank-hyper-connection-tensor-core-kernels.md](https://github.com/lxe/inference-optimization/blob/main/techniques/model-specific/low-rank-hyper-connection-tensor-core-kernels.md)
- hardware: RTX 3090 (sm_86); RTX PRO 5000 (sm_120); RTX 5090 (sm_120)
- models: Qwen4-35B-A3B, Qwen3.8-Flash-Next
- result: [other:strata / default] GR_V3: +1.2% decode with identical tokens on RTX PRO 5000; slower on sm_86, so per-arch defaults
- summary: Implement Qwen-family 4-stream gated-residual hyper-connections (grouped RMSNorm, low-rank down and inject, sigmoid up gate and mix) with a CUDA-core path at T=1, BF16 mma.sync paths for small-M decode and verify, cuBLAS for prefill, and fused combine/norm/residual writes; in q4x the tensor-core paths cut hyper-connection time from 4.58 to 2.20 ms per verify step on an RTX 3090.

### N-gram embedding (Engram/PLE) table kept off-GPU with token-id-triggered row gather overlapping layer 0 (Strata由来)

- id: `ngram-embedding-table-off-gpu-async-row-gather` / category: model-specific / file: [techniques/model-specific/ngram-embedding-table-off-gpu-async-row-gather.md](https://github.com/lxe/inference-optimization/blob/main/techniques/model-specific/ngram-embedding-table-off-gpu-async-row-gather.md)
- hardware: 2x RTX 3090 (sm_86); i7-12700K + 128 GB DDR4-3200 (~42.4 GB/s); NVMe SSD; 8x V100-SXM2-32GB + 2x Xeon Gold 6248 / 754 GB RAM; AMD MI325X host (157 GiB RAM)
- models: DeepSeek-V4.1-Flash-1017, Qwen4-35B-A3B, Qwen3.8-Flash-Next
- result: [other:strata / default] Qwen3.8-Flash-Next 28.8 GB n-gram table on SSD, a few rows per token read with O_DIRECT by default; startup probe warns under 15K rows/s
- summary: Keep a huge hashed n-gram embedding table (DeepSeek-V4.1 Engram 196B params, Qwen4 PLE 20.48B, Qwen3.8-Flash-Next PLE 51.2B) in host RAM or on NVMe and, because its rows depend only on token ids, hash and gather the few rows a token needs on CPU helper threads while the GPU runs the embedding and layer 0; dsx cut the Engram gather from 6.2 to 0.6 ms per token, and q4x serves 41 GB of BF16 PLE for 0.08 ms per step with 0 GB of VRAM.

### Expert-split MoE across GPUs with routing-frequency balance and disjoint expert caches (Strata由来)

- id: `moe-expert-split-across-gpus` / category: moe / file: [techniques/moe/moe-expert-split-across-gpus.md](https://github.com/lxe/inference-optimization/blob/main/techniques/moe/moe-expert-split-across-gpus.md)
- hardware: 2x RTX 3090 (sm_86); GPU0 PCIe 4.0 x16 + GPU1 PCIe 3.0 x4 via the PCH; no NVLink or P2P
- models: Qwen4-35B-A3B, Qwen3.8-Flash-Next (Strata, qfnx)
- result: [other:strata / opt-in] Disjoint helper/primary expert caches, 32K cached request: generation 81.5 -> 94.1 tok/s, request 12.997 -> 11.417 s (historical build)
- summary: Keep all dense layers on GPU0 and split every layer's routed experts between two GPUs, alternating them by measured routing frequency, so a speculative-verify or prefill batch reads both cards' VRAM at once while only per-layer activations and partial sums cross PCIe; on q4x (Qwen4-35B-A3B, 2x RTX 3090, no P2P) prefill went 560.7 (pp2) -> 626.3 tok/s, at a cost at M=1 decode (110.3 -> 102.4 tok/s).

### Asymmetric multi-GPU tiered expert placement (Strata由来)

- id: `multi-gpu-tiered-expert-placement` / category: moe / file: [techniques/moe/multi-gpu-tiered-expert-placement.md](https://github.com/lxe/inference-optimization/blob/main/techniques/moe/multi-gpu-tiered-expert-placement.md)
- hardware: 2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 chipset slot (the test machine); i7-12700K AVX-VNNI; 128 GB DDR4-3200; dual RTX 3090 on PCIe 3.0 x16 (i9-10900X X299); RTX 3090 + CMP 170HX; any multi-GPU CUDA box (up to 6 GPUs in dsx)
- models: DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next, Qwen4-35B-A3B
- result: [other:strata / opt-in] About 1,900-2,000 duplicate expert slots across helper and primary GPU removed; rotation costs about 1.4 GiB more pinned RAM
- summary: Split a large MoE's routed experts across tiers chosen by measured host-link speed: a fixed hottest set on any slow-link GPU, an adaptive swapping cache on fast-link GPUs, every other expert in a pinned RAM arena computed by the CPU, and the file only as overflow, with each expert computed by exactly one device per token and no expert cached on two GPUs.

### Overlapping expert-cache swaps with the decode step (Strata由来)

- id: `overlapped-expert-cache-swap-timing` / category: moe / file: [techniques/moe/overlapped-expert-cache-swap-timing.md](https://github.com/lxe/inference-optimization/blob/main/techniques/moe/overlapped-expert-cache-swap-timing.md)
- hardware: RTX 3090 (sm_86); i7-12700K AVX-VNNI; 128 GB DDR4-3200; Strata reports: RTX A4000, Tesla P100, RTX 3060, RTX 5070 (Windows), RTX 5090 Laptop (WSL2), RTX 4060 Ti on a DDR3 Xeon
- models: Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash-1017
- result: [other:strata / default] ADAPT_OVERLAP: A4000 +5.5 to +8.3%, P100 +4.4%, RTX 5070 Windows -2.6%, RTX 5090 Laptop -21%; ADAPT_LAG=2: P100 +3.5%, 5070 +0.2%, 3060 -1.3%, DDR3 box +7.9%; sm_86 default NOWAIT=1, LAG=2
- summary: Plan and run adaptive expert-cache swaps off the critical path (plan while the GPU runs the step or drafts, take swaps only once they are a window or two old, let copies land during the next window, or move swaps to a helper thread) instead of planning and copying between tokens; the effect is hardware-specific, so measure each switch per box.

### Predictive expert prefetch (next-layer pregate, next-token pattern tables) (Strata由来)

- id: `predictive-expert-prefetch` / category: moe / file: [techniques/moe/predictive-expert-prefetch.md](https://github.com/lxe/inference-optimization/blob/main/techniques/moe/predictive-expert-prefetch.md)
- hardware: 2x RTX 3090 (sm_86) on the test machine (GPU0 PCIe 4.0 x16, GPU1 x4); i7-12700K (25 MB L3); 128 GB DDR4-3200; RTX 3090 at PCIe 4.0 x8 + Ryzen 9 5950X (Strata); RTX 3060 / Tesla P100 / RTX 5070 (Strata)
- models: DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next, GLM-5.3-Flash (Maya/Strata GLM path)
- result: [other:strata / opt-in] RTX 3090 x8 + Ryzen 9 5950X, Qwen3.8-Flash-Next UD-Q4_K_XL: chat 66.76-67.98 -> 70.54-71.79 tok/s (+5.8%), 142K-174K agent session +6.0%; output unchanged
- summary: Guess which offloaded experts a layer will pick before it runs, by applying layer L+1's router to layer L's input (pre-gating) or by a next-token co-occurrence table, then copy the guessed experts into GPU slots or pull them into CPU caches; dsx measured good prediction (66-71% of CPU picks in a top-8) but every prefetch variant made decode slower on a DRAM-bound host, while Strata's CPU-cache variant gained about 6% on a different box.

### Router bias toward GPU-resident experts (Strata由来)

- id: `router-bias-toward-resident-experts` / category: moe / file: [techniques/moe/router-bias-toward-resident-experts.md](https://github.com/lxe/inference-optimization/blob/main/techniques/moe/router-bias-toward-resident-experts.md)
- hardware: 2x RTX 3090 (sm_86) + i7-12700K + 128 GB DDR4-3200 (the test machine); RTX 3060 12 GB (sm_86); RTX 4090 (Xolotl)
- models: DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next
- result: [other:strata / opt-in] RTX 3060 12 GB IQ3_XXS: story +15%, code +37% decode; agent tasks 4.5 of 10 (4 runs) vs 5.6 (7 runs) off; default-on in 0.2.7, reverted in 0.2.8
- summary: Add a selection-only bonus (dsx) or a multiplicative prior (Strata) to the router scores of experts already on the GPU so near-ties go to resident experts and fewer picks land on the CPU or PCIe; dsx measured 20.3 -> 24.4 tok/s at a bonus of 0.2 for about 2 points of top-1 agreement and kept it off, and Strata's 1.5 prior gave +15-37% on a 12 GB RTX 3060 but cut agent-task passes from 5.6 to 4.5 of 10, so its owner took it back to opt-in.

### NCCL-free TP all-reduce through write-combined mapped host memory inside CUDA graphs (Strata由来)

- id: `nccl-free-allreduce-via-mapped-host-memory` / category: multi-gpu / file: [techniques/multi-gpu/nccl-free-allreduce-via-mapped-host-memory.md](https://github.com/lxe/inference-optimization/blob/main/techniques/multi-gpu/nccl-free-allreduce-via-mapped-host-memory.md)
- hardware: 2x RTX 3090 (sm_86) on the test machine (GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via PCH, no NVLink/P2P, 230 W power cap); 2x RTX A6000 48 GB (Strata split engine)
- models: Qwen3.8-27B, Qwen3.8-27B-Twin-Turbo-709 (DavidAU full-rank merge), Qwen3.8-Flash-Next
- result: [other:strata / default] Third-party engine (Niko1221's Strata, built from John Fink's sFNX) that the project team runs on the test machine. 2x RTX A6000, UD-Q4_K_XL, 128K context vs the layer split: code edit 195 -> 377-394 tok/s, new code 139-144 -> 189-232, prose 93 -> 139-146, agent loop 112-119 -> 165; quality suite 57 of 61 both
- summary: For tensor parallelism across GPUs with no P2P, each GPU writes its partial layer sum (BF16 for small token counts, Q8_0 for larger ones) with 128-bit stores into page-locked write-combined host memory mapped into both GPUs, raises a per-sync flag with cuStreamWriteValue32, and the peer waits with cuStreamWaitValue32, reads the partial and adds it fused with the residual and RMSNorm, all inside one dual-GPU CUDA graph; q38x beat vLLM TP=2 over NCCL on the same 2x3090 box (long-context decode 89.

### Pipeline-parallel layer split across GPUs (PP2, contiguous layer blocks) (Strata由来)

- id: `pipeline-parallel-layer-split` / category: multi-gpu / file: [techniques/multi-gpu/pipeline-parallel-layer-split.md](https://github.com/lxe/inference-optimization/blob/main/techniques/multi-gpu/pipeline-parallel-layer-split.md)
- hardware: 2x RTX 3090 (sm_86): GPU0 PCIe 4.0 x16, GPU1 PCIe 3.0 x4 via chipset, no P2P/NVLink; 3x Tesla V100-16GB; RTX 5080 + RTX 3090; 2x-4x RTX 3090; various AMD/Intel pairs (Strata)
- models: Qwen4-35B-A3B, Qwen3.8-Flash-Next
- result: [other:strata / default] 2x RTX 3090 x16+x4: K=31 114-119 tok/s decode, K=27 130-136; 2x 2080 Ti on an AVX2 Xeon: decode 35.2 -> 51.0 tok/s with a plain split; alesha-pro 4x3090: second card +31-38% decode, cards 3-4 add only prefill, expert-helper cards -25-30%
- summary: Give each GPU a contiguous block of layers and pass only the hidden state (plus any draft-model tap states, or a pipelined next verify window) across the link once per GPU boundary; on the project's no-P2P 2x RTX 3090 box it wins pure M=1 decode (q4x 110.3 vs 102.4 tok/s, later 136.7 vs 127.7), while splitting each layer's experts across both GPUs wins speculative verify and prefill because many unique experts are active, so measure all topologies instead of guessing.

### Two-pass TF32 block scoring with error-bound rescoring near the top-k cutoff (Strata由来)

- id: `tf32-error-bound-rescore-topk` / category: numerics / file: [techniques/numerics/tf32-error-bound-rescore-topk.md](https://github.com/lxe/inference-optimization/blob/main/techniques/numerics/tf32-error-bound-rescore-topk.md)
- hardware: RTX 3090 (sm_86); RTX PRO 5000 (sm_120); any sm_80+ CUDA GPU
- models: Qwen3.8-Flash-Next
- result: [other:strata / opt-in] RTX 3090 PCIe 3.0 250 W, v0.2.6 defaults: 256K prompt 1,887 -> 1,984 tok/s (+5.2%), 128K +2.2%, 32K unchanged; sm_120 RTX PRO 5000 (box l620) IQ3_S: 128K +1.65%, 256K +4.10%; greedy ids identical
- summary: Score every sparse-attention block once in single-pass TF32 with a rigorous per-block error bound, and rescore in 3xTF32 only the blocks whose bound straddles the query's top-k cutoff, so the selection is exactly the 3xTF32 scorer's at lower cost.

### Batched expert uploads via cudaMemcpyBatchAsync (Strata由来)

- id: `batched-expert-dma-cudamemcpybatchasync` / category: offload-memory / file: [techniques/offload-memory/batched-expert-dma-cudamemcpybatchasync.md](https://github.com/lxe/inference-optimization/blob/main/techniques/offload-memory/batched-expert-dma-cudamemcpybatchasync.md)
- hardware: RTX 4070 Laptop 8 GB (sm_89); any NVIDIA GPU with CUDA 13.0+
- models: Qwen3.8-Flash-Next (Swift 1.5 IQ3_XXS pack)
- result: [other:strata / experimental] 16 x 2 MiB uploads, RTX 4070 Laptop, Windows, CUDA 13.4: submission 0.0936 -> 0.0162 ms, total transfer 2.5589 -> 2.5248 ms; generation 30.3 tok/s individual vs 30.0 batched (no gain)
- summary: Submit a verifier group's independent pinned-host expert uploads with one cudaMemcpyBatchAsync call (CUDA 13.0+) instead of one cudaMemcpyAsync per expert, optionally with CUDA 13.4's prefer-overlap-with-compute hint; in Strata it cut host submission time by about 83% but did not raise tokens per second.

### Stager thread profile chosen by mincore page-cache residency (Strata由来)

- id: `mincore-residency-adaptive-stager-threads` / category: offload-memory / file: [techniques/offload-memory/mincore-residency-adaptive-stager-threads.md](https://github.com/lxe/inference-optimization/blob/main/techniques/offload-memory/mincore-residency-adaptive-stager-threads.md)
- hardware: NVMe SSD hosts; big-RAM Linux boxes
- models: Qwen3.8-Flash-Next (Q8 GGUF)
- result: [other:strata / default] big-RAM box, 124K-token Q8 prompt: 57 -> 350-410 tok/s with the 4-thread RAM profile instead of the 32-thread SSD profile (#1353)
- summary: When an engine copies experts out of a GGUF read in place, check with mincore at the first prompt whether the file's pages are already in the page cache, and use a small thread profile (4 threads) for cached pages or a wide one (32 threads, 128-deep ring) for SSD reads; the wrong profile cost Strata 57 vs 350-410 tok/s on a 124K-token prompt.

### N-gram / Engram table left on SSD and read row by row (Strata由来)

- id: `ngram-table-paged-from-ssd` / category: offload-memory / file: [techniques/offload-memory/ngram-table-paged-from-ssd.md](https://github.com/lxe/inference-optimization/blob/main/techniques/offload-memory/ngram-table-paged-from-ssd.md)
- hardware: 128 GB RAM PCs with NVMe; 2x RTX 3090 (sm_86) on the test machine; MI325X box with NVMe scratch; RTX PRO 5000 Blackwell (Strata measurement)
- models: DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next
- result: [other:strata / default] alesha-pro (4x RTX 3090): direct reads from NVMe save 27 GiB of RAM for a 3% prefill cost
- summary: A lookup-only n-gram embedding table (DeepSeek V4.1's Engram, Qwen3.8-Flash-Next's PLE) is touched a few rows per token, so it can stay on NVMe and be read lazily, through mmap and the page cache or with unbuffered direct I/O, with a startup rows/s probe and a switch to RAM when RAM covers model + table + headroom.

### NVMe/file-side expert tier with batched reads and prefetch (Strata由来)

- id: `nvme-expert-tier-batched-reads-prefetch` / category: offload-memory / file: [techniques/offload-memory/nvme-expert-tier-batched-reads-prefetch.md](https://github.com/lxe/inference-optimization/blob/main/techniques/offload-memory/nvme-expert-tier-batched-reads-prefetch.md)
- hardware: NVMe SSDs (single and 2x striped); RTX 5090 + 128 GB DDR5; 2x RTX 3090 + 128 GB DDR4; Linux hosts
- models: DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next
- result: [other:strata / default] on by default on Linux when experts are read from GGUF in place; io prefetch with staging measured +25.7% on an RTX 3060 32 GB host but -32.6% at 16 GB and -19% on a Radeon 780M 16 GB (Strata 0.1.40.2)
- summary: Serve experts that do not fit RAM from the model file or an SSD with whole-expert batched reads (direct or mmap), router-predicted prefetch and page-cache warming; it is a last resort, since a 6 GB/s drive adds ~30 ms per token for every 10% of a token's expert bytes it serves.

### Lend decode-only weights' VRAM to prefill buffers (Strata由来)

- id: `phase-aliased-vram-lending` / category: offload-memory / file: [techniques/offload-memory/phase-aliased-vram-lending.md](https://github.com/lxe/inference-optimization/blob/main/techniques/offload-memory/phase-aliased-vram-lending.md)
- hardware: RTX PRO 2000 Blackwell Laptop 8 GB (sm_120, Windows WDDM); RTX 2060 SUPER 8 GB; Tesla P100 limited to 8 GB
- models: Qwen3.8-Flash-Next
- result: [other:strata / opt-in] 29,854-token prompt on an 8 GB RTX PRO 2000: prefill 292.5 -> 667.1 tok/s (2,048-token chunks instead of 512); reads of up to 512 tokens cost 0.6-0.75 s more; MTP-expert lending +17 to +23% prompt on an RTX 2060 SUPER
- summary: Weights used only while generating (the output head, the MTP draft layer's experts) and buffers used only while reading a prompt never run at the same time, so the engine frees the former during long prefill, lays prompt buffers or ring slots into that VRAM, and reloads the weights before the first generated token; on 8 GB cards this buys 4x larger prefill chunks.

### Tiered MoE expert placement across VRAM, host RAM and NVMe (Strata由来)

- id: `tiered-expert-placement-vram-ram-nvme` / category: offload-memory / file: [techniques/offload-memory/tiered-expert-placement-vram-ram-nvme.md](https://github.com/lxe/inference-optimization/blob/main/techniques/offload-memory/tiered-expert-placement-vram-ram-nvme.md)
- hardware: 2x RTX 3090 (sm_86) + i7-12700K + 128 GB DDR4-3200; RTX 5090 + 128 GB DDR5; RTX 3090 + CMP 170HX + i9-10900X; 8x V100-SXM2-32GB (sm_70); consumer NVIDIA and AMD cards (Strata)
- models: DeepSeek-V4.1-Flash-1017, Qwen3.8-Flash-Next
- result: [other:strata / default] Strata 0.1.44.1 IQ3_S on the test 2x3090: 82.97 tok/s median decode, 1.216 s TTFT (the qfnx baseline)
- summary: Rank routed experts by measured use and place them hottest-first in VRAM (fixed and adaptive stores), then a pinned host-RAM arena computed in place by the CPU, and size the quant so nothing is left on NVMe, because a disk read costs about 7x a RAM read and dominates batch-1 decode.

### Cross-layer per-expert tier allocation by held-out error per byte (Strata由来)

- id: `cross-layer-expert-tier-allocation-error-per-byte` / category: quant-calibration / file: [techniques/quant-calibration/cross-layer-expert-tier-allocation-error-per-byte.md](https://github.com/lxe/inference-optimization/blob/main/techniques/quant-calibration/cross-layer-expert-tier-allocation-error-per-byte.md)
- hardware: 2x RTX 3090 + 128 GB DDR4 (target box); allocation itself runs on CPU
- models: DeepSeek-V4.1-Flash-1017
- result: [other:xolotl-strata / default] per-layer exact-budget allocator over GSQ tiers; RTN-scaled tier screening (V41_SCREEN_RTN=1) keeps 88.6% of tier choices identical at 0.77% cost
- summary: Pick each routed expert's quant tier under one global byte budget by minimizing measured held-out output error plus lambda times bytes (Lagrangian bisection, then greedy leftovers), with per-layer ternary caps and a floor for unmeasured experts; on DeepSeek V4.1 at 148 GB it took KL from 0.462 to 0.395.

### NVFP4 routed experts in a hybrid CPU/GPU GGUF engine (W4A8 prompt default, AVX-512 rows, scale tail) (Strata由来)

- id: `nvfp4-routed-experts-hybrid-engine` / category: quant-weights / file: [techniques/quant-weights/nvfp4-routed-experts-hybrid-engine.md](https://github.com/lxe/inference-optimization/blob/main/techniques/quant-weights/nvfp4-routed-experts-hybrid-engine.md)
- hardware: RTX 5070 12 GB; RTX 3060 12 GB; RTX 5090 32 GB; RTX PRO 5000 72 GB (Blackwell); Tesla P100; Ryzen 7 255 (Zen 4 AVX-512); Ryzen 5 5600X (AVX2); Core Ultra 7 265
- models: Qwen3.8-Flash-Next NVFP4 (Maximilian228 GPTQ pack, nvidia/Qwen3.8-Flash-Next-NVFP4, nvidia/Qwen3.8-Flash-Next-FP4-Local), OrcaRouter-Qwen3.8-Flash-Next-Uncensored-ModelOpt-NVFP4
- result: [other:strata / opt-in] Quality vs Unsloth Q8_0 (RTX 3060, 4,995 forced positions): NVFP4 GPTQ top-1 92.09%, KL 0.070 (UD-Q4_K_XL 93.09% / 0.056, IQ3_S 87.69% / 0.144); CPU gate+up of one expert 1.76x / 3.29x / 3.66x ggml-cpu at 1 / 4 / 7 tokens; decode experts at 89% of DRAM bandwidth on RTX 5070 and 3060; PCIe share 0.55 -> 0.25 on an RTX 5090 at 262K: 103 -> 117 tok/s
- summary: Strata serves ModelOpt NVFP4 routed experts beside native GGUF layers by repacking each expert blob losslessly with a 16-byte tail of per-projection FP32 global scales, applying each scale to its own projection's FP32 output (folding them puts the SwiGLU hidden into FP16 subnormals), running prompt experts on int8 MMQ (W4A8, 4.5x closer to FP16 than FP4xFP4 at 86% of its speed), computing CPU misses with a vpdpbusd kernel that decodes each 64-value block once per verify window, and lowering the 

### Prompt-lookup (n-gram) speculative drafting (Strata由来)

- id: `prompt-lookup-ngram-drafting` / category: speculative / file: [techniques/speculative/prompt-lookup-ngram-drafting.md](https://github.com/lxe/inference-optimization/blob/main/techniques/speculative/prompt-lookup-ngram-drafting.md)
- hardware: RTX 3090 (sm_86); RTX 5090 (sm_120); H100 (sm_90a); H200 (sm_90a); B200 (sm_100a); MI325X (gfx942); RTX A6000 (Strata); 2x RTX 3090 + i7-12700K + 128 GB DDR4 (dsx desktop)
- models: Qwen3.5 0.8B-9B, Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Nanbeige4.3-33B, DeepSeek-V4.1-Flash-1017
- result: [other:strata / default] Qwen3.8-Flash-Next IQ3_S on RTX A6000: code edits 6-11% faster, file rewrites and agent edit turns +11 to +14%
- summary: Find the latest earlier occurrence of the sequence's current suffix in its own prompt and output and propose the tokens that followed it, verified by the target in one batch; it costs no GPU work to draft and gives 2x to 4x on copy-heavy replies, roughly nothing on new text, and it lost at temperature 1 on an expert-bound desktop.

### Free out-of-window sliding-window KV slots so cached prefixes keep matching (gfx11/12系)

- id: `free-out-of-window-swa-slots` / category: kv-cache / file: [techniques/kv-cache/free-out-of-window-swa-slots.md](https://github.com/lxe/inference-optimization/blob/main/techniques/kv-cache/free-out-of-window-swa-slots.md)
- hardware: 8x H200 SXM (sm_90a); AMD MI450 / gfx1250 TP8 (issue report); 4x GB300
- models: Muse Spark Open 816B-A42B NVFP4, Muse Spark MXFP4 + DFlash2 (issue report)
- result: [muse-serving / rejected] Dropped before testing: Dev C ruled it out on Nov 12 because the SWA pool peaked at 7% in the judged workload; research flagged it again Nov 13
- summary: In SGLang's unified radix cache, release sliding-window (SWA) KV that has fallen out of the window for cached prompts (SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1), so the SWA pool does not fill with dead window KV and multi-turn prefix matches keep hitting; the Muse Spark launch hook had forced it off.

### ds4 design: GPU-only experts streamed from SSD into a VRAM LRU cache, next-layer read-ahead, network tensor parallel (gfx11/12系)

- id: `ds4-vram-lru-expert-streaming` / category: moe / file: [techniques/moe/ds4-vram-lru-expert-streaming.md](https://github.com/lxe/inference-optimization/blob/main/techniques/moe/ds4-vram-lru-expert-streaming.md)
- hardware: Apple M3 Ultra / M5 Max (Metal, unified memory); NVIDIA DGX Spark; AMD Strix Halo (ROCm); L40S (multi-GPU CUDA)
- models: DeepSeek-V4.1-Flash-1017, DeepSeek-V4-Flash
- result: [other:ds4 / default] V4.1 one Spark Q2 SSD ~100 t/s prefill (3.2K) / 9.3 t/s decode; 64 GiB cache 85 -> 384 t/s prefill (2K -> 32K); two Sparks network TP 209 / 411 t/s prefill, 21.8 t/s decode; M3 Ultra Q4 resident 18.7 t/s decode (ds4's own QA numbers)
- summary: antirez's ds4 (DwarfStar) engine never runs experts on the CPU: experts are resident in GPU or unified memory or copied from SSD into a VRAM cache (LRU with hits protected on CUDA, decayed routing-hotness on Metal), a background thread reads the next layer's experts during long prefills, and two machines split the routed experts 50/50 over RDMA.

### Vision tower kept in host RAM, loaded lazily or run on CPU (gfx11/12系)

- id: `vision-tower-in-host-ram-or-cpu` / category: offload-memory / file: [techniques/offload-memory/vision-tower-in-host-ram-or-cpu.md](https://github.com/lxe/inference-optimization/blob/main/techniques/offload-memory/vision-tower-in-host-ram-or-cpu.md)
- hardware: RTX 3090 (sm_86); RTX 3090 (sm_86) x2 with PCIe 4.0 x16 + PCIe 3.0 x4; i7-12700K (AVX2 / AVX-VNNI); 7900 XT (Strata report)
- models: Qwen3.8-27B (W4A16 AutoRound, Twin Turbo AWQ), Qwen4-35B-A3B, Qwen3.8-Flash-Next
- result: [other:hyperqwen / default] text-only: tower not loaded (model load 15.13 -> 14.26 GiB); with images, resident weights 891.3 -> 9.0 MiB on an RTX 3090
- summary: Treat the vision encoder as optional VRAM. Drop it for text-only serving, keep it in host RAM and stage it to the GPU only when a request carries images, or run it entirely on the CPU, so text traffic never gives up KV or expert-cache memory for it.
