# Strata — personal fork, tuned for one RX 7800 XT machine

> **This is a personal fork. It is not a general-purpose release.**
>
> Everything here is tuned for the single PC listed below. There is no
> support for other hardware, and issues or pull requests about this fork
> will not be answered — please use the upstream project instead:
> **https://github.com/Niko1221/Strata**

日本語: これは個人用のフォークです。下記の1台のPC専用に最適化しており、
他の環境での動作は保証しません。不具合の報告や質問は本家
[Niko1221/Strata](https://github.com/Niko1221/Strata) へお願いします。

## The only target machine

| | |
|---|---|
| GPU | AMD Radeon RX 7800 XT (gfx1101, 16 GB) |
| CPU | AMD Ryzen 7 9700X |
| RAM | 32 GB DDR5 |
| OS | Windows |

The optimisations live on the **`rx7800xt-opt`** branch. The `main` branch
is an unmodified mirror of upstream.

## What is different from upstream

Engine changes for the Inkling 2 HIP path (based on upstream engine
0.1.70), plus the upstream 0.2.24 app refresh with the 7-day archived-chat
auto-deletion disabled by fork policy:

- Fused SWA prefill (chunk 2048), fused loop control, Q8_G32 dense trunk
- IQ3_S LDS look-up-table fast paths, FP8 KV cache, 60-CU resource fix
- Prefill MoE IQ3_S LDS decode and split-KV decode for long contexts
- Q8_G32 WMMA prefill with early BF16 trunk release
- Fused O-projection + ShortConv4 + residual path, branchless IQ3_S LDS LUT
- LDS-cached, vectorised F_Q8ROW unembed and DFlash 2 head (uint4 loads)
- MALL (64 MB Infinity Cache) non-temporal bypass for B=1 IQ3_S MoE W13
- DXGI WDDM video-memory budget monitoring (ported from the Qwen engine)
- Adopted upstream work: PRs #7442 and #7446 in full; #7443, #7445 and
  #7460 in part; #7009 (8-wave grouped MoE) and #7110 (prefill chunk knob);
  issues #6748 (opt-in zero-copy mmap for experts), #7561 (VRAM reserve
  knob) and #7578 (Windows iGPU guard)

Measured on the target machine (Abiray IQ3_S, KV fp8, DFlash 2), final
build `85b1bacb` vs stock 0.1.70:

- Trunk VRAM: 1,780 → 551 MiB (−69%)
- Max context: 32K (fp16) → 128K (fp8 + DFlash 2)
- Bench prefill, 4096 tokens: 1,391.9 → 2,144.9 tok/s (+54.1%)
- Bench decode: 42.5 → 51.6 tok/s (+21.4%)
- Probe decode, plain (code / chat): 49.8 / 49.7 → 58.3 / 58.4 tok/s
- Probe decode, DFlash 2 (code / chat): 72.8 / 45.7 → 79.9 / 56.5 tok/s

Later commits on this branch, measured on the same machine:

- LDS-cached unembed / DFlash 2 vectorisation (`d02c2730`): plain decode
  60.9 tok/s, DFlash 2 over 86 tok/s
- MALL non-temporal bypass (`2f3de354`): bench decode 53.2 tok/s at 4K,
  plain decode 61.2 tok/s, DFlash 2 86.5 tok/s

Phase 1 S1/S2 (`fc7f72f3`) and the KV-pool pre-sizing (`c093f0d3`) —
PC-verified 2026-12-03 on HEAD `21af3ec6`:

- KV pools pre-size cleanly at 128K (Global 2056 MiB + SWA 85 MiB at slot
  allocation); bench decode at 128K is now 56.7 tok/s
- Context raised to **192K (196608), all gates passed**: selfcheck clean,
  64-token greedy parity vs 128K exact, 153K-token needle test passed
  (prefill 639.9 tok/s, decode 13.2 tok/s at 153K context)
- 256K reaches the VRAM reserve wall (SWA pool falls back to lazy
  allocation, no corruption); 192K is the highest fully pre-sized context
- Note: pre-sizing trades expert-arena residency for KV capacity, so
  DFlash 2 probe gains shrink when other programs hold VRAM

## No warranty, no support

This fork is published as-is for transparency and personal backup. If you
download it for a different machine, expect it to be untested there —
the stock upstream release is the right choice for almost everyone.

## License

MIT, the same as upstream. The original copyright belongs to Niko1221 and
the Strata contributors (see [LICENSE](LICENSE)); the fork's modifications
are released under the same license.
