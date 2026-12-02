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

Engine changes for the Inkling 2 HIP path, measured or staged for the
machine above:

- Fused SWA prefill (chunk 2048), fused loop control, Q8_G32 dense trunk
- IQ3_S LDS look-up-table fast paths, FP8 KV cache, 60-CU resource fix
- Prefill MoE IQ3_S LDS decode and split-KV decode for long contexts
- Adopted upstream work: PRs #7442 and #7446 in full; #7443, #7445 and
  #7460 in part; issues #6748 (opt-in zero-copy mmap for experts), #7561
  (VRAM reserve knob) and #7578 (Windows iGPU guard)

Measured on the target machine (engine bench, IQ3_S, KV fp8):

- Prefill, 4096 tokens: 1,391.9 → 2,143.8 tok/s (+54%)
- Decode: 42.5 → 50.8 tok/s (+19.5%)

Later changes are code-reviewed but still awaiting on-PC build and bench
verification; numbers will be updated when measured.

## No warranty, no support

This fork is published as-is for transparency and personal backup. If you
download it for a different machine, expect it to be untested there —
the stock upstream release is the right choice for almost everyone.

## License

MIT, the same as upstream. The original copyright belongs to Niko1221 and
the Strata contributors (see [LICENSE](LICENSE)); the fork's modifications
are released under the same license.
