#!/usr/bin/env python3
# make_synthetic_capture.py - write a synthetic Stage 0 capture for tool
# validation only.  The file it writes is labelled SYNTHETIC in its meta
# record and in the printed banner; it is NOT gate evidence and it does not
# come from the engine.
#
# The byte layout mirrors engine/src/inkling2/ink_kvq_dump.h and
# CAPTURE_FORMAT.md.  Requires Python 3 and numpy (test convenience only;
# the C++ tool has no Python dependency).
#
# Example:
#   python3 make_synthetic_capture.py --out /tmp/synth.kvqcap \
#       --positions 8192 --tail 2048 --chunk 2048 --q-stride 512
#   ./build/kvq-codec-eval eval --capture /tmp/synth.kvqcap \
#       --tail 2048 --chunk 2048 --resident 512 --max-queries 8

import argparse
import struct

import numpy as np

MAGIC = b"STRKVQ01"
REC_META, REC_VISIT, REC_ROW, REC_QACC, REC_GACC, REC_END = 1, 2, 3, 4, 5, 6


def _fp8_e4m3_encode(x):
    """Encode one float as E4M3FN (matches the engine's clamp/rounding)."""
    import math
    sign = 0x80 if (x < 0 or (x == 0 and math.copysign(1.0, x) < 0)) else 0
    ax = abs(float(x))
    if ax != ax:
        return 0
    if ax >= 448.0:
        return sign | 0x7E
    if ax < 1.0 / 64.0:
        m = int(round(ax * 512.0))
        if m >= 8:
            return sign | 0x08
        return sign | m
    e = int(math.floor(math.log2(ax)))
    m = int(round((ax / (2.0 ** e) - 1.0) * 8.0))
    if m >= 8:
        m = 0
        e += 1
    if e > 7:
        return sign | 0x7E
    return sign | ((e + 7) << 3) | (m & 7)


def quant_fp8(row):
    import numpy as np
    amax = float(np.max(np.abs(row))) if row.size else 0.0
    sc = (amax / 448.0) if amax > 1e-12 else 1.0
    q = np.array([_fp8_e4m3_encode(float(v) / sc) for v in row], dtype=np.uint8)
    return q.tobytes(), float(sc)


class Writer:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.off = 0

    def raw(self, b):
        self.f.write(b)
        self.off += len(b)

    def u8(self, v):
        self.raw(struct.pack("<B", v))

    def u16(self, v):
        self.raw(struct.pack("<H", v))

    def u32(self, v):
        self.raw(struct.pack("<I", v))

    def u64(self, v):
        self.raw(struct.pack("<Q", v))

    def f32s(self, a):
        self.raw(np.asarray(a, dtype="<f4").tobytes())

    def f64s(self, a):
        self.raw(np.asarray(a, dtype="<f8").tobytes())

    def pad8(self):
        p = (-self.off) & 7
        if p:
            self.raw(b"\0" * p)

    def header(self, typ, nbytes):
        self.u32(typ)
        self.u32(0)
        self.u64(nbytes)

    def meta(self, pairs):
        body = 4 + sum(4 + len(k) + len(v) for k, v in pairs)
        self.header(REC_META, body)
        self.u32(len(pairs))
        for k, v in pairs:
            kb, vb = k.encode(), v.encode()
            self.u16(len(kb))
            self.u16(len(vb))
            self.raw(kb)
            self.raw(vb)
        self.pad8()

    def visit(self, index, layer, n_kv, head_dim, n_head, wo, d_rel, rel):
        hidden, q_dim = wo.shape
        rel_bytes = 0 if rel is None else d_rel * rel.shape[1] * 4
        body = 56 + wo.size * 4 + rel_bytes
        self.header(REC_VISIT, body)
        for v in (index, layer, n_kv, head_dim, n_head, hidden, hidden, q_dim,
                  d_rel, 0 if rel is None else rel.shape[1],
                  0 if rel is None else 1, 0, 0, 0):
            self.u32(v)
        self.f32s(wo)
        if rel is not None:
            self.f32s(rel)
        self.pad8()

    def row(self, visit, pos, k, v, q=None, rb=None, sink=None, dtype="fp16"):
        # FP16 raw rows (dtype 0) or FP8 E4M3 + one scale (dtype 1).
        if dtype == "fp8":
            kb, ksc = quant_fp8(np.asarray(k, dtype=np.float32))
            vb, vsc = quant_fp8(np.asarray(v, dtype=np.float32))
        else:
            kb = np.asarray(k, dtype="<f2").tobytes()
            vb = np.asarray(v, dtype="<f2").tobytes()
            ksc = vsc = None
        nq = 0 if q is None else q.size
        nrb = 0 if rb is None else rb.size
        ns = 0 if sink is None else sink.size
        nks = 0 if ksc is None else 1
        nvs = 0 if vsc is None else 1
        body = 44 + len(kb) + len(vb) + (nq + nrb + ns + nks + nvs) * 4
        self.header(REC_ROW, body)
        self.u32(visit)
        self.u32(pos)
        self.u8(0 if dtype == "fp16" else 1)
        flags = (1 if nq else 0) | (2 if nrb else 0) | (4 if ns else 0)
        self.u8(flags)
        self.u16(0)
        self.u32(k.size)
        self.u32(len(kb))
        self.u32(len(vb))
        self.u32(nks)
        self.u32(nvs)
        self.u32(nq)
        self.u32(nrb)
        self.u32(ns)
        self.raw(kb)
        self.raw(vb)
        if nks:
            self.f32s([ksc])
        if nvs:
            self.f32s([vsc])
        if nq:
            self.f32s(q)
        if nrb:
            self.f32s(rb)
        if ns:
            self.f32s(sink)
        self.pad8()

    def qacc(self, visit, chunk, n, n_kv, hd, acc):
        self.header(REC_QACC, 20 + n_kv * hd * hd * 8)
        self.u32(visit)
        self.u32(chunk)
        self.u32(n)
        self.u32(n_kv)
        self.u32(hd)
        self.f64s(acc)
        self.pad8()

    def gacc(self, visit, chunk, n, q_dim, acc):
        self.header(REC_GACC, 16 + q_dim * 8)
        self.u32(visit)
        self.u32(chunk)
        self.u32(n)
        self.u32(q_dim)
        self.f64s(acc)
        self.pad8()

    def end(self, rows, tokens):
        self.header(REC_END, 16)
        self.u64(rows)
        self.u64(tokens)

    def close(self):
        self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--positions", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--tail", type=int, default=2048)
    ap.add_argument("--q-stride", type=int, default=512)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--visits", type=int, default=2)
    ap.add_argument("--dtype", choices=("fp16", "fp8"), default="fp16")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    n_kv, hd, n_head = 8, 128, 24
    hidden, d_rel, rel_extent = 2304, 16, 1024
    kv_dim, q_dim = n_kv * hd, n_head * hd
    n_pos = args.positions
    tail = min(args.tail, n_pos)
    tail_start = n_pos - tail
    if tail_start % args.chunk:
        tail_start = (tail_start // args.chunk) * args.chunk
    if tail_start < args.chunk:
        tail_start = 0
    n_chunks = (tail_start + args.chunk - 1) // args.chunk

    print("SYNTHETIC - synthetic capture for tool validation only, NOT gate evidence")
    print(f"SYNTHETIC - positions={n_pos} chunk={args.chunk} tail={tail} "
          f"tail_start={tail_start} visits={args.visits}")

    w = Writer(args.out)
    w.raw(MAGIC)
    w.u32(1)
    w.u32(0)
    w.meta([
        ("format", "strata-kvq-capture"),
        ("format_version", "1"),
        ("model", "SYNTHETIC-tool-validation-only"),
        ("prompt", "SYNTHETIC-random"),
        ("build", "make_synthetic_capture.py"),
        ("backend", "synthetic"),
        ("n_kv", str(n_kv)),
        ("head_dim", str(hd)),
        ("n_head", str(n_head)),
        ("n_global_visits", str(args.visits)),
        ("chunk_rows", str(args.chunk)),
        ("max_ctx", str(n_pos)),
        ("kv_dtype", "0" if args.dtype == "fp16" else "1"),
        ("q_stride", str(args.q_stride)),
        ("kv_dim", str(kv_dim)),
        ("q_dim", str(q_dim)),
        ("endian", "little"),
        ("note", "SYNTHETIC - tool validation only, NOT gate evidence"),
    ])

    wo = rng.normal(0.0, 0.02, size=(hidden, q_dim)).astype(np.float32)
    rel = (rng.normal(0.0, 0.05, size=(d_rel, rel_extent))).astype(np.float32)

    # A structured but synthetic K/V distribution: a common component plus a
    # low-rank per-position factor.  V keeps a non-zero per-dim mean so the
    # softmax average does not cancel to near zero (the pathological case for
    # a relative-error metric).
    k_mean = rng.normal(0.0, 0.3, size=kv_dim).astype(np.float32)
    v_mean = rng.normal(0.0, 0.5, size=kv_dim).astype(np.float32)
    k_fac = rng.normal(0.0, 0.25, size=(kv_dim, 32)).astype(np.float32)
    v_fac = rng.normal(0.0, 0.25, size=(kv_dim, 32)).astype(np.float32)
    q_fac = rng.normal(0.0, 0.5, size=(q_dim, 32)).astype(np.float32)
    q_mean = rng.normal(0.0, 0.2, size=q_dim).astype(np.float32)
    gate_bias = rng.normal(0.0, 0.5, size=q_dim).astype(np.float32)

    z = rng.normal(0.0, 1.0, size=(n_pos, 32)).astype(np.float32)
    k_all = (k_mean[None, :] + z @ k_fac.T).astype(np.float32)
    v_all = (v_mean[None, :] + z @ v_fac.T).astype(np.float32)
    # Add a per-token scale ripple so rows are not identical in norm.
    scale = (1.0 + 0.2 * np.sin(np.arange(n_pos) * 0.01)).astype(np.float32)
    v_all *= scale[:, None]
    q_all = (q_mean[None, :] + z @ q_fac.T).astype(np.float32)

    # Relative-position bias vector (post rel_logits_proj) and learned sink.
    rb_all = rng.normal(0.0, 0.3, size=(n_pos, n_head, d_rel)).astype(np.float32)
    sink_all = rng.normal(0.0, 0.5, size=(n_pos, n_head)).astype(np.float32)

    # Per-chunk statistics exactly as the engine accumulates them.
    n_rep = n_head // n_kv
    qacc = {c: np.zeros((n_kv, hd, hd), dtype=np.float64) for c in range(n_chunks)}
    gacc = {c: np.zeros(q_dim, dtype=np.float64) for c in range(n_chunks)}
    counts = {c: 0 for c in range(n_chunks)}
    for pos in range(n_pos):
        c = pos // args.chunk
        if c >= n_chunks:
            continue
        counts[c] += 1
        q = q_all[pos].astype(np.float64)
        for h in range(n_head):
            kh = h // n_rep
            qh = q[h * hd:(h + 1) * hd]
            qacc[c][kh] += np.outer(qh, qh)
        gacc[c] += 1.0 / (1.0 + np.exp(-gate_bias.astype(np.float64)))

    for vi in range(args.visits):
        layer = 18 + vi  # plausible global layers
        w.visit(vi, layer, n_kv, hd, n_head, wo, d_rel, rel)
        for pos in range(n_pos):
            q = q_all[pos] if (pos % args.q_stride == 0 or pos == n_pos - 1) else None
            rb = rb_all[pos] if q is not None else None
            sink = sink_all[pos] if q is not None else None
            w.row(vi, pos, k_all[pos], v_all[pos], q, rb, sink, args.dtype)
        for c in range(n_chunks):
            if counts[c] == 0:
                continue
            w.qacc(vi, c, counts[c], n_kv, hd, qacc[c])
            w.gacc(vi, c, counts[c], q_dim, gacc[c])
    w.end(args.visits * n_pos, args.visits * n_pos)
    w.close()
    print(f"SYNTHETIC - wrote {args.out}")


if __name__ == "__main__":
    main()
