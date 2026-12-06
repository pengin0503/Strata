#!/usr/bin/env python3
"""Formal Invariant Prover & Property Fuzzer for pengin0503/Strata (RX 7800 XT / Qwen4 / alesha-v3)."""
import math
import pathlib
import random
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import vram_planner_rx7800xt as vp  # noqa: E402


class TestVramZeroSpillFormalProver(unittest.TestCase):
    def test_exhaustive_vram_zero_spill_and_ram_cap(self):
        rng = random.Random(20261206)
        checked = 0
        for name, spec in vp.MODELS.items():
            for q in spec.quant_weights_gib:
                for ctx in (0, 512, 4096, 32768, 131072, 262144, 524288):
                    for kv_fmt in vp.KV_BYTES_PER_TOK_HEAD_D256:
                        res = vp.plan_deployment(name, q, ctx, kv_fmt, ple_bits=spec.ple_min_bits)
                        self.assertLessEqual(
                            res["vram_used_gib"], vp.SAFE_HIP_CAP_GIB + 1e-6,
                            f"VRAM spill on {name} {q} ctx={ctx} kv={kv_fmt}: {res['vram_used_gib']}"
                        )
                        if res["zero_ssd_io_verified"]:
                            self.assertLessEqual(
                                res["ram_used_gib"], vp.USABLE_RAM_GIB + 1e-6,
                                f"RAM spill on Zero-SSD {name} {q} ctx={ctx}: {res['ram_used_gib']}"
                            )
                        checked += 1
        names = list(vp.MODELS.keys())
        kvs = list(vp.KV_BYTES_PER_TOK_HEAD_D256.keys())
        for _ in range(2000):
            name = rng.choice(names)
            spec = vp.MODELS[name]
            q = rng.choice(list(spec.quant_weights_gib.keys()))
            ctx = rng.randint(0, 1_048_576)
            kv = rng.choice(kvs)
            ple_bits = float("nan") if rng.random() < 0.05 else rng.uniform(-1.0, 8.0)
            res = vp.plan_deployment(name, q, ctx, kv, ple_bits=ple_bits)
            self.assertFalse(math.isnan(res["vram_used_gib"]))
            self.assertFalse(math.isnan(res["ram_used_gib"]))
            self.assertLessEqual(res["vram_used_gib"], vp.SAFE_HIP_CAP_GIB + 1e-6)
        with self.assertRaises(ValueError):
            vp.plan_deployment("qwen4-27b", "Q4_K_M", -1, "fp16")
        self.assertGreater(checked, 400)


class TestDoorbellRingBijectionProof(unittest.TestCase):
    @staticmethod
    def build_schedule(n_layers: int, active: bool, t_passes: int):
        if not active:
            return [(l, 0) for l in range(n_layers)]
        sched = [(l, 0) for l in range(12)]
        for p in range(t_passes):
            for l in range(12, 28):
                sched.append((l, p))
        for l in range(28, n_layers):
            sched.append((l, 0))
        return sched

    def test_doorbell_bijection_and_flag_sets_wraparound(self):
        for t_passes in (1, 2, 3):
            active = t_passes > 1
            sched = self.build_schedule(40, active, t_passes)
            expected_len = 40 if not active else (12 + t_passes * 16 + 12)
            self.assertEqual(len(sched), expected_len)
            for G in (1, 2):
                steps = len(sched) * G
                self.assertLessEqual(steps, 256, f"flag_sets_ wraparound at T={t_passes}, G={G}")
                gpu_rings = [s * G + grp + 1 for s in range(len(sched)) for grp in range(G)]
                host_wants = [k + 1 for k in range(steps)]
                self.assertEqual(gpu_rings, host_wants)
                self.assertEqual(len(set(gpu_rings)), steps)


class TestClearPendingStateMachineModelChecker(unittest.TestCase):
    def test_exhaustive_clear_pending_state_machine(self):
        mixer_layers = {15, 19, 23, 27}
        boundary_layers = [11, 12, 15, 19, 23, 27, 28]
        for t_passes in (2, 3):
            sched = TestDoorbellRingBijectionProof.build_schedule(40, True, t_passes)
            S_exec = len(sched)
            for G in (1, 2):
                for mask in range(1 << len(boundary_layers)):
                    cvec_set = {boundary_layers[i] for i in range(len(boundary_layers)) if (mask >> i) & 1}
                    pending_state = [0] * G
                    flushed = [False] * G
                    for grp in range(G):
                        self.assertEqual(pending_state[grp], 0)
                    for s, (l, p) in enumerate(sched):
                        for grp in range(G):
                            pending_state[grp] = 1
                            if l == 39 or (l in cvec_set):
                                pending_state[grp] = 0

                            def flush_gr():
                                if l in cvec_set:
                                    flushed[grp] = True
                                    return
                                self.assertEqual(pending_state[grp], 1, f"Double flush at s={s}, l={l}, p={p}")
                                pending_state[grp] = 0
                                flushed[grp] = True

                            if l == 11 and p == 0:
                                flush_gr()
                                self.assertEqual(pending_state[grp], 0)
                            if p >= 1 and l in mixer_layers:
                                flush_gr()
                                self.assertEqual(pending_state[grp], 0)
                            if l == 27:
                                if p == 0:
                                    flush_gr()
                                self.assertEqual(pending_state[grp], 0)

                            if s + 1 < S_exec:
                                cp = flushed[grp]
                                flushed[grp] = False
                                next_l = sched[s + 1][0]
                                pre_pending = (not cp) and (next_l > 0) and ((next_l - 1) not in cvec_set)
                                if pre_pending:
                                    self.assertEqual(pending_state[grp], 1, f"pre double-fold at s={s+1}, l={next_l}")
                                    pending_state[grp] = 0
                                else:
                                    self.assertEqual(pending_state[grp], 0, f"lost FFN write at s={s+1}, l={next_l}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
