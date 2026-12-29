# SPDX-License-Identifier: Apache-2.0
"""Wave 16 merge regressions: Strands prefetch/finish parity, pager pools/fused add, fixed-AB harness."""
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import test_pager as pager_fixture
import test_strands as strands_fixture
import torch
from cpu_pager import pager

from ml5_spark import strands

ROOT = Path(__file__).resolve().parents[1]


class StrandsWave16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        lib = Path(tmp.name, "strands.so")
        subprocess.run(
            ["clang++", "-x", "c++", "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Werror",
             "-Wno-unknown-pragmas", "-DML5_CPU_SHIM", "-I", ROOT / "tests/cuda_shim",
             "-shared", "-fPIC", "-o", lib, ROOT / "csrc/ml5_strands.cu"],
            check=True,
        )
        cls._prev_lib = os.environ.get("ML5_STRANDS_LIB")
        os.environ["ML5_STRANDS_LIB"] = str(lib)
        strands._kernel.cache_clear()
        cls.addClassCleanup(cls._restore_lib)

    @classmethod
    def _restore_lib(cls):
        if cls._prev_lib is None:
            os.environ.pop("ML5_STRANDS_LIB", None)
        else:
            os.environ["ML5_STRANDS_LIB"] = cls._prev_lib
        strands._kernel.cache_clear()

    def test_wide_finish_quad_and_scalar_escape_hatch_are_bit_identical(self):
        """ML5_STRANDS_WIDE_FINISH=scalar (Wave 13 epilogue) matches default reduce_quad<false> bit-for-bit."""
        for k in (2048, 2432, 2816, 3840, 5632, 7552):
            gen = torch.Generator().manual_seed(1600 + k)
            data = torch.randint(0, 256, (32, k), generator=gen, dtype=torch.uint8)
            data[data & 127 == 127] = 128
            scales = torch.randint(109, 123, (32, k // 32), generator=gen, dtype=torch.uint8)
            p = strands.pack(data, scales)
            for m in (5, 8, 9, 12, 16):
                x = torch.randn(m, k, generator=gen, dtype=torch.bfloat16)
                expected = strands_fixture.reference(data, scales, x)
                p.across = frozenset([m])
                p.deep = frozenset()
                with mock.patch.dict(os.environ, {"ML5_STRANDS_WIDE_FINISH": "quad"}):
                    got_quad = strands.multiply(p, x)
                with mock.patch.dict(os.environ, {"ML5_STRANDS_WIDE_FINISH": "scalar"}):
                    got_scalar = strands.multiply(p, x)
                self.assertTrue(torch.equal(got_quad.view(torch.int16), expected.view(torch.int16)), (k, m, "quad"))
                self.assertTrue(torch.equal(got_scalar.view(torch.int16), expected.view(torch.int16)), (k, m, "scalar"))
                self.assertTrue(torch.equal(got_quad.view(torch.int16), got_scalar.view(torch.int16)), (k, m, "parity"))

    def test_strands_source_gates_pre_pdl_prefetch_away_from_regressing_geometries(self):
        src = (ROOT / "csrc/ml5_strands.cu").read_text()
        self.assertIn("constexpr bool prefetch_cta = !Deep && !Across && K > 0 && (S * W >= 4) && (K / (64 * S * W) >= 5);", src)
        self.assertIn("if constexpr (Deep || prefetch_cta)", src)
        self.assertIn("for (int s = 1; s < 4; ++s)", src)
        self.assertIn("ML5_STRANDS_WIDE_FINISH", src)
        self.assertNotIn("if constexpr (Deep || (Across &&", src)


class PagerPoolsWave16(unittest.TestCase):
    open, step, absent = pager_fixture.Pager.open, pager_fixture.Pager.step, pager_fixture.Pager.absent
    check_slots, misses = pager_fixture.Pager.check_slots, pager_fixture.Pager.misses

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.store = pager_fixture.Store(Path(cls.directory.name))

    def test_prefetch_uses_sync_free_index_add_and_reuses_pinned_counts_pool(self):
        with mock.patch.dict(os.environ, {"ML5_PAGER_IO": "pread"}):
            p = self.open(156, 144)
        layer = p.layers[0]
        ptrs = {e[0].data_ptr() for e in p._counts_pool}
        self.assertEqual(len(ptrs), 4)
        seen = []
        orig_plan = layer._plan

        def spy_plan(tokens, counts, copied, done=None):
            seen.append(counts.data_ptr())
            return orig_plan(tokens, counts, copied, done)

        with (mock.patch.object(torch, "bincount", side_effect=AssertionError("torch.bincount forces CUDA sync")),
              mock.patch.object(layer, "_plan", side_effect=spy_plan)):
            for _ in range(6):
                ids = pager_fixture.some_experts(32)
                layer.prefetch(ids)
                self.step(layer, ids)
        self.assertEqual(len(seen), 6)
        self.assertTrue(set(seen).issubset(ptrs))
        self.assertTrue(all(e[1] is None or e[1].is_set() for e in p._counts_pool))

    def test_counts_pool_exhaustion_and_submit_failure_release_event(self):
        with mock.patch.dict(os.environ, {"ML5_PAGER_IO": "pread"}):
            p = self.open(156, 144)
        layer = p.layers[0]
        busy = [threading.Event() for _ in p._counts_pool]
        for entry, ev in zip(p._counts_pool, busy, strict=True):
            entry[1] = ev
        ids = pager_fixture.some_experts(20)
        layer.prefetch(ids)
        self.step(layer, ids)
        for ev in busy:
            ev.set()
        with mock.patch.object(p.planner, "submit", side_effect=RuntimeError("executor down")):
            with self.assertRaisesRegex(RuntimeError, "executor down"):
                layer.prefetch(ids)
        self.assertTrue(all(e[1] is None or e[1].is_set() for e in p._counts_pool))

    def test_table_pool_reuse_fallback_and_fused_final_add_bf16_bit_exact_parity(self):
        with mock.patch.dict(os.environ, {"ML5_PAGER_IO": "pread"}):
            p = self.open(156, 144)
        layer = p.layers[-1]
        # Verify fused final torch.add(total, part, out=output) matches un-fused FP32 accumulation + copy_ bit-for-bit
        # across batches-only, reuse+batches, and reuse-only wave sequences!
        for tokens, repeat_same in ((64, False), (320, False), (320, True)):
            if not repeat_same:
                ids = pager_fixture.some_experts(tokens)
                ids[::5, 0] = -1
            parts = []

            def bf16_compute(prepared, slots: torch.Tensor, output: torch.Tensor) -> None:
                records = torch.cat([getattr(prepared, name) for name in pager.store.SECTIONS], 1)
                vals = pager_fixture.checksums(records)[slots.long()].sum(1, keepdim=True)
                output.copy_((vals * 1e-9).to(output.dtype))
                parts.append(output.clone())

            output = torch.full((tokens, 1), float("nan"), dtype=torch.bfloat16)
            layer.prefetch(ids)
            layer.apply(bf16_compute, ids, output)
            self.assertTrue(torch.isfinite(output).all())
            ref = parts[0].float()
            for part in parts[1:]:
                ref = ref + part
            ref_bf16 = ref.to(torch.bfloat16)
            self.assertTrue(torch.equal(output.view(torch.int16), ref_bf16.view(torch.int16)), (tokens, len(parts)))
            self.check_slots(layer)

        # Force _table_pool busy (Event.query() == False) and verify fallback still produces exact result.
        never_ready = mock.Mock(**{"query.return_value": False})
        for entry in p._table_pool:
            entry[3] = never_ready
        self.step(layer, pager_fixture.some_experts(200))
        # Verify exception in run() still records an event on used_entry via finally:.
        p._table_pool[0][3] = None
        with self.assertRaisesRegex(RuntimeError, "boom"):
            layer._run_wave(mock.Mock(side_effect=RuntimeError("boom")), p.waves[0], {0: 0},
                            torch.zeros((2, 10), dtype=torch.int32), torch.zeros((2, 1)))
        self.assertIsNotNone(p._table_pool[0][3])


class FixedABHarnessWave16(unittest.TestCase):
    def test_fixed_ab_script_syntax_and_zero_noise_contracts(self):
        script = ROOT / "bench/run_flash_fixed_ab.sh"
        self.assertTrue(script.is_file())
        text = script.read_text()
        code_only = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
        # Zero random nonces anywhere in executable code
        self.assertNotIn("token_hex", code_only)
        self.assertNotIn("import secrets", code_only)
        # Fixed salt index prefix-cache bypass
        self.assertIn('cache_salt=f"fixed-c1-s{salt_idx}"', code_only)
        self.assertIn('cache_salt=f"fixed-c4-s{s}-r{i}"', code_only)
        self.assertIn('cache_salt=f"fixed-pp-s{salt_idx}"', code_only)
        # C4 Prometheus step_ms / drafts / toks_step telemetry
        self.assertIn("C4_S{salt_idx} agg_tok_s=", code_only)
        self.assertIn("step_ms={step_ms:.2f}", code_only)
        self.assertIn("toks_step={toks_step:.2f}", code_only)
        # Cooling <= 58C, SW Thermal Slowdown, RootFS.Layers, 6/6 smoke, 100K needle, --tp 3 --triangle
        self.assertIn("MAX_TEMP_C=58", code_only)
        self.assertIn("SW Thermal Slowdown", code_only)
        self.assertIn("RootFS.Layers", code_only)
        self.assertIn("SMOKE Pixtral:", code_only)
        self.assertIn("abs((x + y) - 1.0) < 1e-6", code_only)
        self.assertIn("FLASH-NEEDLE-", code_only)
        self.assertIn("--triangle", code_only)
        self.assertIn("drop_caches", code_only)
        bash_bin = "/opt/homebrew/bin/bash" if Path("/opt/homebrew/bin/bash").exists() else "bash"
        res = subprocess.run([bash_bin, "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        help_res = subprocess.run([bash_bin, str(script), "--help"], capture_output=True, text=True)
        self.assertEqual(help_res.returncode, 0, help_res.stderr)
        self.assertIn("--triangle-map", help_res.stdout)


if __name__ == "__main__":
    unittest.main()
