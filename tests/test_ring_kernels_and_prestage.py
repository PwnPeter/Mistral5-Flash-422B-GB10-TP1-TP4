# SPDX-License-Identifier: Apache-2.0
"""Wave 20 Arm 3 kernel, streaming L2 cache-hint, and TP2 prestage test suite.

Verifies:
  - SM121a streaming cache hints (__ldcs / __stcs) on single-pass decode weights
    (Strands main loop & unpack, draft_rescore, vectorized local_max, pager prefill copy)
    while keeping pre-ACQBULK PDL ordering, activations, and <=64-reg split invariance intact.
  - Bit-exact 128-bit vectorized local_max (BF16 & FP32) including tails, unaligned rows,
    ties, signed zeros, infinities, and first-NaN priority across shards.
  - TP2 pager post-answered non-blocking prestage and descending-score prestage ranking
    (>24 missing C4 guesses prioritize hottest experts instead of lowest IDs) with zero
    slot drift and clean tp2_reader.patch --fuzz=0 application.
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import test_pager as fixture  # noqa: E402
from cpu_pager import pager  # noqa: E402
from ml5_spark import ring_kernels  # noqa: E402


class Sm121StreamingSourceTest(unittest.TestCase):
    """Static verification of SM121a L2 evict-first hints, PDL ordering, and zero PTX 9.1."""

    def test_strands_streams_post_acqbulk_weights_without_createpolicy_or_ptx91(self):
        src = (ROOT / "csrc/ml5_strands.cu").read_text(encoding="utf-8")
        self.assertIn("ld.global.cs.v4.u32", src)
        self.assertIn("ld.global.cs.v2.u32", src)
        self.assertIn("ld.global.cs.u32", src)
        self.assertIn("ld.global.cs.u16", src)
        self.assertIn("fetch<true>(a, base + later", src)
        self.assertIn("fetch<true>(a, tile", src)
        self.assertIn("stream_load(&a.scales[", src)
        # Pre-ACQBULK fetches stay plain (Stream=false) so check_sm121a.sh PDL ordering stays exact.
        self.assertIn("Record next = fetch(a, base, lane, a.headers[base], 0, steps, &carry);", src)
        # Never add a 64-bit createpolicy live register inside Strands (64-reg occupancy cliff).
        self.assertNotIn("createpolicy", src)
        # Activations and split-K partials stay coherent via dependent_load.
        self.assertIn("return dependent_load(a.x +", src)
        self.assertIn("Dependent ? dependent_load(src +", src)
        # Zero bare PTX 9.1 direct E4M3->BF16 conversion outside #ifdef ML5_DIRECT_BF16.
        direct_blocks = re.findall(r"#ifdef ML5_DIRECT_BF16[\s\S]*?#else", src)
        stripped = src
        for blk in direct_blocks:
            stripped = stripped.replace(blk, "")
        self.assertNotIn("cvt.rn." + "bf16x2.e4m3x2", stripped)

    def test_draft_rescore_streams_weights_and_keeps_activations_cached(self):
        src = (ROOT / "csrc/ml5_sm121.cu").read_text(encoding="utf-8")
        self.assertIn("stream_load(tile + exp)", src)
        self.assertIn("stream_load(tile + sm)", src)
        self.assertIn("stream_load(csr + i)", src)
        self.assertIn("unsigned(x[k + t])", src)

    def test_pager_cu_caches_decode_fill_and_streams_prefill_copy(self):
        src = (ROOT / "csrc/ml5_pager.cu").read_text(encoding="utf-8")
        self.assertIn("st.global.cs.v4.u32", src)
        self.assertIn("copy_part<false>(a.staging", src)
        self.assertIn("copy_part<true>(a.staging", src)

    def test_tp2_reader_patch_applies_with_zero_fuzz(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work, "ml5_pager_tp2.c")
            proc = subprocess.run(
                ["patch", "--batch", "--fuzz=0", "-o", str(out), str(ROOT / "csrc/ml5_pager.c")],
                input=(ROOT / "csrc/tp2_reader.patch").read_bytes(),
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout.decode() + proc.stderr.decode())


class VectorizedLocalArgmaxTest(unittest.TestCase):
    """Bit-exactness of 128-bit __ldcs vectorized local_max across aligned, tail, unaligned, tie, and NaN cases."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        lib = Path(cls.tmp.name, "ring.so")
        subprocess.run(
            [
                "clang++", "-x", "c++", "-std=c++20", "-O2", "-ffp-contract=off",
                "-Wall", "-Werror", "-Wno-unknown-pragmas", "-DML5_CPU_SHIM",
                "-I", str(ROOT / "tests/cuda_shim"),
                "-shared", "-fPIC", "-o", str(lib), str(ROOT / "csrc/ml5_ring_kernels.cu"),
            ],
            check=True,
        )
        cls.lib_path = str(lib)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _run_argmax(self, shards: list[torch.Tensor]) -> torch.Tensor:
        with mock.patch.dict(os.environ, {"ML5_RING_LIB": self.lib_path}):
            ring_kernels.library.cache_clear()
            lib = ring_kernels.library()
            rows = shards[0].shape[0]
            world = len(shards)
            stride = rows + (rows & 1)
            packets = torch.zeros(world, stride, dtype=torch.uint64)
            start = 0
            for rank, shard in enumerate(shards):
                err = lib.ml5_local_argmax_pack(
                    None,
                    ctypes.c_void_p(shard.data_ptr()),
                    ctypes.c_void_p(packets[rank].data_ptr()),
                    rows,
                    shard.shape[1],
                    start,
                    shard.element_size(),
                )
                self.assertEqual(err, 0)
                start += shard.shape[1]
            out = torch.empty(rows, dtype=torch.int64)
            err = lib.ml5_reduce_argmax_packets(
                None,
                ctypes.c_void_p(packets.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                rows,
                world,
            )
            self.assertEqual(err, 0)
            return out

    def test_vectorized_aligned_tail_and_unaligned_rows_bf16_and_fp32(self):
        gen = torch.Generator().manual_seed(2026)
        for dtype in (torch.bfloat16, torch.float32):
            for rows, cols, world in (
                (1, 256, 4),
                (4, 1024, 4),
                (3, 131, 3),   # non-multiple tail + unaligned odd rows
                (5, 13, 2),    # unaligned rows + short vector + tail
                (2, 1, 2),     # cols < kVec pure scalar fallback
                (7, 7, 1),     # sub-vector odd cols
            ):
                with self.subTest(dtype=dtype, rows=rows, cols=cols, world=world):
                    shards = [torch.randn(rows, cols, generator=gen, dtype=dtype) - 3.0 for _ in range(world)]
                    got = self._run_argmax(shards)
                    want = torch.cat(shards, dim=1).argmax(dim=1)
                    self.assertTrue(torch.equal(got, want), (got.tolist(), want.tolist()))

    def test_ties_signed_zero_infinities_and_first_nan_across_shards(self):
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                s0 = torch.full((4, 32), -5.0, dtype=dtype)
                s1 = torch.full((4, 32), -5.0, dtype=dtype)
                # Row 0: exact tie across vector lanes and across shards -> lowest global index wins.
                s0[0, 17] = 1.5
                s0[0, 19] = 1.5
                s1[0, 3] = 1.5
                # Row 1: -0.0 vs +0.0 tie -> lowest index wins.
                s0[1, :] = -1.0
                s1[1, :] = -1.0
                s0[1, 24] = -0.0
                s1[1, 0] = 0.0
                # Row 2: +inf beats finite, earlier +inf wins tie.
                s0[2, 29] = float("inf")
                s1[2, 2] = float("inf")
                # Row 3: NaN beats +inf, earliest NaN wins across shards.
                s0[3, 5] = float("inf")
                s0[3, 21] = float("nan")
                s1[3, 1] = float("nan")
                got = self._run_argmax([s0, s1])
                want = torch.cat([s0, s1], dim=1).argmax(dim=1)
                self.assertEqual(got.tolist(), [17, 24, 29, 21])
                self.assertTrue(torch.equal(got, want))


class ScorePrioritizedPrestageTest(unittest.TestCase):
    """TP2 score-prioritized prestage (>24 C4 guesses) & non-blocking post-answered drain."""

    check_slots = fixture.Pager.check_slots
    absent = fixture.Pager.absent
    misses = fixture.Pager.misses
    setUpClass = fixture.Pager.__dict__["setUpClass"]

    def open(self, prestage: str = "1", slots: int = 156, buffers: int = 144) -> pager.Pager:
        with mock.patch.dict(os.environ, {"ML5_PAGER_IO": "pread", "ML5_PAGER_PRESTAGE": prestage}):
            return fixture.Pager.open(self, slots, buffers)

    def step(self, layer: pager.Layer, ids: torch.Tensor, *guess) -> None:
        output = torch.full((len(ids), 1), torch.nan, dtype=torch.float64)
        layer.ask(ids, *guess)
        layer.apply(fixture.compute, ids, output)
        self.assertTrue(torch.equal(output, self.store.sums[layer.number][ids.long()].sum(1, keepdim=True)))
        self.check_slots(layer)

    def until(self, done) -> None:
        end = time.monotonic() + 30
        while not done():
            self.assertLess(time.monotonic(), end, "prestage did not complete in 30s")
            time.sleep(0.001)

    def rows(self, experts: list[int]) -> torch.Tensor:
        return torch.tensor(experts, dtype=torch.int32).view(-1, 10)

    def resident(self, layer: pager.Layer) -> list[int]:
        return sorted({*range(512)} - {*self.absent(layer)})

    def test_high_score_high_id_guesses_beat_low_id_cold_guesses_when_truncated(self):
        p = self.open()
        self.assertEqual(p.guesses, 24)
        here, ahead = p.layers[0], p.layers[1]

        # Warm 20 high-ID experts on layer 1 via decode hits, then evict them with a prompt-free
        # set of different experts? Easier: warm 20 high-ID experts (e.g. 480..499) via ml5_plan
        # small uses, OR directly pick 20 absent high-ID experts and warm them via 1-step decode
        # then replace them? Actually even cleaner: take 20 absent high-ID experts, touch them
        # twice so they have high score, then force 156 OTHER experts to score even higher so the
        # 20 high-ID experts are absent again while STILL having higher score than untouched low IDs!
        absent_all = self.absent(ahead)
        low_cold = absent_all[:40]          # untouched low-ID missing experts (score == 0)
        high_hot = absent_all[-20:]         # high-ID experts we will warm then evict (score > 0)
        # Warm high_hot twice (2 steps of 10 experts each -> score > 0).
        self.step(ahead, self.rows(high_hot[:10]))
        self.step(ahead, self.rows(high_hot[10:]))
        # Now promote 156 different experts (not in low_cold and not in high_hot) via higher decode
        # hits so high_hot are evicted back to disk while keeping score > 0 (and low_cold stay 0).
        keep_pool = [e for e in range(512) if e not in set(low_cold) and e not in set(high_hot)][:160]
        for _ in range(3):
            for start in range(0, 160, 10):
                self.step(ahead, self.rows(keep_pool[start : start + 10]))

        still_absent = set(self.absent(ahead))
        hot_absent = [e for e in high_hot if e in still_absent]
        cold_absent = [e for e in low_cold if e in still_absent]
        self.assertEqual(len(hot_absent), 20, "all 20 high-ID hot experts should be absent again")
        self.assertGreaterEqual(len(cold_absent), 30, "need >24 total missing guesses to force truncation")
        # Confirm hot_absent truly have higher IDs than cold_absent and higher scores than cold_absent.
        self.assertGreater(min(hot_absent), max(cold_absent))
        scores = (ctypes.c_double * 512)()
        pager.library().ml5_scores(p.host, ahead.index, scores)
        self.assertGreater(min(scores[e] for e in hot_absent), max(scores[e] for e in cold_absent))

        # Guess cold_absent[:30] + hot_absent (50 missing experts > 24 guess slots).
        # Old ascending-ID prestage would read 0 of hot_absent; score-ranked prestage reads all 20!
        guess_list = cold_absent[:30] + hot_absent
        before_stats = pager.prestage_stats(p.host)
        calls = pager.library().ml5_read_calls(p.host)
        self.step(here, self.rows(self.resident(here)[:10]), (ahead, self.rows(guess_list)))
        self.until(lambda: pager.library().ml5_read_calls(p.host) - calls == 24 * 3)
        # Drain must wait for served and never race with the subsequent step.
        pager.library().ml5_drain(p.host)
        self.misses(p)
        self.step(ahead, self.rows(hot_absent))
        after_stats = pager.prestage_stats(p.host)
        # All 20 hot high-ID experts must have been pre-staged and complete before step(ahead)!
        self.assertEqual(after_stats[1] - before_stats[1], 20)
        self.assertEqual(after_stats[2] - before_stats[2], 20)


if __name__ == "__main__":
    unittest.main()
