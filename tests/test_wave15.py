# SPDX-License-Identifier: Apache-2.0
"""Topology boundaries, asynchronous draft retirement and native reader regression tests."""
import ctypes
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cpu_pager
import test_pager as fixture
import torch
from test_launch import launch, planned

from ml5_spark import depth, pager

ROOT = Path(__file__).resolve().parents[1]
FOUR = dict.fromkeys("abcd", 3)


class Scheduling(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.enterContext(mock.patch.object(depth, "perf_counter", lambda: self.now))
        self.enterContext(mock.patch.dict(os.environ, ML5_EXPERT_STORE="", ML5_PAGER_TP=""))
        self.enterContext(mock.patch.multiple(depth, MIN_DEPTH=2, TP1_TRIALS=None, EXPLORE=0))

    def retire(self, c, n, k, interval, steps=1):
        for _ in range(steps):
            self.now += interval
            c.finished([k + 1] * n)

    def test_only_c1_gets_a_bounded_probe_on_both_resident_planners(self):
        for tp in (3, 4):
            with mock.patch.multiple(depth, LANES=tp == 4, PACKED=tp == 4, LONG_COST=.105 if tp == 3 else .10):
                for price, expected in ((1.08, 3), (1.17, 2)):
                    c = depth.DepthController([3], launch.DEPTH_COST[tp])
                    for _ in range(3):
                        self.assertEqual(c.plan(3, {"a": 3}), 2)
                        self.retire(c, 1, 2, 1.)
                    self.assertIsNone(c.explore(range(2, 4), 1))
                    self.assertEqual(c.plan(2, {"a": 3}), 2)
                    # A second client arrives while the C1 calibration is pending.
                    with mock.patch.object(c, "_resident_probe", side_effect=AssertionError("wide probe")):
                        for n in (2, 3, 4, 8):
                            ids = dict.fromkeys(map(str, range(n)), 3)
                            for _ in range(10):
                                self.assertEqual(c.plan(3, ids), 2)
                                self.retire(c, n, 2, 1.)
                            self.assertIsNone(c.seconds.get((n, 3)))
                        self.assertEqual(c.plan(3, FOUR, dict.fromkeys(FOUR, 1024)), 3)
                    self.assertEqual(c._resident_tries, 0)
                    for _ in range(3):
                        self.assertEqual(c.plan(3, {"a": 3}), 3)
                        self.retire(c, 1, 3, price)
                    c.new_batch()
                    self.assertEqual(c.plan(3, {"b": 3}), expected)
                    self.assertAlmostEqual(c.seconds[1, 3], price)
                    self.assertEqual(c._resident_tries, 3)
                    # C4 can still earn K3 from verified work as in the seed.
                    self.assertEqual(c.plan(3, FOUR), 2)
                    for _ in range(60):
                        for key in FOUR:
                            c.observe(2, 2, key)
                    self.assertEqual(c.plan(3, FOUR), 3)

    def test_missing_retirements_cannot_force_k3_forever_or_override_fixed_schedules(self):
        c = depth.DepthController([3], .12)
        self.retire(c, 1, 2, 1., 3)
        self.assertEqual([c.choose(3, 1) for _ in range(10)], [3] * 6 + [2] * 4)
        c.new_batch()
        self.assertEqual(c.choose(3, 1), 2)
        self.assertIsNone(c._resident_probe(range(2, 4), 4))
        for limit in (0, 1, 2):
            self.assertEqual(c.choose(limit, 1), limit)
        c = depth.DepthController([3], .12)
        self.retire(c, 1, 2, 1., 3)
        c.seconds[1, 3] = 1.17
        self.assertEqual(c.choose(3, 1), 2)
        self.assertEqual(c._resident_tries, 0)
        with mock.patch.object(depth, "EXPLORE", 256):
            c = depth.DepthController([3], .12)
            self.retire(c, 1, 2, 1., 3)
            self.assertIsNone(c._resident_probe(range(2, 4), 1))

    def paged(self, tp, reader):
        os.environ.update(ML5_EXPERT_STORE="/packs", ML5_PAGER_TP=str(tp), ML5_PAGER_IO=reader)
        self.enterContext(mock.patch.multiple(depth, MIN_DEPTH=1, LANES=True, PACKED=True, EXPLORE=256,
                                              TP1_TRIALS="0" if tp == 1 else None))
        return depth.DepthController([3, 3, 3, 2], .2)

    def test_only_tp2_thread_c4_reprices_after_seven_sustained_samples(self):
        for tp, backend in ((2, "pread"), (2, "uring"), (3, "pread"), (3, "uring")):
            c = self.paged(tp, backend)
            self.retire(c, 4, 1, 1., 3)
            self.retire(c, 4, 2, 1.05, 3)
            self.retire(c, 4, 2, 1.45, 6)
            self.assertAlmostEqual(c.seconds[4, 2], 1.45 - .4 * (31 / 32)**6)
            self.assertEqual(c.plan(2, FOUR), 2)
            self.retire(c, 4, 2, 1.45)
            if (tp, backend) != (2, "pread"):
                self.assertAlmostEqual(c.seconds[4, 2], 1.45 - .4 * (31 / 32)**7)
                self.assertEqual(c.plan(2, FOUR), 2)
                continue
            self.assertAlmostEqual(c.seconds[4, 2], 1.45)
            self.assertEqual(c.plan(2, FOUR), 1)
            self.retire(c, 4, 1, 1., 31)
            self.retire(c, 1, 2, .5, 400)
            self.assertEqual(c.plan(2, FOUR), 1)
            self.retire(c, 4, 1, 1.)
            for _ in range(3):
                self.assertEqual(c.plan(2, FOUR), 2)
                self.retire(c, 4, 2, 1.05)
            self.assertAlmostEqual(c.seconds[4, 2], 1.05)
            self.assertFalse(c._refresh)

    def test_uring_cold_to_warm_retry_requires_tp2_c4_and_comparable_intervals(self):
        for tp, n in ((3, 4), (2, 1), (2, 4)):
            c = self.paged(tp, "uring")
            self.retire(c, n, 1, .18, 3)
            self.retire(c, n, 2, .28, 3)
            eligible = (tp, n) == (2, 4)
            self.assertAlmostEqual(c.relative_time(1, n), .65 if eligible else .18 / .28)
            if not eligible:
                self.assertFalse(c._peer_ref)
                continue
            self.retire(c, 4, 1, .12, 23)
            self.assertIsNone(c.explore(range(1, 3), 4))
            self.retire(c, 4, 1, .12, 15)
            for _ in range(3):
                self.assertEqual(c.plan(2, FOUR), 2)
                self.retire(c, 4, 2, .135)
            self.assertAlmostEqual(c.seconds[4, 2], .135)
            self.assertIsNone(c.explore(range(1, 3), 4))
            self.assertEqual(c.plan(2, FOUR), 2)

    def test_packed_challenger_is_private_to_the_pair_and_measured_time_can_veto(self):
        for tp in (2, 3):
            c = self.paged(tp, "pread")
            with mock.patch.object(depth, "EXPLORE", 0):
                c.plan(2, FOUR)
                c.seconds.update({(4, 1): 1., (4, 2): 1.14})
                for key, lane in c.lanes.items():
                    lane.first, lane.again = .99, .46 if key in "ac" else .01
                with mock.patch.object(depth, "PACKED", False):
                    self.assertEqual(c.plan(2, FOUR), 1)
                self.assertEqual(c.plan(2, FOUR), 2 if tp == 2 else 1)
                self.assertEqual(c.trim, {"b", "d"} if tp == 2 else set())
                c.packed_seconds[4, 2, 2] = 1.14
                self.assertEqual(c.plan(2, FOUR), 1)
                self.assertFalse(c.trim)

    def test_launcher_uses_actual_tp_even_for_the_paged_triangle_profile(self):
        for layout, optional in (("a", False), ("ab", False), ("abd", True), ("abd", False), ("abdc", False)):
            nodes = launch.load_nodes(layout)
            for node in nodes:
                _, env = launch.rank_command(nodes, node, planned(paged_tp3=optional))
                if optional or len(nodes) <= 2:
                    self.assertEqual(int(env["ML5_PAGER_TP"]), len(nodes))
                    self.assertEqual(env["ML5_PAGER_IO"], "pread")
                else:
                    self.assertNotIn("ML5_PAGER_TP", env)
        for reader in ("pread", "uring"):
            c = self.paged(1, reader)
            for n in (1, 2, 3, 4):
                self.retire(c, n, 1, 1., 20)
                self.assertEqual(c.plan(3, dict.fromkeys(range(n), 2)), 1)
            self.assertFalse(c.pair or c._peer_ref or c._refresh or c._resident_tries)


class NativeReader(unittest.TestCase):
    open, step, absent = fixture.Pager.open, fixture.Pager.step, fixture.Pager.absent
    check_slots, misses = fixture.Pager.check_slots, fixture.Pager.misses

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.store = fixture.Store(cls.root)
        pack = cls.store.path.with_suffix(".json")
        pack.write_text(json.dumps(json.loads(pack.read_text()) | {"tp": 2}))
        # Exercise the shipped DSO split using the real host reader and
        # only a CPU replacement for device kernels. No alternate loader.
        cpu_pager._compile(directory.name)
        result = subprocess.run(["bash", ROOT / "csrc/build_tp2.sh", cls.root, "-DPIECE_BYTES=32768u"],
                                capture_output=True, text=True, check=True)
        if "offset" in result.stdout or "fuzz" in result.stdout:
            raise AssertionError(result.stdout)

    def setUp(self):
        self.enterContext(mock.patch.object(pager, "__file__", str(self.root / "pager.py")))
        self.enterContext(mock.patch.dict(os.environ, ML5_PAGER_TP="2", ML5_PAGER_STEP_TOKENS="12"))
        os.environ.pop("ML5_PAGER_LIB", None)
        pager.library.cache_clear()
        self.addCleanup(pager.library.cache_clear)

    def test_shared_device_entry_points_and_distinct_host_readers(self):
        handles = {}
        for tp in (1, 2, 3):
            os.environ["ML5_PAGER_TP"] = str(tp)
            pager.library.cache_clear()
            lib = pager.library()
            handles[tp] = tuple(ctypes.cast(getattr(lib, name), ctypes.c_void_p).value
                                for name in ("ml5_post", "ml5_fill", "ml5_copy", "ml5_open"))
        self.assertEqual(handles[1], handles[3])
        self.assertEqual(handles[1][:3], handles[2][:3])
        self.assertNotEqual(handles[1][-1], handles[2][-1])
        with self.assertRaisesRegex(ValueError, "TP degree"):
            pager.Pager(self.store.path, 1., 1., torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "TP degree"):
            pager._layout_id({"tp": 2}, 1.)

    def test_tp2_prefill_repeats_the_seed_slot_and_io_trace_on_both_readers(self):
        # A dense scan, repeats across the 16K boundary and a skewed
        # prompt exercise both bulk read-ahead and native promotion.
        dense = fixture.some_experts(400)
        sparse = fixture.some_experts(32, range(256, 320))
        chunks = [dense, dense, sparse.repeat(512, 1), sparse.repeat(288, 1)]
        for reader in ("pread", "uring"):
            traces = []
            for name in ("libml5_pager.so", "libml5_pager_tp2.so"):
                with mock.patch.dict(os.environ, ML5_PAGER_IO=reader, ML5_PAGER_LIB=str(self.root / name)):
                    pager.library.cache_clear()
                    p = self.open(156, 144)
                    layer = p.layers[-1]
                    self.misses(p)
                    trace = []
                    try:
                        for ids in chunks:
                            layer.prefetch(ids)
                            self.step(layer, ids)
                            trace.append((self.misses(p), layer.table.tolist()))
                        traces.append(trace)
                    finally:
                        p.close()
            self.assertEqual(traces[0], traces[1], reader)

    def warm(self, reader):
        os.environ["ML5_PAGER_IO"] = reader
        p = self.open(120, 144)
        layer = p.layers[1]
        hot = [e for e, slot in enumerate(layer.table.tolist()) if slot >= 0]
        for _ in range(4):
            self.step(layer, torch.tensor(hot, dtype=torch.int32).reshape(12, 10))
        self.misses(p)
        return layer, hot, self.absent(layer)

    def test_three_and_four_group_cycles_and_full_table_replacement(self):
        for reader in ("pread", "uring"):
            for period in (3, 4):
                layer, hot, cold = self.warm(reader)
                for step in range(3 * period):
                    i = 7 * (step % period)
                    ids = hot[:33] + cold[i:i + 7]
                    self.step(layer, torch.tensor(ids, dtype=torch.int32).reshape(4, 10), ahead=True)
                    expected = 7 if step < period else 0
                    self.assertEqual(self.misses(layer.pager), (expected, expected * self.store.stride))
                self.step(layer, torch.tensor(self.absent(layer)[:120], dtype=torch.int32).reshape(12, 10))
                self.assertEqual(self.misses(layer.pager), (120, 120 * self.store.stride))

    def test_uring_protects_overlapping_wide_sets_and_hit_only_posts_expire_them(self):
        layer, hot, cold = self.warm("uring")
        # A 50-expert step exceeds S/3. Two overlapping sets use 70 <= 2S/3.
        for i, count in ((0, 20), (20, 20), (0, 0), (20, 0)):
            ids = hot[:30] + cold[i:i+20]
            self.step(layer, torch.tensor(ids, dtype=torch.int32).reshape(5, 10))
            self.assertEqual(self.misses(layer.pager)[0], count)
        for _ in range(4):
            self.step(layer, torch.tensor(hot[:20], dtype=torch.int32).reshape(2, 10))
        self.step(layer, torch.tensor(cold[40:80], dtype=torch.int32).reshape(4, 10))
        self.assertTrue(set(cold[:40]).issubset(self.absent(layer)))

    def test_partial_words_and_victim_bounds_across_scans(self):
        # Straddle both protection limits, including a non-divisible slot
        # count. Check bytes in every slot and the routed result every time.
        for reader in ("pread", "uring"):
            os.environ["ML5_PAGER_IO"] = reader
            for slots in (120, 121, 156, 330):
                p = self.open(slots, 144)
                try:
                    layer = p.layers[0]
                    gen = torch.Generator().manual_seed(slots)
                    for turn in range(64):
                        if turn in (16, 48):
                            scan = torch.arange(640, dtype=torch.int32).remainder(512).reshape(-1, 10)
                            self.step(layer, scan)
                        limit = slots // 3 if turn % 2 else 2 * slots // 3
                        width = min(120, limit + (turn // 2) % 3 - 1)
                        pool = torch.randperm(512, generator=gen, dtype=torch.int32)[:width]
                        ids = pool[torch.arange(120) % width].reshape(12, 10)
                        self.step(layer, ids, ahead=turn % 2 == 0)
                        self.misses(p)
                        self.step(layer, ids)
                        self.assertEqual(self.misses(p), (0, 0), (reader, slots, turn))
                finally:
                    p.close()


if __name__ == "__main__":
    unittest.main()
