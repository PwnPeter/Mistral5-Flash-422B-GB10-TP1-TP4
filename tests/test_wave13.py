# SPDX-License-Identifier: Apache-2.0
"""Wave 13 paging and scheduling contracts. Real Linux rings, host CUDA shim, no device."""
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import test_pager as fixture
import torch
from cpu_pager import pager

from ml5_spark import depth


class Traffic(unittest.TestCase):
    """Compare posts, physical bytes, staging lifetimes and cache-drop spans."""
    open, step, absent = fixture.Pager.open, fixture.Pager.step, fixture.Pager.absent
    check_slots, misses = fixture.Pager.check_slots, fixture.Pager.misses

    def test_one_step_of_recency_stops_alternating_cold_routes_evicting_each_other(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.store = fixture.Store(Path(directory))
        for backend in ("pread", "uring"):
            with self.subTest(backend=backend), mock.patch.dict(os.environ, ML5_PAGER_IO=backend):
                p = self.open(120, 144)
                layer = p.layers[1]
                hot = [i for i, slot in enumerate(layer.table.tolist()) if slot >= 0]
                # Give the resident set an old frequency advantage. A
                # scan of all 120 must leave enough victims for either route.
                for _ in range(4):
                    self.step(layer, torch.tensor(hot, dtype=torch.int32).reshape(12, 10))
                cold = self.absent(layer)
                posts, demand, _, _ = pager.decode_stats(p.host)
                self.misses(p)
                for i, expected in enumerate((8, 8, 0, 0, 0, 0)):
                    start = 8 * (i % 2)
                    ids = hot[:12] + cold[start:start + 8]
                    self.step(layer, torch.tensor(ids, dtype=torch.int32).reshape(2, 10), ahead=True)
                    self.assertEqual(self.misses(p), (expected, expected * self.store.stride))
                self.assertEqual(pager.decode_stats(p.host)[:2], (posts + 6, demand + 16 * self.store.stride))

    def test_full_width_uses_sq_depth_and_still_accepts_an_explicit_window(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.store = fixture.Store(Path(directory))
        # The host shim builds the reader with 32 KiB pieces.
        for tokens, configured, expected in ((8, None, 0), (12, None, 24 * 32768),
                                              (8, "4", 4 << 20), (12, "0", 0)):
            with (self.subTest(tokens=tokens, window=configured),
                  mock.patch.dict(os.environ, ML5_PAGER_IO="uring", ML5_PAGER_STEP_TOKENS=str(tokens))):
                os.environ.pop("ML5_PAGER_DECODE_MIB", None)
                if configured is not None:
                    os.environ["ML5_PAGER_DECODE_MIB"] = configured
                p = self.open()
                self.assertEqual(pager.decode_stats(p.host)[3], expected)
                layer = p.layers[1]
                ids = torch.tensor(self.absent(layer)[:20], dtype=torch.int32).reshape(2, 10)
                self.step(layer, ids)
                self.assertEqual(pager.decode_stats(p.host)[:2], (1, 20 * self.store.stride))

    def wait_drops(self, p, expected):
        # Completion is visible before the final advisory cache eviction.
        deadline = time.monotonic() + 2
        while pager.decode_stats(p.host)[2] < expected and time.monotonic() < deadline:
            time.sleep(.001)
        self.assertEqual(pager.decode_stats(p.host)[2], expected)

    def test_both_buffered_backends_drop_contiguous_batches_once_and_exclude_gaps(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.store = fixture.Store(Path(directory))
        lib = pager.library()
        lib.shim_reject_direct(1)
        self.addCleanup(lib.shim_reject_direct, 0)
        for backend in ("pread", "uring"):
            with self.subTest(backend=backend), mock.patch.dict(os.environ, ML5_PAGER_IO=backend):
                p = self.open()
                layer = p.layers[1]
                self.assertTrue(lib.ml5_buffered(p.host))
                for ids, expected in (([2, 3, 4, 5], 1), ([2, 4, 6, 8], 4)):
                    drops = pager.decode_stats(p.host)[2]
                    [(lane, group)] = list(pager.Batches(p, layer.index, ids))
                    self.wait_drops(p, drops + expected)
                    records = self.store.records[layer.number]
                    actual = p.staging.view(-1, p.stride)[lane.start:lane.start + len(group), :records.shape[1]]
                    self.assertTrue(torch.equal(actual, records[ids]))

    def test_wide_hits_still_split_tiny_miss_sets_and_drop_each_record_once(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.store = fixture.Store(Path(directory))
        with mock.patch.dict(os.environ, ML5_PAGER_IO="uring", ML5_PAGER_RINGS="2", ML5_PAGER_QD="64"):
            p = self.open()
        layer = p.layers[1]
        lib = pager.library()
        lib.shim_reject_direct(1)
        self.addCleanup(lib.shim_reject_direct, 0)
        self.misses(p)
        for misses in (1, 2, 1, 2):
            hot = [i for i, slot in enumerate(layer.table.tolist()) if slot >= 0]
            ids = self.absent(layer)[:misses] + hot[:40 - misses]
            before, drops = pager.ring_stats(p.host), pager.decode_stats(p.host)[2]
            self.step(layer, torch.tensor(ids, dtype=torch.int32).reshape(4, 10), ahead=True)
            after = pager.ring_stats(p.host)
            self.assertEqual(after[0] - before[0], 1)
            self.assertEqual(sum(after[3:]) - sum(before[3:]), 10 * misses)
            self.assertEqual(self.misses(p), (misses, misses * self.store.stride))
            self.wait_drops(p, drops + misses)

    def test_refill_waits_for_scatter_then_posts_before_reusing_a_ready_word(self):
        waiting, release = threading.Event(), threading.Event()
        log = []

        def scatter():
            waiting.set()
            if not release.wait(5):
                raise TimeoutError("scatter never retired")

        def post(host, layer, ids, count, start):
            log.append(("read", start, list(ids)))

        with (ThreadPoolExecutor(1) as planner, mock.patch.object(pager, "library") as library):
            library.return_value.ml5_read_batch.side_effect = post
            library.return_value.ml5_wait.side_effect = lambda host, start: log.append(("wait", start))
            owner = SimpleNamespace(host=None, lanes=[pager.Lane(80)], cursor=0, planner=planner)
            batches = pager.Batches(owner, 4, range(65))
            stream = iter(batches)
            lane, _ = next(stream)
            try:
                batches.refill(lane, SimpleNamespace(synchronize=scatter))
                self.assertTrue(waiting.wait(2))
                self.assertEqual(log, [("read", 80, list(range(64))), ("wait", 80)])
            finally:
                release.set()
            self.assertEqual(list(stream), [(lane, (64,))])
            self.assertEqual(log[2:], [("read", 80, [64]), ("wait", 80)])

    def test_refill_failure_never_consumes_the_previous_generation(self):
        with (ThreadPoolExecutor(1) as planner, mock.patch.object(pager, "library") as library):
            owner = SimpleNamespace(host=None, lanes=[pager.Lane(80)], cursor=0, planner=planner)
            batches = pager.Batches(owner, 4, range(65))
            stream = iter(batches)
            lane, _ = next(stream)
            batches.refill(lane, SimpleNamespace(synchronize=mock.Mock(side_effect=RuntimeError("copy failed"))))
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                next(stream)
            library.return_value.ml5_wait.assert_called_once_with(None, 80)


class PagedDepth(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ, ML5_EXPERT_STORE="/packs", ML5_PAGER_TP="2", ML5_PAGER_IO="pread"))
        self.enterContext(mock.patch.multiple(depth, MIN_DEPTH=1, LANES=True, EXPLORE=256, TP1_TRIALS=None))
        self.now = 0.
        self.enterContext(mock.patch.object(depth, "perf_counter", lambda: self.now))
        self.control = depth.DepthController([3], .2)

    def finish(self, width, drafts, cost):
        self.now += cost
        self.control.finished([drafts + 1] * width)

    def test_c4_period_and_bounded_prices_are_independent_of_c1(self):
        for _ in range(13):
            self.finish(1, 1, 1.)
        for k in (1, 1, 1, 2, 2, 2):
            self.assertEqual(self.control.plan(2, dict.fromkeys("abcd", 2)), k)
            self.finish(4, k, 1. if k == 1 else 1.05)
        for _ in range(6):
            self.finish(4, 2, 1.45)
        self.assertAlmostEqual(self.control.seconds[4, 2], 1.45 - .4 * (31 / 32)**6)
        self.assertEqual(self.control.plan(2, dict.fromkeys("abcd", 2)), 2)
        for _ in range(247):
            self.finish(4, 2, 1.)
        self.assertEqual(self.control.explore(range(1, 3), 4), 1)
        self.assertEqual(self.control.clocks, {1: 13, 4: 259})

    def test_intervening_c1_work_does_not_expire_recent_c4_trials(self):
        for k in (1, 2):
            for _ in range(3):
                self.finish(4, k, 1.)
        for _ in range(512):
            self.finish(1, 2, 1.)
        self.assertIsNone(self.control.explore(range(1, 3), 4))
        self.assertEqual(self.control.timed[4, 1], 3)
        self.assertEqual(self.control.timed[4, 2], 6)


if __name__ == "__main__":
    unittest.main()
