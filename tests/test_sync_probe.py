# SPDX-License-Identifier: Apache-2.0
"""Offline tests for ML5_TRACE_SYNC_GAP=1 timeline sync probe and sglang #63533 audit invariants."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/sparknet"), str(ROOT / "tests")]

import runner  # noqa: E402
import torch  # noqa: E402

from ml5_spark import sync_probe  # noqa: E402


class _FakeEvent:
    """Deterministic non-blocking CUDA event double that forbids synchronize()."""

    def __init__(self, gpu_clock: list[float], ready_flag: list[bool], *, query_counter: list[int] | None = None) -> None:
        self._clock = gpu_clock
        self._ready = ready_flag
        self._query_counter = query_counter
        self.t_ms: float | None = None

    def record(self, stream=None) -> None:
        self.t_ms = self._clock[0]

    def query(self) -> bool:
        if self._query_counter is not None:
            self._query_counter[0] += 1
        return self._ready[0]

    def elapsed_time(self, other: _FakeEvent) -> float:
        assert self.t_ms is not None and other.t_ms is not None
        return other.t_ms - self.t_ms

    def synchronize(self) -> None:
        raise AssertionError("TimelineSyncProbe MUST NEVER call event.synchronize()")


class TimelineSyncProbeTest(unittest.TestCase):
    def test_opt_in_off_by_default_with_zero_overhead(self):
        # Default env without ML5_TRACE_SYNC_GAP=1 leaves probe off.
        self.assertFalse(sync_probe.ENABLED)
        self.assertEqual(sync_probe.SYNC_DEBUG, "")
        # Running a real Engine step with probe off never allocates a default probe.
        with mock.patch.object(sync_probe, "_DEFAULT_PROBE", None):
            engine = runner.Engine(2, overlap=False)
            engine.add("0", [11] * 24, 8)
            engine.step()
            self.assertIsNone(sync_probe._DEFAULT_PROBE)

    def test_nonblocking_event_ring_separate_clocks_and_stall_counting(self):
        gpu_ms = [100.0]
        cpu_ns = [1_000_000_000]
        ready = [False]

        def make_event():
            return _FakeEvent(gpu_ms, ready)

        p = sync_probe.TimelineSyncProbe(
            ring_size=8,
            threshold_ms=2.0,
            log_every=0,
            event_factory=make_event,
            clock_ns=lambda: cpu_ns[0],
            is_capturing=lambda: False,
        )

        # Step 1: GPU fwd 10ms, sample+draft 3ms; CPU submit 0.4ms, sample+draft 0.2ms.
        p.begin_forward(num_tokens=4)
        gpu_ms[0] += 10.0
        cpu_ns[0] += 400_000
        p.end_forward()
        gpu_ms[0] += 3.0
        cpu_ns[0] += 200_000
        p.end_sample_and_draft()

        # While ready=False, snapshot() MUST NOT block and reports pending_events=1, gpu_samples=0.
        snap_pending = p.snapshot()
        self.assertEqual(snap_pending["samples"], 1)
        self.assertEqual(snap_pending["gpu_samples"], 0)
        self.assertEqual(snap_pending["pending_events"], 1)

        # Step 2 after a 3.5 ms GPU gap (> 2.0 ms stall threshold) and 0.5 ms CPU gap.
        gpu_ms[0] += 3.5
        cpu_ns[0] += 500_000
        p.begin_forward(num_tokens=4)
        gpu_ms[0] += 10.0
        cpu_ns[0] += 400_000
        p.end_forward()
        gpu_ms[0] += 3.0
        cpu_ns[0] += 200_000
        p.end_sample_and_draft()

        # Now mark events complete -> drain harvests both steps without synchronizing.
        ready[0] = True
        snap = p.snapshot()
        self.assertEqual(snap["samples"], 2)
        self.assertEqual(snap["gpu_samples"], 2)
        self.assertEqual(snap["pending_events"], 0)
        self.assertAlmostEqual(snap["gpu_forward_p50_ms"], 10.0, places=3)
        self.assertAlmostEqual(snap["gpu_sample_draft_p50_ms"], 3.0, places=3)
        self.assertAlmostEqual(snap["gpu_step_p50_ms"], 13.0, places=3)
        self.assertAlmostEqual(snap["gpu_inter_step_gap_p50_ms"], 3.5, places=3)
        self.assertAlmostEqual(snap["host_submit_p50_ms"], 0.4, places=3)
        self.assertAlmostEqual(snap["host_sample_draft_p50_ms"], 0.2, places=3)
        self.assertAlmostEqual(snap["host_inter_step_p50_ms"], 0.5, places=3)
        self.assertEqual(snap["gpu_stall_count"], 1)
        self.assertEqual(snap["host_stall_count"], 0)
        self.assertEqual(snap["stall_count"], 1)

    def test_ring_overflow_drops_cleanly_without_sync(self):
        gpu_ms = [0.0]
        ready = [False]
        p = sync_probe.TimelineSyncProbe(
            ring_size=4,
            log_every=0,
            event_factory=lambda: _FakeEvent(gpu_ms, ready),
            clock_ns=lambda: 0,
            is_capturing=lambda: False,
        )
        for _ in range(7):
            p.begin_forward(num_tokens=2)
            gpu_ms[0] += 1.0
            p.end_forward()
            gpu_ms[0] += 1.0
            p.end_sample_and_draft()
        snap = p.snapshot()
        self.assertEqual(snap["pending_events"], 4)
        self.assertEqual(snap["dropped_events"], 3)
        self.assertEqual(snap["samples"], 7)

    def test_idle_dummy_profile_and_capture_guards(self):
        gpu_ms = [0.0]
        cpu_ns = [0]
        ready = [True]
        capturing = [False]
        p = sync_probe.TimelineSyncProbe(
            ring_size=8,
            log_every=0,
            event_factory=lambda: _FakeEvent(gpu_ms, ready),
            clock_ns=lambda: cpu_ns[0],
            is_capturing=lambda: capturing[0],
        )

        # Active step 1.
        p.begin_forward(num_tokens=4)
        gpu_ms[0] += 5.0
        cpu_ns[0] += 100_000
        p.end_forward()
        gpu_ms[0] += 2.0
        cpu_ns[0] += 100_000
        p.end_sample_and_draft()

        # Long 500 ms idle pause + empty/dummy/profile calls MUST reset inter-step baseline.
        gpu_ms[0] += 500.0
        cpu_ns[0] += 500_000_000
        p.on_idle()
        p.begin_forward(dummy_run=True, num_tokens=4)
        p.begin_forward(is_profile=True, num_tokens=4)
        p.begin_forward(num_tokens=0)

        # Capture-in-progress step MUST be skipped and counted.
        capturing[0] = True
        p.begin_forward(num_tokens=4)
        p.end_forward()
        p.end_sample_and_draft()
        capturing[0] = False

        # Active step 2 after idle -> MUST NOT record the 500 ms idle wait as a gap!
        p.begin_forward(num_tokens=4)
        gpu_ms[0] += 5.0
        cpu_ns[0] += 100_000
        p.end_forward()
        gpu_ms[0] += 2.0
        cpu_ns[0] += 100_000
        p.end_sample_and_draft()

        snap = p.snapshot()
        self.assertEqual(snap["samples"], 2)
        self.assertEqual(snap["skipped_capture"], 1)
        self.assertEqual(snap["gpu_inter_step_gap_max_ms"], 0.0)
        self.assertEqual(snap["host_inter_step_max_ms"], 0.0)
        self.assertEqual(snap["stall_count"], 0)

    def test_reset_with_pending_events_invalidates_prior_epoch_without_blocking(self):
        gpu_ms = [0.0]
        ready = [False]
        p = sync_probe.TimelineSyncProbe(
            ring_size=8,
            log_every=0,
            event_factory=lambda: _FakeEvent(gpu_ms, ready),
            clock_ns=lambda: 0,
            is_capturing=lambda: False,
        )
        p.begin_forward(num_tokens=4)
        gpu_ms[0] += 8.0
        p.end_forward()
        gpu_ms[0] += 2.0
        p.end_sample_and_draft()
        self.assertEqual(p.snapshot()["pending_events"], 1)

        # Reset while event is still in flight -> non-blocking, clears counts.
        p.reset()
        ready[0] = True
        snap = p.snapshot()
        # Drains the old slot back to free pool without attributing it to the new epoch.
        self.assertEqual(snap["pending_events"], 0)
        self.assertEqual(snap["gpu_samples"], 0)
        self.assertEqual(snap["samples"], 0)

    def test_ring_wraparound_retains_prev_anchor_and_never_drops_gaps(self):
        """Regression test (Astra P2-8): 4-slot wraparound over 6 active steps records
        ALL 5/5 GPU inter-step gaps with 0 dropped events."""
        gpu_ms = [0.0]
        ready = [True]
        p = sync_probe.TimelineSyncProbe(
            ring_size=4,
            threshold_ms=2.0,
            log_every=0,
            event_factory=lambda: _FakeEvent(gpu_ms, ready),
            clock_ns=lambda: 0,
            is_capturing=lambda: False,
        )
        for i in range(6):
            if i > 0:
                gpu_ms[0] += 1.25  # 1.25 ms inter-step gap every step
            p.begin_forward(num_tokens=4)
            gpu_ms[0] += 5.0
            p.end_forward()
            gpu_ms[0] += 1.5
            p.end_sample_and_draft()
        snap = p.snapshot()
        self.assertEqual(snap["samples"], 6)
        self.assertEqual(snap["gpu_samples"], 6)
        self.assertEqual(snap["dropped_events"], 0)
        self.assertEqual(len(p._gpu_inter_step_gap_ms), 5)
        self.assertAlmostEqual(snap["gpu_inter_step_gap_p50_ms"], 1.25, places=3)

    def test_capture_never_queries_events_and_midstep_reset_or_reentry_never_leaks_slots(self):
        """Regression tests (Astra P2-7):
        - Captured dummy step NEVER calls event.query().
        - reset() mid-active-step returns slot cleanly to _free (0 slot leak).
        - Back-to-back begin_forward without end_sample_and_draft leaks 0 slots."""
        gpu_ms = [0.0]
        ready = [False]
        queries = [0]
        capturing = [False]
        p = sync_probe.TimelineSyncProbe(
            ring_size=4,
            log_every=0,
            event_factory=lambda: _FakeEvent(gpu_ms, ready, query_counter=queries),
            clock_ns=lambda: 0,
            is_capturing=lambda: capturing[0],
        )
        # Put 1 pending event in the ring.
        p.begin_forward(num_tokens=4)
        p.end_forward()
        p.end_sample_and_draft()
        queries[0] = 0

        # Captured dummy/idle calls MUST NEVER query pending events!
        capturing[0] = True
        p.begin_forward(dummy_run=True, num_tokens=4)
        p.on_idle()
        p.snapshot()
        self.assertEqual(queries[0], 0)
        capturing[0] = False

        # Astra New P2: a 500 ms capture pause between two active steps MUST clear prior
        # timing anchors so neither GPU nor host inter-step gap is contaminated!
        ready[0] = True
        p.snapshot()
        p.reset()
        cpu_ns = [1_000_000]
        p._clock_ns = lambda: cpu_ns[0]
        p.begin_forward(num_tokens=4)
        gpu_ms[0] += 5.0
        cpu_ns[0] += 100_000
        p.end_forward()
        gpu_ms[0] += 1.0
        cpu_ns[0] += 100_000
        p.end_sample_and_draft()
        capturing[0] = True
        gpu_ms[0] += 501.0
        cpu_ns[0] += 501_000_000
        p.begin_forward(num_tokens=4)
        p.end_forward()
        p.end_sample_and_draft()
        capturing[0] = False
        p.begin_forward(num_tokens=4)
        gpu_ms[0] += 5.0
        cpu_ns[0] += 100_000
        p.end_forward()
        gpu_ms[0] += 1.0
        cpu_ns[0] += 100_000
        p.end_sample_and_draft()
        snap_cap = p.snapshot()
        self.assertEqual(snap_cap["gpu_inter_step_gap_max_ms"], 0.0)
        self.assertEqual(snap_cap["host_inter_step_max_ms"], 0.0)
        self.assertEqual(snap_cap["stall_count"], 0)
        self.assertEqual(len(p._free), 3)  # 1 held by _prev_slot anchor
        p.reset()
        self.assertEqual(len(p._free), 4)

        # Back-to-back begin_forward without end_sample_and_draft aborts cleanly with 0 leaks.
        p.begin_forward(num_tokens=4)
        self.assertEqual(len(p._free), 3)
        p.begin_forward(num_tokens=4)
        self.assertEqual(len(p._free), 3)
        # reset() mid-active-step returns active slot cleanly!
        p.reset()
        self.assertEqual(len(p._free), 4)
        self.assertIsNone(p._active_slot)

    def test_sync_debug_guard_toggles_and_restores_mode(self):
        calls = []
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            mock.patch.object(torch.cuda, "get_sync_debug_mode", return_value=0),
            mock.patch.object(torch.cuda, "set_sync_debug_mode", side_effect=calls.append),
        ):
            with sync_probe.sync_debug_guard("error"):
                pass
        self.assertEqual(calls, ["error", 0])

        # Capture-in-progress or empty/inactive mode is a complete no-op.
        calls.clear()
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            mock.patch.object(torch.cuda, "set_sync_debug_mode", side_effect=calls.append),
        ):
            with sync_probe.sync_debug_guard("error"):
                pass
        self.assertEqual(calls, [])

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            mock.patch.object(torch.cuda, "set_sync_debug_mode", side_effect=calls.append),
        ):
            with sync_probe.sync_debug_guard(""):
                pass
            with sync_probe.sync_debug_guard("error", active=False):
                pass
        self.assertEqual(calls, [])

    def test_model_runner_invokes_probe_hooks_and_debug_guard_when_enabled(self):
        """Real patched GPUModelRunner invokes probe hooks and sync_debug_guard when enabled."""
        p = sync_probe.TimelineSyncProbe(ring_size=8, log_every=0, is_capturing=lambda: False)
        guard_calls = []
        orig_guard = sync_probe.sync_debug_guard

        def spy_guard(mode=None, *, active=True):
            guard_calls.append(active)
            return orig_guard(mode, active=active)

        with (
            mock.patch.object(sync_probe, "ENABLED", True),
            mock.patch.object(sync_probe, "SYNC_DEBUG", "warn"),
            mock.patch.object(sync_probe, "_DEFAULT_PROBE", p),
            mock.patch.object(sync_probe, "sync_debug_guard", side_effect=spy_guard),
        ):
            engine = runner.Engine(2, overlap=False)
            engine.add("0", [11] * 24, 8)
            engine.step()
            engine.draft()
        self.assertEqual(p.snapshot()["samples"], 1)
        self.assertTrue(any(guard_calls))


class Sglang63533SharedExpertAuditTest(unittest.TestCase):
    """Verify sglang #63533 is N/A on Flash 422B: separate dense TP-sharded shared experts,
    zero EP fused shared-expert slot dispatcher, untouched reduction order."""

    def test_mistral_latent_moe_uses_separate_dense_shared_experts_not_ep_fused_slots(self):
        from vllm.models.mistral.mistral_large5.nvidia import moe as ml5_moe

        moe_src = Path(ml5_moe.__file__).read_text()
        self.assertIn("self.shared_experts = ClampedReLU2FeedForward(", moe_src)
        self.assertNotIn("StandardDispatcher", moe_src)
        self.assertNotIn("num_fused_shared_experts", moe_src)
        self.assertNotIn("has_per_rank_fused_shared_slots", moe_src)

        # Verify launcher never enables EP or fused shared-expert slots across TP1..TP4.
        from ml5_spark import launch
        from test_launch import planned

        for layout in ("abdc", "abd", "ab", "a"):
            nodes = launch.load_nodes(layout)
            cmd, env = launch.rank_command(nodes, nodes[0], planned())
            self.assertNotIn("--enable-expert-parallel", cmd)
            self.assertEqual(env["VLLM_ML5_OVERLAP_SHARED_EXPERTS"], "1")


if __name__ == "__main__":
    unittest.main()
