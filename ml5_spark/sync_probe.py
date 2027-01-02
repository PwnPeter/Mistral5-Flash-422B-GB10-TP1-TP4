# SPDX-License-Identifier: Apache-2.0
"""Opt-in zero-overhead GPU/CPU timeline sync-gap audit probe (ML5_TRACE_SYNC_GAP=1).

When unset (default OFF), callers check the module-level ``ENABLED`` boolean and
incur zero allocations, zero CUDA events, and zero runtime overhead. Optional
settings are parsed only when enabled.

When ``ML5_TRACE_SYNC_GAP=1`` is enabled for live qualification:
- Records preallocated CUDA events strictly outside CUDA graph capture (around
  forward/replay and sample/draft publication including ``sm121.copy_suffix``;
  pre-forward input prep/H2D copy sits in inter-step gap so any H2D stall is
  visible) and drains completed samples non-blockingly via ``event.query()``.
- Retains each preceding slot's ``draft_end`` event via a dependent reference
  count until the following step's inter-step gap has been computed, so ring
  wraparound never loses gap measurements.
- Never calls ``synchronize()`` for telemetry; drops cleanly if the ring fills.
- Tracks CPU monotonic submit/sample/inter-step durations strictly separate from
  GPU event durations (never subtracting wall clock from CUDA event times) and
  maintains separate ``host_stall_count`` / ``gpu_stall_count`` counters.
- Resets inter-step gap tracking on idle/empty steps so idle periods never pollute p95.
- Optionally enables PyTorch ``torch.cuda.set_sync_debug_mode``
  (``ML5_TRACE_SYNC_DEBUG=warn|error``) around active steps to pinpoint implicit
  ``.item()`` / device-to-host syncs directly.
"""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import torch

ENABLED = os.environ.get("ML5_TRACE_SYNC_GAP", "0") == "1"
GAP_THRESHOLD_MS = float(os.environ.get("ML5_TRACE_SYNC_GAP_MS", "2.0")) if ENABLED else 2.0
LOG_EVERY = max(0, int(os.environ.get("ML5_TRACE_SYNC_LOG_EVERY", "200"))) if ENABLED else 200
SYNC_DEBUG = os.environ.get("ML5_TRACE_SYNC_DEBUG", "").strip().lower() if ENABLED else ""
NOOP_CTX = nullcontext()

_RING_SIZE = 64
_HISTORY_LIMIT = 512
_logger = logging.getLogger("ml5_spark.sync_probe")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return ordered[idx]


@dataclass
class _EventSlot:
    fwd_start: object
    fwd_end: object
    draft_end: object
    prev_slot: _EventSlot | None = None
    in_use: bool = False
    completed: bool = False
    dependents: int = 0
    epoch: int = 0


class TimelineSyncProbe:
    """Capture-safe, non-blocking GPU/CPU step timeline probe."""

    def __init__(
        self,
        *,
        ring_size: int = _RING_SIZE,
        threshold_ms: float = GAP_THRESHOLD_MS,
        log_every: int = LOG_EVERY,
        event_factory=None,
        clock_ns=None,
        is_capturing=None,
    ) -> None:
        self._ring_size = max(4, int(ring_size))
        self._threshold_ms = float(threshold_ms)
        self._log_every = max(0, int(log_every))
        self._custom_factory = event_factory is not None
        self._event_factory = event_factory or (lambda: torch.cuda.Event(enable_timing=True))
        self._clock_ns = clock_ns or time.perf_counter_ns
        self._is_capturing = is_capturing or self._default_is_capturing

        self._ring: list[_EventSlot] = []
        self._pending: deque[_EventSlot] = deque()
        self._free: deque[_EventSlot] = deque()
        self._active_slot: _EventSlot | None = None
        self._prev_slot: _EventSlot | None = None
        self._epoch: int = 0

        # CPU-only monotonic timestamps (nanoseconds) — strictly separate from GPU events.
        self._host_fwd_t0: int | None = None
        self._host_draft_t0: int | None = None
        self._host_prev_end: int | None = None
        self._active_step: bool = False

        # Completed sample windows.
        self._gpu_forward_ms: deque[float] = deque(maxlen=_HISTORY_LIMIT)
        self._gpu_sample_draft_ms: deque[float] = deque(maxlen=_HISTORY_LIMIT)
        self._gpu_step_ms: deque[float] = deque(maxlen=_HISTORY_LIMIT)
        self._gpu_inter_step_gap_ms: deque[float] = deque(maxlen=_HISTORY_LIMIT)
        self._host_submit_ms: deque[float] = deque(maxlen=_HISTORY_LIMIT)
        self._host_sample_draft_ms: deque[float] = deque(maxlen=_HISTORY_LIMIT)
        self._host_inter_step_ms: deque[float] = deque(maxlen=_HISTORY_LIMIT)

        self.samples: int = 0
        self.gpu_samples: int = 0
        self.gpu_stall_count: int = 0
        self.host_stall_count: int = 0
        self.dropped_events: int = 0
        self.skipped_capture: int = 0

    @staticmethod
    def _default_is_capturing() -> bool:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())

    def _ensure_ring(self) -> None:
        if self._ring:
            return
        for _ in range(self._ring_size):
            slot = _EventSlot(
                fwd_start=self._event_factory(),
                fwd_end=self._event_factory(),
                draft_end=self._event_factory(),
            )
            self._ring.append(slot)
            self._free.append(slot)

    def _maybe_release(self, slot: _EventSlot) -> None:
        if slot.in_use and slot.completed and slot.dependents == 0:
            slot.in_use = False
            slot.completed = False
            slot.prev_slot = None
            self._free.append(slot)

    def _release_prev_anchor(self) -> None:
        if self._prev_slot is not None:
            prev = self._prev_slot
            self._prev_slot = None
            prev.dependents -= 1
            self._maybe_release(prev)

    def _drain_completed(self) -> None:
        if self._is_capturing():
            return
        while self._pending:
            slot = self._pending[0]
            if not slot.draft_end.query():
                break
            self._pending.popleft()
            prev = slot.prev_slot
            slot.prev_slot = None
            if slot.epoch == self._epoch:
                try:
                    fwd_ms = float(slot.fwd_start.elapsed_time(slot.fwd_end))
                    sd_ms = float(slot.fwd_end.elapsed_time(slot.draft_end))
                    step_ms = float(slot.fwd_start.elapsed_time(slot.draft_end))
                    self._gpu_forward_ms.append(fwd_ms)
                    self._gpu_sample_draft_ms.append(sd_ms)
                    self._gpu_step_ms.append(step_ms)
                    self.gpu_samples += 1
                    if prev is not None and prev.draft_end.query():
                        gap_ms = float(prev.draft_end.elapsed_time(slot.fwd_start))
                        if gap_ms >= 0.0:
                            self._gpu_inter_step_gap_ms.append(gap_ms)
                            if gap_ms > self._threshold_ms:
                                self.gpu_stall_count += 1
                except RuntimeError:
                    self.dropped_events += 1
            if prev is not None:
                prev.dependents -= 1
                self._maybe_release(prev)
            slot.completed = True
            self._maybe_release(slot)

    def on_idle(self) -> None:
        """Reset inter-step continuity when no active forward runs so idle gaps never pollute p95."""
        self._abort_active()
        self._release_prev_anchor()
        self._host_prev_end = None
        if not self._is_capturing():
            self._drain_completed()

    def begin_forward(
        self,
        *,
        dummy_run: bool = False,
        is_profile: bool = False,
        num_tokens: int = 0,
        stream=None,
    ) -> None:
        """Record start of an active forward/graph-replay step (strictly outside capture)."""
        if self._is_capturing():
            self._abort_active()
            self._release_prev_anchor()
            self._host_prev_end = None
            self.skipped_capture += 1
            return
        if dummy_run or is_profile or num_tokens <= 0:
            self.on_idle()
            return

        # Clean up any unfinished prior forward step so active slots can never leak.
        if self._active_step or self._active_slot is not None:
            self._abort_active()
            self._release_prev_anchor()

        self._drain_completed()
        now = self._clock_ns()
        if self._host_prev_end is not None:
            gap_ms = (now - self._host_prev_end) / 1e6
            self._host_inter_step_ms.append(gap_ms)
            if gap_ms > self._threshold_ms:
                self.host_stall_count += 1
        self._host_fwd_t0 = now
        self._active_step = True

        # Acquire a free event slot only if CUDA is available or a test factory was injected.
        if not self._ring and (torch.cuda.is_available() or self._custom_factory):
            self._ensure_ring()
        if self._free:
            slot = self._free.popleft()
            slot.in_use = True
            slot.completed = False
            slot.dependents = 0
            slot.epoch = self._epoch
            # Hand the previous anchor's reference over to this slot so prev.draft_end
            # stays pinned until this slot computes prev.draft_end -> slot.fwd_start.
            slot.prev_slot = self._prev_slot
            self._prev_slot = None
            self._record(slot.fwd_start, stream)
            self._active_slot = slot
        else:
            if self._ring:
                self.dropped_events += 1
            self._active_slot = None
            self._release_prev_anchor()

    def end_forward(self, stream=None) -> None:
        """Record completion of forward/replay submission."""
        if not self._active_step:
            return
        if self._is_capturing():
            self._abort_active()
            return
        now = self._clock_ns()
        if self._host_fwd_t0 is not None:
            self._host_submit_ms.append((now - self._host_fwd_t0) / 1e6)
        self._host_draft_t0 = now
        if self._active_slot is not None:
            self._record(self._active_slot.fwd_end, stream)

    def end_sample_and_draft(self, stream=None) -> None:
        """Record completion of sampling, MTP propose, GPU CopySuffix, and draft publication."""
        if not self._active_step:
            return
        if self._is_capturing():
            self._abort_active()
            return
        now = self._clock_ns()
        if self._host_draft_t0 is not None:
            self._host_sample_draft_ms.append((now - self._host_draft_t0) / 1e6)
        self._host_prev_end = now
        self.samples += 1
        self._active_step = False

        if self._active_slot is not None:
            slot = self._active_slot
            self._active_slot = None
            self._record(slot.draft_end, stream)
            self._release_prev_anchor()
            slot.dependents += 1  # held by self._prev_slot for the next step's gap
            self._prev_slot = slot
            self._pending.append(slot)
        self._drain_completed()
        if self._log_every and self.samples % self._log_every == 0:
            snap = self.snapshot()
            _logger.info(
                "ML5_TRACE_SYNC_GAP samples=%d gpu_gap_p50=%.3fms gpu_gap_p95=%.3fms "
                "gpu_step_p50=%.3fms host_gap_p95=%.3fms stalls=(gpu:%d,host:%d) dropped=%d",
                snap["samples"],
                snap["gpu_inter_step_gap_p50_ms"],
                snap["gpu_inter_step_gap_p95_ms"],
                snap["gpu_step_p50_ms"],
                snap["host_inter_step_p95_ms"],
                snap["gpu_stall_count"],
                snap["host_stall_count"],
                snap["dropped_events"],
            )

    def _abort_active(self) -> None:
        self._active_step = False
        self._host_fwd_t0 = None
        self._host_draft_t0 = None
        if self._active_slot is not None:
            slot = self._active_slot
            self._active_slot = None
            prev = slot.prev_slot
            slot.prev_slot = None
            if prev is not None:
                prev.dependents -= 1
                self._maybe_release(prev)
            slot.in_use = False
            slot.completed = False
            slot.dependents = 0
            self._free.append(slot)

    @staticmethod
    def _record(event, stream) -> None:
        if stream is None:
            event.record()
        else:
            event.record(stream)

    def snapshot(self) -> dict[str, int | float]:
        """Non-blocking aggregate statistics (polls completed events via query() only)."""
        self._drain_completed()
        gpu_gap = list(self._gpu_inter_step_gap_ms)
        gpu_fwd = list(self._gpu_forward_ms)
        gpu_sd = list(self._gpu_sample_draft_ms)
        gpu_step = list(self._gpu_step_ms)
        host_sub = list(self._host_submit_ms)
        host_sd = list(self._host_sample_draft_ms)
        host_gap = list(self._host_inter_step_ms)
        return {
            "samples": self.samples,
            "gpu_samples": self.gpu_samples,
            "pending_events": len(self._pending),
            "dropped_events": self.dropped_events,
            "skipped_capture": self.skipped_capture,
            "gpu_stall_count": self.gpu_stall_count,
            "host_stall_count": self.host_stall_count,
            "stall_count": self.gpu_stall_count + self.host_stall_count,
            "threshold_ms": self._threshold_ms,
            "gpu_forward_p50_ms": _percentile(gpu_fwd, 0.50),
            "gpu_sample_draft_p50_ms": _percentile(gpu_sd, 0.50),
            "gpu_step_p50_ms": _percentile(gpu_step, 0.50),
            "gpu_inter_step_gap_p50_ms": _percentile(gpu_gap, 0.50),
            "gpu_inter_step_gap_p95_ms": _percentile(gpu_gap, 0.95),
            "gpu_inter_step_gap_max_ms": max(gpu_gap) if gpu_gap else 0.0,
            "host_submit_p50_ms": _percentile(host_sub, 0.50),
            "host_sample_draft_p50_ms": _percentile(host_sd, 0.50),
            "host_inter_step_p50_ms": _percentile(host_gap, 0.50),
            "host_inter_step_p95_ms": _percentile(host_gap, 0.95),
            "host_inter_step_max_ms": max(host_gap) if host_gap else 0.0,
        }

    def reset(self) -> None:
        """Clear accumulated telemetry safely without synchronizing pending GPU events."""
        self._epoch += 1
        self._abort_active()
        self._release_prev_anchor()
        self._host_prev_end = None
        self._gpu_forward_ms.clear()
        self._gpu_sample_draft_ms.clear()
        self._gpu_step_ms.clear()
        self._gpu_inter_step_gap_ms.clear()
        self._host_submit_ms.clear()
        self._host_sample_draft_ms.clear()
        self._host_inter_step_ms.clear()
        self.samples = 0
        self.gpu_samples = 0
        self.gpu_stall_count = 0
        self.host_stall_count = 0
        self.dropped_events = 0
        self.skipped_capture = 0
        self._drain_completed()


@contextmanager
def sync_debug_guard(mode: str | None = None, *, active: bool = True):
    """Optionally activate PyTorch CUDA sync debug mode around hot steps to pinpoint
    implicit ``.item()`` / device-to-host syncs (``ML5_TRACE_SYNC_DEBUG=warn|error``).
    Skips safely when inactive, on CPU, or during CUDA graph capture."""
    chosen = SYNC_DEBUG if mode is None else mode.strip().lower()
    if (
        not active
        or chosen not in ("warn", "error")
        or not torch.cuda.is_available()
        or torch.cuda.is_current_stream_capturing()
    ):
        yield
        return
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode(chosen)
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)


_DEFAULT_PROBE: TimelineSyncProbe | None = None


def probe() -> TimelineSyncProbe:
    global _DEFAULT_PROBE
    if _DEFAULT_PROBE is None:
        _DEFAULT_PROBE = TimelineSyncProbe()
    return _DEFAULT_PROBE
