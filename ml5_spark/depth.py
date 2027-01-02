# SPDX-License-Identifier: Apache-2.0
"""Pick the number of MTP drafts for the next step from how recent drafts fared and what they cost.

Each draft makes a step about 12–14% longer under the resident priors. Prose accepts the third a quarter of the time, which does not pay for
it; code and JSON often do. With several users, or experts on a drive, prose may not even pay for the second. How much longer
a step really gets depends on the number of Sparks and users and on how many experts their texts share, so every depth is
timed as it is used. The verification stays exact, because the depth depends only on steps already decoded, never on the
drafts it applies to.

VLLM_ML5_ADAPTIVE_DEPTH=1    use it; it chooses from one draft up to what vLLM's own schedule,
                             `num_speculative_tokens_per_batch_size`, has for the number of requests.
VLLM_ML5_DEPTH_COST=0.19     step time of one more draft, relative to a two-draft step, until both have been timed.
VLLM_ML5_LONG_DEPTH_COST     separate third-draft prior for four long resident prompts (0 disables).
VLLM_ML5_MIN_DEPTH=2         avoid single-draft graphs.
VLLM_ML5_LANE_DEPTH=1        keep histories by active request and respect the same floor on every lane.
VLLM_ML5_PACKED_VERIFY=1     check fewer drafts on weak lanes when the measured cost warrants it.
VLLM_ML5_TP1_TRIALS=0       stay at one on TP1. With 1, trial two and conditionally three at C1.
VLLM_ML5_DEPTH_EXPLORE=256   every so many steps, run each depth for a few steps in a row (0, the default, never).
VLLM_ML5_DEPTH_HYSTERESIS=1  require a small switch margin when changing between two already-timed depths.

Paged ranks sample only missing or stale prices, on separate clocks by concurrency.
Resident ranks keep their two-draft floor. Only a single stream can calibrate the third draft at startup.
Standalone promotion requires a completed pair of timing windows and a 3% yield/time advantage.
"""

from __future__ import annotations

import json
import os
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

ENABLED = os.environ.get("VLLM_ML5_ADAPTIVE_DEPTH", "0") == "1"
DEPTH_COST = float(os.environ.get("VLLM_ML5_DEPTH_COST", "0.19"))
LONG_COST = float(os.environ.get("VLLM_ML5_LONG_DEPTH_COST", "0"))
LANES = os.environ.get("VLLM_ML5_LANE_DEPTH") == "1"
PACKED = os.environ.get("VLLM_ML5_PACKED_VERIFY") == "1"
HYSTERESIS = os.environ.get("VLLM_ML5_DEPTH_HYSTERESIS", "1") == "1"
_HYSTERESIS_MARGIN = 1.015
MIN_DEPTH = int(os.environ.get("VLLM_ML5_MIN_DEPTH", "1"))
if MIN_DEPTH not in (1, 2):
    raise ValueError("VLLM_ML5_MIN_DEPTH must be 1 or 2")
EXPLORE = int(os.environ.get("VLLM_ML5_DEPTH_EXPLORE", "0"))
TP1_TRIALS = os.environ.get("VLLM_ML5_TP1_TRIALS")
if TP1_TRIALS not in (None, "0", "1"):
    raise ValueError("VLLM_ML5_TP1_TRIALS must be 0 or 1")
_BURST = 3  # steps of one depth in a row: the first starts the clock, the other two are timed
if EXPLORE and EXPLORE < 4 * _BURST:
    raise ValueError(f"VLLM_ML5_DEPTH_EXPLORE must be 0 or at least {4 * _BURST}")
_MEMORY = 32  # verified drafts, and timed steps, that the estimates look back on: about a second for one user


def _disagree(samples: deque[float]) -> bool:
    return max(samples[0], samples[1]) > 1.5 * min(samples[0], samples[1])


def choices(most: int) -> range:
    """What a step may draft where vLLM's schedule has ``most``. Each of these needs its CUDA graphs."""
    return range(min(most, MIN_DEPTH), most + 1)


def resolve_think_boundaries(tokenizer=None, model_path: str | Path | None = None) -> dict[int, bool]:
    """Map `[THINK]`/`<think>` -> True and `[/THINK]`/`</think>` -> False."""
    markers = {"[THINK]": True, "[/THINK]": False, "<think>": True, "</think>": False}
    boundaries: dict[int, bool] = {}
    if tokenizer is not None:
        for label, token in zip(
            getattr(tokenizer, "all_special_tokens", ()),
            getattr(tokenizer, "all_special_ids", ()),
        ):
            if label in markers and isinstance(token, int):
                boundaries[token] = markers[label]
        if boundaries:
            return boundaries
    if model_path:
        tekken = Path(model_path) / "tekken.json"
        if tekken.is_file():
            try:
                data = json.loads(tekken.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return boundaries
            for entry in data.get("special_tokens", ()):
                label = entry.get("token_str")
                rank = entry.get("rank")
                if label in markers and isinstance(rank, int):
                    boundaries[rank] = markers[label]
    return boundaries


@dataclass
class CopyVerifyTelemetry:
    """Aggregate-only counters separating CopySuffix & Rename-Copy verification from MTP drafting."""

    copy_proposed_steps: int = 0
    copy_proposed_tokens: int = 0
    copy_accepted_tokens: int = 0
    rename_proposed_steps: int = 0
    rename_proposed_tokens: int = 0
    rename_accepted_tokens: int = 0
    mtp_verified_steps: int = 0
    mtp_verified_tokens: int = 0
    mtp_accepted_tokens: int = 0


@dataclass
class _Acceptance:
    first: float = 0.72
    again: float = 0.56
    third: float | None = None

    def observe(self, num_drafted: int, num_accepted: int, memory: int) -> None:
        if num_drafted:
            self.first += ((num_accepted >= 1) - self.first) / memory
        if num_accepted:
            # A single draft says nothing about a second. Until that is tried, it is as likely as the first one makes it on average.
            again = num_accepted >= 2 if num_drafted >= 2 else self.first**1.8
            self.again += (again - self.again) / memory
        # A third proposal is observed only when both predecessors survived.
        # Age stale evidence back toward the prior when text or depth changes.
        if num_drafted >= 3 and num_accepted >= 2:
            if self.third is None:
                self.third = self.again
            self.third += ((num_accepted >= 3) - self.third) / memory
        elif self.third is not None:
            self.third += (self.again - self.third) / (2 * memory)

    def tokens_per_step(self, depth: int) -> float:
        if depth == 3 and self.third is not None:
            return 1 + self.first * (1 + self.again * (1 + self.third))
        return 1 + sum(self.first * self.again**k for k in range(depth))


class DepthController(_Acceptance):
    def __init__(self, schedule: Iterable[int], cost: float = DEPTH_COST) -> None:
        self.depths = choices(max(schedule))
        self.cost = cost
        self.seconds: dict[tuple[int, int], float] = {}
        self.long_seconds: dict[tuple[int, int], float] = {}
        self.samples: dict[tuple[int, int], int] = {}
        self.paged = bool(os.environ.get("ML5_EXPERT_STORE")) or TP1_TRIALS is not None
        # TP3 can use the TP2 graph profile. Never infer a pair from a
        # token limit, the presence of a pack, or the absence of TP1 trials.
        self.pair = self.paged and TP1_TRIALS is None and os.environ.get("ML5_PAGER_TP") == "2"
        self.rings = self.pair and os.environ.get("ML5_PAGER_IO") == "uring"
        self._peer_ref: dict[int, float] = {}
        self._refresh: set[int] = set()
        self._resident_tries = 0
        self.timed: dict[tuple[int, int], int] = {}
        self.recent: dict[tuple[int, int], deque[float]] = {}
        self.clocks: dict[int, int] = {}
        self.bursts: dict[int, tuple[int, int, int]] = {}
        self.attempted: dict[tuple[int, int], int] = {}
        self._last_choice: dict[int, int] = {}
        self._pending_choice: dict[int, tuple[int, int]] = {}
        self.steps = 0  # finished, for exploring; kept across batches like the prices
        self.boundaries: dict[int, bool] = {}
        self.telemetry = CopyVerifyTelemetry()
        self.new_batch()

    def new_batch(self) -> None:
        """Keep measured machine costs, discard the previous clients' acceptance history."""
        super().__init__()
        self.lanes: dict[str, _Acceptance] = {}
        self.trim: set[str] = set()
        self.packed_seconds: dict[tuple[int, int, int], float] = {}
        self._last_choice.clear()
        self._pending_choice.clear()
        self._last = 0.0, None

    def observe(self, num_drafted: int, num_accepted: int, request: str | None = None) -> None:
        super().observe(num_drafted, num_accepted, _MEMORY)
        if request in self.lanes:
            self.lanes[request].observe(num_drafted, num_accepted, 12)
        if num_drafted > 0:
            self.telemetry.mtp_verified_steps += 1
            self.telemetry.mtp_verified_tokens += num_drafted
            self.telemetry.mtp_accepted_tokens += max(0, min(num_accepted, num_drafted))

    def observe_copy(self, num_proposed: int, num_accepted: int) -> None:
        """Record CopySuffix verification separately without altering MTP acceptance EMAs."""
        if num_proposed > 0:
            self.telemetry.copy_proposed_steps += 1
            self.telemetry.copy_proposed_tokens += num_proposed
            self.telemetry.copy_accepted_tokens += max(0, min(num_accepted, num_proposed))

    def observe_rename(self, num_proposed: int, num_accepted: int) -> None:
        """Record Rename-Aware CopySuffix verification separately without altering MTP EMAs."""
        if num_proposed > 0:
            self.telemetry.rename_proposed_steps += 1
            self.telemetry.rename_proposed_tokens += num_proposed
            self.telemetry.rename_accepted_tokens += max(0, min(num_accepted, num_proposed))

    def telemetry_snapshot(self) -> dict[str, int | float]:
        t = self.telemetry
        return {
            "copy_proposed_steps": t.copy_proposed_steps,
            "copy_proposed_tokens": t.copy_proposed_tokens,
            "copy_accepted_tokens": t.copy_accepted_tokens,
            "copy_acceptance_rate": (
                t.copy_accepted_tokens / t.copy_proposed_tokens if t.copy_proposed_tokens else 0.0
            ),
            "rename_proposed_steps": t.rename_proposed_steps,
            "rename_proposed_tokens": t.rename_proposed_tokens,
            "rename_accepted_tokens": t.rename_accepted_tokens,
            "rename_acceptance_rate": (
                t.rename_accepted_tokens / t.rename_proposed_tokens if t.rename_proposed_tokens else 0.0
            ),
            "mtp_verified_steps": t.mtp_verified_steps,
            "mtp_verified_tokens": t.mtp_verified_tokens,
            "mtp_accepted_tokens": t.mtp_accepted_tokens,
            "mtp_acceptance_rate": (
                t.mtp_accepted_tokens / t.mtp_verified_tokens if t.mtp_verified_tokens else 0.0
            ),
        }

    def on_regime_shift(self, request: str | None, *, in_reasoning: bool) -> None:
        """Fast regime adaptation across `[THINK]` / `[/THINK]` boundaries.

        Blends acceptance halfway toward the new regime prior and clears hysteresis
        locks so depth adapts in a few steps without hard-clamping easy reasoning.
        """
        target_first, target_again = (0.70, 0.54) if in_reasoning else (0.78, 0.64)
        self.first = 0.5 * (self.first + target_first)
        self.again = 0.5 * (self.again + target_again)
        self.third = None
        if request is not None and request in self.lanes:
            lane = self.lanes[request]
            lane.first = 0.5 * (lane.first + target_first)
            lane.again = 0.5 * (lane.again + target_again)
            lane.third = None
        self._last_choice.clear()
        self._pending_choice.clear()

    def _apply_hysteresis(self, requests: int, scores: dict[int, float], best: int) -> int:
        prev = self._last_choice.get(requests)
        if (
            HYSTERESIS
            and prev is not None
            and prev != best
            and prev in scores
            and (requests, prev) in self.seconds
            and (requests, best) in self.seconds
            and scores[best] <= _HYSTERESIS_MARGIN * scores[prev]
        ):
            cand, streak = self._pending_choice.get(requests, (best, 0))
            if cand == best and streak >= 1:
                self._pending_choice.pop(requests, None)
                self._last_choice[requests] = best
                return best
            self._pending_choice[requests] = (best, 1)
            return prev
        self._pending_choice.pop(requests, None)
        self._last_choice[requests] = best
        return best

    def finished(self, tokens: list[int], packed_depth: int = 0, *, long_context: bool = False) -> None:
        """A step with so many tokens for each request is done. If it and the one before only decoded, it has taken the
        time since then. Seed C4 with a spike-checked trial, then smooth as in Wave 3."""
        now, (before, kind) = perf_counter(), self._last
        this = (len(tokens), tokens[0] - 1) if tokens and tokens[0] - 1 in self.depths and tokens.count(tokens[0]) == len(tokens) else None
        long_context = bool(long_context and LONG_COST and MIN_DEPTH == 2)
        prices = self.long_seconds if long_context else self.seconds
        if packed_depth:
            this = (len(tokens), packed_depth, len(tokens) * (packed_depth + 1) - sum(tokens))
            prices = self.packed_seconds
        if this:
            self.steps += 1
            n = len(tokens)
            self.clocks[n] = self.clocks.get(n, 0) + 1
        if this and (long_context, this) == kind and now > before:
            uniform = prices is self.seconds
            if uniform:
                self.samples[this] = self.samples.get(this, 0) + 1
                self.timed[this] = self.clocks[n]
            if self.paged and uniform:
                # The first I/O stall must not set the price for 32 steps.
                # Retain short, same-shape windows, including real NVMe waits.
                samples = self.recent.setdefault(this, deque(maxlen=9))
                samples.append(now - before)
                # C4 unions vary considerably from step to step. A moving
                # nine-sample median can lock out a depth for 256 steps on
                # a short cluster of cold misses. Seed with the comparable
                # trial (including a third sample on disagreement), then
                # use Wave 3's bounded 1/32 update. C1 keeps its quick veto.
                if (n != 4 or TP1_TRIALS is not None or len(samples) <= 2
                        or (len(samples) == 3 and _disagree(samples))):
                    prices[this] = median(samples)
                    prices = None
                elif self.pair and not self.rings and this[1] in (1, 2) and len(samples) == samples.maxlen:
                    # The thread reader keeps W13 smoothing through short
                    # stalls. Seven of nine on the same side of the price
                    # justify repricing and a fresh comparison of the loser.
                    base = prices[this]
                    if (sum(t > 1.125 * base for t in samples) >= 7
                            or sum(t < .875 * base for t in samples) >= 7):
                        prices[this] = median(samples)
                        prices = None
                        self._refresh.update((1, 2))
                    else:
                        self._refresh.discard(this[1])
            if prices is not None:
                usual = prices.setdefault(this, now - before)
                prices[this] += (min(now - before, 2 * usual) - usual) / _MEMORY
            if self.rings and uniform and n == 4 and this[1] in (1, 2) and len(self.recent[this]) <= _BURST:
                # Save the two published prices after smoothing. Later
                # drift of the active graph can invalidate its sibling.
                k = this[1]
                if (4, 3 - k) in self.seconds:
                    self._peer_ref[k] = self.seconds[4, 3 - k]
                    self._peer_ref[3 - k] = self.seconds[this]
        self._last = now, (long_context, this)

    def relative_time(self, depth: int, requests: int, *, long_context: bool = False, context_tokens: int = 0) -> float:
        """Of a step with so many drafts, against one with two. C1 paging uses measured ratios once both prices are established."""
        prices = self.long_seconds if long_context else self.seconds
        assumed = (depth - 2) * (LONG_COST if long_context else self.cost)
        two, this = prices.get((requests, 2)), prices.get((requests, depth))
        if (self.paged and two and this and not long_context
                and min(self.samples.get((requests, k), 0) for k in (depth, 2)) >= _BURST - 1):
            # Allow true measured ratios on all paged concurrencies (including C4 where k=2
            # shares experts across requests and adds <10% latency), bounded against clock noise.
            if self.rings and requests == 4 and depth == 1:
                return min(max(this / two, 0.65), 1.5)
            return min(max(this / two, 0.35), 3.0)
        if LANES and depth == 1 and requests in (3, 4):
            assumed = -0.18  # one draft avoids the incremental pass as well as a target row per user
        # NemoChonk's Spark scan prior is 8 us per 1K excess keys per lane.
        # Each extra query scans again. Normalize against the three rows at K=2.
        if context_tokens > 2048:
            scan_ms = (context_tokens - 2048) * 0.000008 * requests
            base_ms = 36 + 9 * (requests - 1)  # C1..C4 two-draft priors
            assumed = (assumed * base_ms + (depth - 2) * scan_ms) / (base_ms + 3 * scan_ms)
        low, high = sorted((assumed / 2, assumed * 1.5))
        if long_context and depth == 3:
            high = 1.5 * self.cost  # A measured long step can still veto an optimistic prior.
        return 1 + min(max(this / two - 1 if two and this else assumed, low), high)

    def explore(self, depths: range, requests: int = 1) -> int | None:
        """Latch a whole trial before the first timed interval can update its price."""
        if not EXPLORE or len(depths) < 2:
            return None
        if not self.paged:
            phase = self.steps % EXPLORE
            return depths[phase // _BURST] if phase < _BURST * len(depths) else None

        # The async scheduler may still retire an older graph after we
        # switch depth. Count actual comparable intervals, not plan calls.
        clock = self.clocks.get(requests, 0)
        # Do not burn exploration steps on transient n=2/n=3 drain steps as a C4 batch finishes.
        if requests in (2, 3) and clock < 2 * _BURST and requests not in self.bursts:
            return None
        burst = self.bursts.get(requests)
        if burst is not None:
            start, k, goal = burst
            samples_k = self.samples.get((requests, k), 0)
            recent_k = self.recent.get((requests, k))
            # If the two intervals of a trial disagree by >1.5x (one cold NVMe miss),
            # extend the trial by one step so the 3-sample median rejects the outlier.
            spiked = (samples_k == goal and recent_k is not None and len(recent_k) == 2
                      and _disagree(recent_k))
            if k in depths and clock - start < 2 * _BURST and (samples_k < goal or spiked):
                return k
        for k in depths:
            key = requests, k
            samples = self.samples.get(key, 0)
            period = EXPLORE
            if self.pair and requests == 4 and k in (1, 2):
                if k in self._refresh:
                    period = min(period, 32)
                ref = self._peer_ref.get(k)
                if ref and abs(self.seconds[4, 3 - k] - ref) >= 0.20 * ref:
                    period = min(period, 24)
            fresh = samples >= _BURST - 1 and clock - self.timed[key] < period
            if fresh or clock - self.attempted.get(key, -EXPLORE) < period:
                continue
            if self.pair and requests == 4:
                self._refresh.discard(k)
            self.attempted[key] = clock
            self.bursts[requests] = clock, k, samples + _BURST - 1
            # Reprice after a long absence without dragging the old median
            # into the new burst. Keep the last published price until timed.
            self.recent.pop(key, None)
            return k
        return None

    def _resident_probe(self, depths: range, n: int) -> int | None:
        """Time the missing C1 price once. Stop even if async retirements never line up."""
        if n != 1 or self.paged or MIN_DEPTH != 2 or EXPLORE or 3 not in depths:
            return None
        if (self.samples.get((1, 2), 0) < _BURST - 1
                or self.samples.get((1, 3), 0) >= _BURST - 1
                or ((1, 3) in self.seconds and not self.samples.get((1, 3)))
                or self._resident_tries >= 2 * _BURST):
            return None
        self._resident_tries += 1
        return 3

    def _standalone(self, limit: int, requests: int) -> int:
        if TP1_TRIALS == "0" or limit < 2:
            return min(1, limit)
        if (trial := self.explore(range(1, 3), requests)) is not None:
            return trial
        if min(self.samples.get((requests, k), 0) for k in (1, 2)) < _BURST - 1:
            return 1
        one, two = (self.tokens_per_step(k) / self.seconds[requests, k] for k in (1, 2))
        if two <= 1.03 * one:
            return 1
        if limit < 3 or requests != 1 or self.samples[1, 2] < 8:
            return 2
        # A third proposal on a single drive is only worth probing after
        # sustained evidence for two, never on a four-user eight-row graph.
        if (trial := self.explore(range(1, 4), requests)) is not None:
            return trial
        if self.samples.get((1, 3), 0) >= _BURST - 1:
            return 3 if self.tokens_per_step(3) / self.seconds[1, 3] > 1.03 * two else 2
        return 2

    def choose(self, limit: int, requests: int = 1, *, context_tokens: int = 0) -> int:
        """The depth of most tokens per second, up to what the schedule gives this batch."""
        if TP1_TRIALS is not None:
            return self._standalone(limit, requests)
        depths = choices(limit)
        if (exploring := self.explore(depths, requests)) is not None:
            return exploring
        if requests == 1 and (probe := self._resident_probe(depths, requests)) is not None:
            return probe
        scores = {k: self.tokens_per_step(k) / self.relative_time(k, requests, context_tokens=context_tokens) for k in depths}
        best = max(depths, key=scores.__getitem__)
        return self._apply_hysteresis(requests, scores, best)

    def plan(self, limit: int, scheduled: dict[str, int], remaining: dict[str, int] | None = None,
             *, context_tokens: int = 0) -> int:
        """Plan the next proposals from completed observations, without inspecting any proposal."""
        n = len(scheduled)
        long_c4 = remaining is not None and n == 4 and MIN_DEPTH == 2 and LONG_COST > 0
        if TP1_TRIALS is not None or (not long_c4 and (not LANES or not 1 <= n <= 4)):
            self.lanes.clear()
            self.trim.clear()
            return self.choose(limit, n, context_tokens=context_tokens)
        self.lanes = {key: self.lanes.get(key) or _Acceptance() for key in scheduled}
        self.trim.clear()
        depths = choices(limit) if n >= 3 or os.environ.get("ML5_EXPERT_STORE") else range(min(2, limit), limit + 1)
        if long_c4:
            if len(depths) == 1:
                return depths.start

            def progress(k):
                # One target token is guaranteed. Only proposals before the output cap can pay.
                expected = {key: lane.tokens_per_step(min(k, remaining[key] - 1))
                            for key, lane in self.lanes.items()}
                return sum(expected.values()), min(y / remaining[key] for key, y in expected.items())

            total, slowest = progress(2)

            def value(k):
                rate, tail = progress(k)
                return (rate / total + tail / slowest) / self.relative_time(k, n, long_context=True, context_tokens=context_tokens)

            return max(depths, key=value)
        if (exploring := self.explore(depths, n)) is not None:
            return exploring
        if n == 1 and (probe := self._resident_probe(depths, n)) is not None:
            return probe
        yields = {k: sum(lane.tokens_per_step(k) for lane in self.lanes.values()) for k in depths}
        times = {k: self.relative_time(k, n, context_tokens=context_tokens) for k in depths}
        scores = {k: yields[k] / times[k] for k in depths}
        best = self._apply_hysteresis(n, scores, max(depths, key=scores.__getitem__))
        # A mixed batch uses token-keyed graphs. Require a timed uniform baseline first.
        # Weak lanes stay in the scheduler's order: neither hashes nor request ids may break a tie or round a sum.
        full = self.seconds.get((n, best))
        floor = depths.start
        # On the TP2 thread reader, two strong lanes may pay for ten
        # rows even when twelve lose to eight. Require both uniform prices.
        if (self.pair and not self.rings and PACKED and n == 4 and best == floor == 1
                and limit == 2 and full and (4, 2) in self.seconds):
            lost = {key: lane.tokens_per_step(2) - lane.tokens_per_step(1) for key, lane in self.lanes.items()}
            weak = [key for key, gain in lost.items() if gain < self.cost]
            if 2 <= len(weak) < n:
                ratio = times[1]
                estimated = self.seconds[4, 2] * (1 - 0.5 * (1 - ratio) * len(weak) / n)
                price = self.packed_seconds.get((4, 2, len(weak)), estimated)
                if (yields[2] - sum(lost[key] for key in weak)) * full > yields[1] * price:
                    self.trim = set(weak)
                    return 2
        # On resident TP4 C4, allow a mixed 14-row batch (2 strong lanes at 3, 2 weak at 2)
        # to challenge uniform 12-row k=2 once both (4, 2) and (4, 3) have measured prices.
        if (not self.paged and PACKED and n == 4 and best == floor == 2
                and limit == 3 and full and (4, 3) in self.seconds):
            lost = {key: lane.tokens_per_step(3) - lane.tokens_per_step(2) for key, lane in self.lanes.items()}
            weak = [key for key, gain in lost.items() if gain < self.cost]
            if 2 <= len(weak) < n:
                weak = sorted(weak, key=lost.__getitem__)[:2]
                marginal = 1 - times[2] / times[3]
                estimated = self.seconds[4, 3] * (1 - 0.5 * marginal * len(weak) / n)
                price = self.packed_seconds.get((4, 3, len(weak)), estimated)
                if (yields[3] - sum(lost[key] for key in weak)) * full > yields[2] * price:
                    self.trim = set(weak)
                    return 3
        if PACKED and n >= 3 and full and best > floor:
            lost = {key: lane.tokens_per_step(best) - lane.tokens_per_step(floor) for key, lane in self.lanes.items()}
            # With a two-draft floor only 14/16 or 10/12 avoids padding without sacrificing a third lane.
            weak = [key for key, gain in lost.items() if gain < self.cost * (best - floor)]
            if floor == 2:
                weak = sorted(weak, key=lost.__getitem__)[:2]
            saved = len(weak) * (best - floor)
            if saved >= 2 and len(weak) < n:
                # The drafter remains rectangular. Credit only half the marginal cost until timed.
                marginal = 1 - times[floor] / times[best]
                estimate = full * (1 - 0.5 * marginal * len(weak) / n)
                price = self.packed_seconds.get((n, best, saved), estimate)
                if yields[best] - sum(lost[key] for key in weak) > yields[best] * price / full:
                    self.trim = set(weak)
        return best
