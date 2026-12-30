# SPDX-License-Identifier: Apache-2.0
"""Runs the MoE layers when not all experts fit in memory: on one or two Sparks and optionally three.

Each layer has slots for the experts it uses most, and a table that says which expert is in which slot.
The others are on the NVMe drive (experts.py). b12x's kernels stay as they are: they get slot numbers for
expert numbers, and -1, which they skip, for experts that are not there. So a layer runs in parts:

  up to 12 tokens     its resident experts, while a host thread reads the missing ones into slots of
  (a decode step)     experts that are less used, and then those. No Python runs in between, so it all fits
                      in a CUDA graph. See ml5_pager.c and ml5_pager.cu. On two Sparks each layer also says what
                      the next one will probably need, which the drive reads while it would idle: prestage.h.
  more (a prefill)    resident experts, then only routed misses, in file order, in shared waves.
                      While the GPU computes one wave, the drive reads the next wave. The next layer's router
                      posts its own exact reads before the mixer. Experts that the prompt uses a lot
                      move into the layer's own slots before the first decode step.

ML5_EXPERT_STORE        the directory with the packs. Not set: all experts are in memory, as usual.
ML5_EXPERT_GIB          memory for experts, with all buffers.
ML5_EXPERT_STAGING_GIB  of which for what has been read but not yet copied to its slot; a power of two.
ML5_PAGER_PRESTAGE      1: read early what the next layer will probably need. 0: do not. Not set: only two Sparks do.
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import logging
import math
import mmap
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from itertools import batched
from pathlib import Path

import torch
import torch.distributed as dist
from torch.cuda import Event, Stream, current_stream

from ml5_spark import experts as store
from ml5_spark.snapshot import huge as _huge

STEP_TOKENS = int(os.environ.get("ML5_PAGER_STEP_TOKENS", "12"))
if STEP_TOKENS not in (8, 12):
    raise ValueError("the pager supports 8 or 12 decode rows")
STEP_BUFFERS = 16  # staging buffers for decode steps; 8 records in flight already saturate the drive
WAVE = 64  # experts of a prefill's wave
READERS = 16  # 1 MiB decode pieces, up to 8 MiB sequentially
REPORT_S = 60
PROFILE = Path(os.environ.get("XDG_CACHE_HOME", "/cache"), "ml5-expert-uses.json")
_FILLS, _COPIES, _NO_GUESS = 120, 128, 0xffffffff
_SECTIONS = len(store.SECTIONS)
_WEIGHTS = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")  # vLLM's names for them

logger = logging.getLogger("vllm.ml5_spark.pager")


class Slots(ctypes.Structure):
    _fields_ = [("base", ctypes.c_void_p * _SECTIONS), ("bytes", ctypes.c_uint32 * _SECTIONS)]


class StepArgs(ctypes.Structure):
    _fields_ = [
        ("state", ctypes.c_void_p),
        ("mailbox", ctypes.c_void_p),
        ("staging", ctypes.c_void_p),
        ("stride", ctypes.c_uint64),
        ("table", ctypes.c_void_p),
        ("ids", ctypes.c_void_p),
        ("resident", ctypes.c_void_p),
        ("arrived", ctypes.c_void_p),
        ("slots", Slots),
        ("count", ctypes.c_int),
        ("layer", ctypes.c_int),
        ("guesses", ctypes.c_void_p),
        ("guess_count", ctypes.c_int),
        ("guess_layer", ctypes.c_uint32),
    ]


class CopyArgs(ctypes.Structure):
    _fields_ = [
        ("staging", ctypes.c_void_p),
        ("stride", ctypes.c_uint64),
        ("slots", Slots),
        ("count", ctypes.c_int),
        ("buffer", ctypes.c_uint16 * _COPIES),
        ("slot", ctypes.c_uint16 * _COPIES),
        ("home", Slots),
        ("promote", ctypes.c_uint16 * _COPIES),
    ]


_STATE_BYTES = 4 * (4 + _FILLS)
CONDITIONAL = os.environ.get("ML5_PAGER_CONDITIONAL", "1") == "1"


@cache
def library() -> ctypes.CDLL:
    # One TP degree per worker. Only the two-rank reader has a different
    # host eviction policy. Both use the same device code and mailbox ABI.
    name = "libml5_pager_tp2.so" if os.environ.get("ML5_PAGER_TP") == "2" else "libml5_pager.so"
    lib = ctypes.CDLL(os.environ.get("ML5_PAGER_LIB") or str(Path(__file__).with_name(name)), use_errno=True)
    pointer, integer, u64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64
    for name, result, arguments in (
        ("ml5_open", pointer, [ctypes.c_char_p, integer, integer, pointer, pointer, u64, integer, integer, integer]),
        ("ml5_add_layer", None, [pointer, integer, u64, u64, pointer, pointer]),
        ("ml5_read", None, [pointer, integer, integer, integer]),
        ("ml5_wait", None, [pointer, integer]),
        ("ml5_read_batch", None, [pointer, integer, pointer, integer, integer]),
        ("ml5_read_calls", u64, [pointer]),
        ("ml5_ring_stats", integer, [pointer, pointer]),
        ("ml5_decode_stats", None, [pointer, pointer]),
        ("ml5_slru_stats", None, [pointer, pointer]),
        ("ml5_io", integer, [pointer, pointer]),
        ("ml5_buffered", integer, [pointer]),
        ("ml5_drain", None, [pointer]),
        ("ml5_lend_lanes", None, [pointer]),
        ("ml5_prestage", integer, [pointer]),
        ("ml5_prestage_stats", None, [pointer, pointer]),
        ("ml5_map", integer, [pointer, u64, pointer]),
        ("ml5_unmap", integer, [pointer]),
        ("ml5_missing", integer, [pointer, integer, pointer, pointer]),
        ("ml5_plan", integer, [pointer, integer, integer, pointer, pointer, pointer, pointer]),
        ("ml5_scores", None, [pointer, integer, pointer]),
        ("ml5_totals", None, [pointer, pointer]),
        ("ml5_close", None, [pointer]),
        ("ml5_mailbox_bytes", integer, []),
        ("ml5_pager_abi", integer, []),
        ("ml5_post", integer, [pointer, pointer]),
        ("ml5_fill", integer, [pointer, pointer]),
        ("ml5_copy", integer, [pointer, pointer]),
    ):
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    if lib.ml5_pager_abi() != ctypes.sizeof(StepArgs) << 20 | ctypes.sizeof(CopyArgs) << 10 | _STATE_BYTES:
        raise RuntimeError("libml5_pager.so and ml5_spark/pager.py disagree on the argument layout")
    return lib


def _launch(kernel: str, stream: Stream, args: ctypes.Structure) -> None:
    if error := getattr(library(), kernel)(stream.cuda_stream, ctypes.byref(args)):
        raise RuntimeError(f"{kernel} did not start: CUDA error {error}")


def _integers(n: int = store.EXPERTS, kind=ctypes.c_int32) -> ctypes.Array:
    return (kind * n)()


def _slots(prepared) -> Slots:
    """Where b12x's prepared weights hold each expert."""
    slots = Slots()
    for i, name in enumerate(store.SECTIONS):
        tensor = getattr(prepared, name)
        assert tensor.is_contiguous(), name
        slots.base[i], slots.bytes[i] = tensor.data_ptr(), tensor.nbytes // len(tensor)
    return slots


class Wave:
    """Slots that the layers share during prefills. Every shape of expert has its own view of them."""

    def __init__(self, size: int, device: torch.device):
        self.storage = torch.zeros(size, dtype=torch.uint8, device=device)
        self.prepared: dict[tuple, object] = {}
        self.free = Event()  # the GPU has computed with what is in them
        self.layer, self.experts = -1, {}  # what is in them: expert to slot

    def holds(self, layer: int) -> dict[int, int]:
        return self.experts if layer == self.layer else {}


def _profile() -> dict[str, list[float]]:
    try:
        scores = json.loads(PROFILE.read_text())
        if isinstance(scores, dict):
            return {k: row for k, row in scores.items() if isinstance(row, list) and len(row) == store.EXPERTS
                    and all(type(x) in (float, int) and 0 <= x < 1e9 and math.isfinite(x) for x in row)}
    except (OSError, ValueError):
        pass
    return {}


def _agree(tp, slots: int, layers: Iterable[int], scores: dict) -> tuple[int, dict]:
    """The local cluster coordinator commands may have different MemAvailable and independent caches."""
    if tp is None or tp.world_size == 1:
        return slots, scores
    limit = torch.tensor(slots, dtype=torch.int64, device="cpu")
    dist.all_reduce(limit, op=dist.ReduceOp.MIN, group=tp.cpu_group)
    keys = sorted(map(str, layers))
    table = torch.tensor([scores.get(k, [0.] * store.EXPERTS) for k in keys], dtype=torch.float64, device="cpu")
    dist.broadcast(table, src=tp.ranks[0], group=tp.cpu_group)
    return int(limit), dict(zip(keys, table.tolist(), strict=True))


def staging_buffers(capacity: int) -> int:
    """Return incomplete wave space to the permanent resident slots."""
    return STEP_BUFFERS + (capacity - STEP_BUFFERS) // WAVE * WAVE


def _staging(size: int, device: torch.device) -> tuple[torch.Tensor, int, bool]:
    """Ordinary pages for O_DIRECT, pinned afterwards. Keep both addresses alive."""
    memory = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    _huge(memory)
    staging = torch.frombuffer(memory, dtype=torch.uint8)
    address = ctypes.c_void_p()
    error = library().ml5_map(staging.data_ptr(), size, ctypes.byref(address))
    if not error:
        return staging, address.value, True
    # Some configurations disable host registration. Preserve the driver's
    # pinned allocator and the host reader's same-address buffered fallback.
    logger.warning("CUDA host registration unavailable (%d), using aligned pinned staging", error)
    del staging, memory  # release any pages faulted by a failed registration first
    raw = torch.empty(size + store.BLOCK - 1, dtype=torch.uint8, device="cpu", pin_memory=device.type == "cuda")
    start = -raw.data_ptr() % store.BLOCK
    aligned = raw[start:start + size]
    return aligned, aligned.data_ptr(), False


def engine(host) -> str:
    """How the C pager reads: io_uring rings or pread readers, and why."""
    peak = ctypes.c_uint32()
    depth = library().ml5_io(host, ctypes.byref(peak))
    if depth > 0:
        return f"io_uring, {depth} reads in flight at most, {peak.value} so far"
    why = "by request" if depth == 0 else f"io_uring unavailable: {os.strerror(-depth)}"
    return f"{READERS} pread readers ({why}), {peak.value} reads in flight so far"


def ring_stats(host):
    """Cumulative shared dispatches, enter calls, time in enter, and pieces per issuer."""
    data = (ctypes.c_uint64 * (3 + 8))()  # MAX_RINGS
    rings = library().ml5_ring_stats(host, data)
    return tuple(data[:3 + rings]) if rings else ()


def decode_stats(host):
    """Layer posts, decode bytes requested, cache-drop ranges and the ring window in bytes."""
    data = (ctypes.c_uint64 * 4)()
    library().ml5_decode_stats(host, data)
    return tuple(data)


def slru_stats(host):
    """Cumulative 8-way SLRU promotions, demotions, scan bypasses, live protected/total slots, enabled."""
    data = (ctypes.c_uint64 * 6)()
    library().ml5_slru_stats(host, data)
    return tuple(data)


def prestages(tp: int) -> bool:
    """Whether a rank reads the experts that the next MoE layer will probably need. Two Sparks do."""
    return os.environ.get("ML5_PAGER_PRESTAGE", str(int(tp == 2))) == "1"


def prestage_stats(host):
    """Guessed records on which reading began, those then used, those complete when asked for, and whether guesses rest."""
    data = (ctypes.c_uint64 * 4)()
    library().ml5_prestage_stats(host, data)
    return tuple(data)


@dataclass
class Lane:
    """One range of consecutive staging buffers, retired by the final GPU consumer."""
    start: int
    copied: Event | None = None


class Batches:
    """At most one outstanding transaction per lane, with one C completion per transaction."""

    def __init__(self, pager: Pager, layer: int, experts: Iterable[int]):
        self.pager, self.layer = pager, layer
        self.groups, self.pending = iter(batched(experts, WAVE)), deque()
        for _ in pager.lanes:
            self._issue(async_wait=False)

    def _start(self, lane: Lane, group: tuple[int, ...]) -> None:
        if lane.copied is not None:
            lane.copied.synchronize()
            lane.copied = None
        ids = (ctypes.c_int32 * len(group))(*group)
        library().ml5_read_batch(self.pager.host, self.layer, ids, len(group), lane.start)

    def _issue(self, *, async_wait: bool = True) -> None:
        if len(self.pending) == len(self.pager.lanes) or not (group := next(self.groups, None)):
            return
        # Rotate across layer boundaries too. While the last scatter is in
        # flight the next layer starts on the oldest, already free lane.
        lane = self.pager.lanes[self.pager.cursor]
        self.pager.cursor = (self.pager.cursor + 1) % len(self.pager.lanes)
        # During _prefill/boot iteration on the main thread, offload lane.copied.synchronize()
        # + ml5_read_batch onto the idle planner thread so the GPU launch stream never stalls.
        if async_wait and lane.copied is not None and not threading.current_thread().name.startswith("ml5-prefill"):
            future = self.pager.planner.submit(self._start, lane, group)
            self.pending.append((lane, group, future))
        else:
            self._start(lane, group)
            self.pending.append((lane, group, None))

    def refill(self, lane: Lane, copied: Event) -> None:
        """Reuse pinned input as soon as the scatter completes, beside the GEMM."""
        lane.copied = copied
        self._issue()

    def __iter__(self):
        try:
            while self.pending:
                lane, group, future = self.pending.popleft()
                if future is not None:
                    future.result()
                library().ml5_wait(self.pager.host, lane.start)
                yield lane, group
                self._issue()  # boot and scoring, or a full queue after refill()
        finally:
            while self.pending:
                _, _, future = self.pending.popleft()
                if future is not None:
                    future.result()


def _pack_tp(manifest) -> int:
    degree = manifest.get("tp", 1)
    if int(os.environ.get("ML5_PAGER_TP", degree)) != degree:
        raise ValueError("the pager TP degree must match the validated expert pack")
    return degree


class Pager:
    """One per process. Decode replays post directly. Eager prompts plan on a single worker."""

    def __init__(self, path: Path, budget: float, staging: float, device: torch.device, tp=None, parts: int = 1, *, manifest=None):
        if manifest is None:
            manifest = json.loads(path.with_suffix(".json").read_text())
        self.parts, self.tp = parts, _pack_tp(manifest)
        self.reclaimed = False
        self.entries = {entry["layer"]: entry for entry in manifest["layers"]}
        self.layers: list[Layer] = []
        self.named: dict[str, Layer] = {}
        self.device, self.stride = device, max(entry["bytes"] for entry in self.entries.values())
        self.buffers = staging_buffers(min(int(staging * 2**30) // self.stride, 2**16 - 1))
        rest = budget * 2**30 - (self.buffers + 2 * WAVE) * self.stride
        column = sum(entry["bytes"] for entry in self.entries.values())
        local = min(store.EXPERTS, int(rest / column))
        self.slots, self.scores = _agree(tp, local, self.entries, _profile())
        if self.slots < STEP_TOKENS * 10 or self.buffers < STEP_BUFFERS + WAVE:
            raise ValueError(f"{budget} GiB for experts, {staging} of them for staging, are not enough to run at all")
        self.waves = [Wave(WAVE * self.stride, device) for _ in range(2)]
        self.lanes = [Lane(i) for i in range(STEP_BUFFERS, self.buffers - WAVE + 1, WAVE)]
        self.cursor = 0
        self.stream = Stream(device=device)
        self.mailbox = torch.zeros(library().ml5_mailbox_bytes(), dtype=torch.uint8, device="cpu", pin_memory=device.type == "cuda")
        self.state = torch.zeros(_STATE_BYTES, dtype=torch.uint8, device=device)
        self.missed = self.state[12:13].view(torch.bool).reshape(())  # low byte of Ml5State::missed
        self.eager_missed = torch.empty((), dtype=torch.bool, device="cpu", pin_memory=device.type == "cuda")
        self.resident, self.arrived = (torch.empty(_FILLS, dtype=torch.int32, device=device) for _ in range(2))
        pin = device.type == "cuda"
        self._one = torch.ones(1, dtype=torch.int64, device=device)
        self._counts_pool = [
            [torch.empty(store.EXPERTS + 1, dtype=torch.int64, device="cpu", pin_memory=pin), None]
            for _ in range(4)
        ]
        self._table_pool = []
        for _ in range(8):
            host = torch.empty(store.EXPERTS + 1, dtype=torch.int32, device="cpu", pin_memory=pin)
            view = (ctypes.c_int32 * (store.EXPERTS + 1)).from_address(host.data_ptr())
            gpu = torch.empty(store.EXPERTS + 1, dtype=torch.int32, device=device)
            self._table_pool.append([host, view, gpu, None])
        self.staging, self.gpu_staging, self.registered = _staging(self.buffers * self.stride, device)
        self.host = library().ml5_open(
            os.fsencode(path), len(self.entries), self.slots, self.mailbox.data_ptr(), self.staging.data_ptr(), self.stride,
            STEP_BUFFERS, self.buffers, READERS,
        )  # fmt: skip
        if not self.host:
            error = ctypes.get_errno()
            if self.registered:
                library().ml5_unmap(self.staging.data_ptr())
            raise OSError(error, os.strerror(error), str(path))
        self.guesses = 0  # records that can be read before the next layer asks for them
        if parts == 1:
            # The next prefill's count event is downstream of all earlier
            # fills. No speculative I/O may outlive its prompt in this mode.
            library().ml5_lend_lanes(self.host)
            if prestages(self.tp):
                self.guesses = library().ml5_prestage(self.host)
        self.planner = ThreadPoolExecutor(1, thread_name_prefix="ml5-prefill")
        self.reported, self.totals, self.read_calls = time.monotonic(), (0,) * 5, 0
        self.ring_totals = ring_stats(self.host)
        self.decode_totals = decode_stats(self.host)
        self.slru_totals = slru_stats(self.host)
        self.guess_totals = [0] * 3
        logger.info("%d of %d experts of each layer are resident, %.1f GiB, %d staging lanes",
                    self.slots, store.EXPERTS, self.slots * column / 2**30, len(self.lanes))
        logger.info("Expert store reads: %s", engine(self.host))
        self.released = False
        self.closed = threading.Event()
        self.reporter = threading.Thread(target=self._report_every_minute, daemon=True)
        self.reporter.start()

    def copy(self, stream: Stream, slots: Slots, pairs: Iterable[tuple[int, int]],
             home: Slots | None = None, promote: dict[int, int] | None = None) -> None:
        """Copy staging buffers to slots, given as (buffer, slot)."""
        for some in batched(pairs, _COPIES):
            args = CopyArgs(staging=self.gpu_staging, stride=self.stride, slots=slots, count=len(some))
            if home is not None:
                args.home = home
            for i, (buffer, slot) in enumerate(some):
                args.buffer[i], args.slot[i] = buffer, slot
                if promote and slot in promote:
                    args.promote[i] = promote[slot] + 1
            _launch("ml5_copy", stream, args)

    def report(self) -> None:
        """What the drive had to do since the last time. And save the uses, for the next start."""
        now, totals = time.monotonic(), _integers(5, ctypes.c_uint64)
        library().ml5_totals(self.host, totals)
        *counts, read = (new - old for new, old in zip(totals, self.totals))
        speed = read / (now - self.reported) / 2**30
        calls = library().ml5_read_calls(self.host)
        if read:
            mode = "buffered" if library().ml5_buffered(self.host) else "direct"
            counters = decode_stats(self.host)
            posts, demand, drops = (a - b for a, b in zip(counters[:3], self.decode_totals[:3], strict=True))
            self.decode_totals = counters
            details = f", decode_layer_posts={posts} decode_bytes={demand} cache_drop_ranges={drops}"
            sc = slru_stats(self.host)
            if sc[5]:
                promo, demo, bypass = (a - b for a, b in zip(sc[:3], self.slru_totals[:3], strict=True))
                details += f", slru_promo={promo} slru_demo={demo} slru_bypass={bypass} slru_prot={sc[3]}/{sc[4]}"
            self.slru_totals = sc
            if self.guesses:
                *counters, rest = prestage_stats(self.host)
                begun, used, complete = (a - b for a, b in zip(counters, self.guess_totals, strict=True))
                self.guess_totals = counters
                details += f", guesses read={begun} used={used} complete={complete}" + " (resting, too few were right)" * bool(rest)
            if self.ring_totals:
                counters = ring_stats(self.host)
                shared, enters, ns, *pieces = (a - b for a, b in zip(counters, self.ring_totals, strict=True))
                self.ring_totals = counters
                details += (f", shared_bursts={shared} pieces_per_issuer={pieces} enters={enters}"
                            f" mean_enter_us={ns / (1000 * max(1, enters)):.1f}"
                            f" decode_window_bytes={self.decode_totals[3]}")
            logger.info("Expert store interval: %d bytes in %d reads, current mode %s, %s%s",
                        read, calls - self.read_calls, mode, engine(self.host), details)
        self.reported, self.totals, self.read_calls = now, tuple(totals), calls
        for kind, uses, misses in zip(("decode steps", "prompts"), counts[::2], counts[1::2]):
            if uses:
                logger.info("%.1f%% of the experts used by %s were resident, %.2f GiB/s read", 100 * (1 - misses / uses), kind, speed)
        if not any(counts):
            return
        scores = self.scores.copy()
        for layer in self.layers:
            score = _integers(kind=ctypes.c_double)
            library().ml5_scores(self.host, layer.index, score)
            scores[str(layer.number)] = [float(f"{uses:.3g}") for uses in score]  # a long prompt makes earlier uses very small
        partial = PROFILE.with_suffix(f".{os.getpid()}.partial")
        try:
            with partial.open("w") as file:
                json.dump(scores, file, allow_nan=False)
                file.flush()
                os.fsync(file.fileno())
            partial.replace(PROFILE)
        except OSError as error:
            logger.warning("the uses of the experts are not saved: %s", error)

    def _report_every_minute(self) -> None:
        while not self.closed.wait(REPORT_S):
            self.report()

    def _stop_reporting(self) -> None:
        self.closed.set()
        self.reporter.join()

    def save_on_exit(self) -> None:
        # Worker teardown may already have destroyed CUDA. Scores are entirely on the host.
        if not self.closed.is_set():
            self._stop_reporting()
            self.report()

    def close(self) -> None:
        if self.released:
            return
        self.released = True
        self._stop_reporting()
        self.planner.shutdown()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        library().ml5_drain(self.host)
        library().ml5_close(self.host)
        if self.registered:
            library().ml5_unmap(self.staging.data_ptr())


class Layer:
    """The routed experts of one MoE layer."""

    def __init__(self, pager: Pager, number: int, prepared, shape: tuple):
        self.pager, self.number, self.index = pager, number, len(pager.layers)
        self.prepared, self.shape, self.slots = prepared, shape, _slots(prepared)
        entry = pager.entries[number]
        if [*self.slots.bytes] != entry["sections"]:
            raise ValueError(f"layer {number} has sections of {[*self.slots.bytes]} bytes, and {entry['sections']} in the store")
        self.table = torch.full((store.EXPERTS + 1,), -1, dtype=torch.int32, device=pager.device)  # the last is for id -1
        self.asked: StepArgs | None = None
        self.prompt = self.scoring = None
        resident, score = _integers(), _integers(kind=ctypes.c_double)
        score[:] = pager.scores.get(str(number), [0] * store.EXPERTS)
        library().ml5_add_layer(pager.host, self.index, entry["offset"], entry["bytes"], score, resident)
        pager.layers.append(self)
        # Disk order is independent of score order. Start the next transaction
        # while the GPU scatters this one. Events carry across layer boundaries.
        where = {e: slot for slot, e in enumerate(resident[:pager.slots])}
        pager.stream.wait_event(current_stream().record_event())  # b12x has finished preparing these pages
        for lane, group in Batches(pager, self.index, sorted(where)):
            pager.copy(pager.stream, self.slots, ((lane.start + i, where[e]) for i, e in enumerate(group)))
            lane.copied = pager.stream.record_event()
        current_stream().wait_event(lane.copied)
        self._place(resident[: pager.slots], range(pager.slots), [])

    def _place(self, experts: Iterable[int], slots: Iterable[int], evicted: Iterable[int]) -> None:
        """Update the GPU's table, in the order of the current stream."""
        if gone := [e for e in evicted if e < store.EXPERTS]:
            self.table[self._tensor(gone, torch.long)] = -1
        if experts := [*experts]:
            self.table[self._tensor(experts, torch.long)] = self._tensor([*slots], torch.int32)

    def _tensor(self, values: list[int], dtype: torch.dtype) -> torch.Tensor:
        host = torch.tensor(values, dtype=dtype, device="cpu", pin_memory=self.pager.device.type == "cuda")
        return host.to(self.pager.device, non_blocking=True)

    def ask(self, ids: torch.Tensor, guess: tuple[Layer, torch.Tensor] | None = None) -> None:
        """Have the host read what a decode step lacks. Called as soon as the router has chosen, which in the
        trunk is before the block's attention, so the drive works while that computes. ``guess``: the next
        layer, and the experts that it will probably ask for. The drive reads those after these."""
        if ids.numel() > min(_FILLS, self.pager.slots):
            raise ValueError("too many expert routes for one pager step")
        pager, self.ids = self.pager, ids  # ml5_fill reads them too: keep their memory
        self.asked = StepArgs(
            state=pager.state.data_ptr(), mailbox=pager.mailbox.data_ptr(), staging=pager.gpu_staging, stride=pager.stride,
            table=self.table.data_ptr(), ids=ids.data_ptr(), resident=pager.resident.data_ptr(), arrived=pager.arrived.data_ptr(),
            slots=self.slots, count=ids.numel(), layer=self.index, guess_layer=_NO_GUESS,
        )  # fmt: skip
        if guess is not None:
            following, likely = guess
            self.asked.guesses, self.asked.guess_count, self.asked.guess_layer = likely.data_ptr(), likely.numel(), following.index
        _launch("ml5_post", current_stream(), self.asked)
        self.decision = None
        if not torch.cuda.is_current_stream_capturing():
            # A one-byte async read at post time. Waiting for the predicate
            # later does not synchronize any mixer or resident work.
            pager.eager_missed.copy_(pager.missed, non_blocking=True)
            self.decision = current_stream().record_event()

    def apply(self, run: Callable[[object, torch.Tensor, torch.Tensor], None], ids: torch.Tensor, output: torch.Tensor) -> None:
        """The layer's output for tokens that use the experts ``ids`` [tokens, 10]. ``run(prepared, slots, output)``
        launches b12x's kernels for the experts in the given slots."""
        scoring = self.scoring is not None and self.scoring.get()
        if len(ids) > STEP_TOKENS:
            if scoring:
                self._score(run, ids, output)
            else:
                self._prefill(run, ids, output)
            return
        if self.asked is None:
            self.ask(ids)
        args, self.asked = self.asked, None
        if scoring:
            # One router-order reduction. Splitting the sum by current hits
            # and misses changes BF16 rounding between fresh scoring salts.
            _launch("ml5_fill", current_stream(), args)
            run(self.prepared, self.table[ids], output)
            return
        run(self.prepared, self.pager.resident[: ids.numel()].view(ids.shape), output)
        # Branch on the device on *every replay*, never on a count read during capture.
        # On older Torch builds the unconditional path retains the split reduction.
        graph = None
        if self.decision is not None:
            self.decision.synchronize()
            if not self.pager.eager_missed.item():
                if not ids.is_cuda:
                    library().ml5_drain(self.pager.host)
                return
        elif CONDITIONAL:
            get_graph = getattr(torch.cuda.CUDAGraph, "get_currently_capturing_graph", None)
            graph = get_graph() if get_graph else None
        rest = torch.empty_like(output)
        if graph is not None:
            graph.begin_capture_to_if_node(self.pager.missed)
        try:
            _launch("ml5_fill", current_stream(), args)
            run(self.prepared, self.pager.arrived[: ids.numel()].view(ids.shape), rest)
            output.add_(rest)
        finally:
            if graph is not None:
                graph.end_capture_to_conditional_node()

    def prefetch(self, ids: torch.Tensor) -> None:
        """Launch immediately after shortcut top-k. The mixer can run during the D2H and disk reads."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"a CUDA graph of more than {STEP_TOKENS} tokens cannot wait for experts")
        if self.scoring is not None and self.scoring.get():
            return  # the fixed partition reads its own groups
        if self.prompt is not None:
            raise RuntimeError("unconsumed expert prefetch")
        # Async fixed-size scatter-add (never torch.bincount, whose CUDA max().item() forces a stream sync).
        uses = torch.zeros(store.EXPERTS + 1, dtype=torch.int64, device=ids.device)
        flat = ids.flatten() + 1
        uses.index_add_(0, flat, self.pager._one.expand(flat.numel()))
        done = None
        host = None
        for entry in self.pager._counts_pool:
            if entry[1] is None or entry[1].is_set():
                done = threading.Event()
                entry[1] = done
                host = entry[0]
                break
        if host is None:
            host = torch.empty_like(uses, device="cpu", pin_memory=ids.is_cuda)
        host.copy_(uses, non_blocking=True)
        copied = current_stream().record_event()
        try:
            self.prompt = self.pager.planner.submit(self._plan, len(ids), host, copied, done)
        except Exception:
            if done is not None:
                done.set()
            raise

    def _plan(self, tokens: int, counts: torch.Tensor, copied: Event, done: threading.Event | None = None):
        try:
            copied.synchronize()
            pager, host = self.pager, self.pager.host
            library().ml5_drain(host)
            uses = counts[1:].data_ptr()
            absent, experts, slots, evicted = (_integers() for _ in range(4))
            wanted = absent[:library().ml5_missing(host, self.index, uses, absent)]
            reuse, left = [], set(wanted)
            for wave in pager.waves:
                here = {e: slot for e, slot in wave.holds(self.index).items() if e in left}
                if here:
                    reuse.append((wave, here))
                    left.difference_update(here)
            # Missing IDs and the two reusable waves fully determine the I/O.
            # Submit the first lanes before ranking promotions. Only the later
            # scatter needs the destination slots, and it waits for resident_done.
            batches = Batches(pager, self.index, sorted(left))
            n = library().ml5_plan(host, self.index, tokens, uses, experts, slots if pager.parts == 1 else None, evicted)
            moves = {experts[i]: (slots[i], evicted[i]) for i in range(n)}
            return moves, reuse, batches
        finally:
            if done is not None:
                done.set()

    def _prefill(self, run, ids: torch.Tensor, output: torch.Tensor) -> None:
        if self.prompt is None:  # no shortcut (drafter), or explicit microbatching
            self.prefetch(ids)
        prompt, self.prompt = self.prompt, None
        pager = self.pager
        # The old table remains valid through this run, even while the planner
        # chooses future occupants. No promotion overwrites an input in flight.
        run(self.prepared, self.table[ids], output)
        moves, reuse, batches = prompt.result()
        if not reuse and not batches.pending:
            return
        # Promotions only overwrite expert slots, so they can overlap widening output to FP32.
        resident_done = current_stream().record_event()
        total = output.to(torch.promote_types(output.dtype, torch.float32), copy=True)
        for i, (wave, here) in enumerate(reuse):
            # Even promotions can come straight from a retained wave. No re-read.
            moving = [(src, e, *moves[e]) for e, src in here.items() if e in moves]
            if moving:
                for chunk in batched(moving, 8):
                    src = self._tensor([m[0] for m in chunk], torch.long)
                    dst = self._tensor([m[2] for m in chunk], torch.long)
                    self._copy_rows(wave.prepared[self.shape], self.prepared, src, dst)
                self._place([m[1] for m in moving], [m[2] for m in moving], [m[3] for m in moving])
            part = self._run_wave(run, wave, here, ids, output)
            last = i + 1 == len(reuse) and not batches.pending
            torch.add(total, part, out=output if last else total)
        for lane, group in batches:
            wave = pager.waves.pop(0)
            pager.waves.append(wave)
            pager.stream.wait_event(wave.free)
            moving = [(i, e, *moves[e]) for i, e in enumerate(group) if e in moves]
            if moving:
                pager.stream.wait_event(resident_done)
            pager.copy(pager.stream, _slots(wave.prepared[self.shape]), ((lane.start + i, i) for i in range(len(group))),
                       self.slots if moving else None, {i: slot for i, _, slot, _ in moving})
            wave.layer, wave.experts = self.index, {e: i for i, e in enumerate(group)}
            copied = pager.stream.record_event()
            batches.refill(lane, copied)
            current_stream().wait_event(copied)
            if moving:
                self._place([m[1] for m in moving], [m[2] for m in moving], [m[3] for m in moving])
            part = self._run_wave(run, wave, wave.experts, ids, output)
            # Write the final promoted sum directly into output, skipping a full FP32 round-trip.
            torch.add(total, part, out=total if batches.pending else output)

    @staticmethod
    def _copy_rows(source, target, src, dst):
        for name in store.SECTIONS:
            data = getattr(source, name).view(torch.uint8)
            getattr(target, name).view(torch.uint8).index_copy_(0, dst, data.index_select(0, src))

    def _score(self, run, ids: torch.Tensor, output: torch.Tensor) -> None:
        """A fixed partition for eager label reads. Neither heat nor wave lifetime changes the sum."""
        pager, stream = self.pager, current_stream()
        # Only 512 flags cross back to the host, even for long inputs.
        present = torch.zeros(store.EXPERTS + 1, dtype=torch.bool, device=ids.device)
        present.index_fill_(0, ids.flatten().long() + 1, True)
        requested = [e for e, used in enumerate(present[1:].tolist()) if used]
        library().ml5_drain(pager.host)
        table = self.table.tolist()
        total = torch.zeros_like(output, dtype=torch.promote_types(output.dtype, torch.float32))
        # Reuse the prefill workspace that b12x sizes for rows > STEP_TOKENS.
        for group in batched(requested, WAVE):
            wave = pager.waves.pop(0)
            pager.waves.append(wave)
            stream.wait_event(wave.free)
            prepared = wave.prepared[self.shape]
            wave.layer, wave.experts = self.index, {e: i for i, e in enumerate(group)}
            missing = [e for e in group if table[e] < 0]
            batches = Batches(pager, self.index, missing)
            # Small gathers bound transient space even for TP1. Use byte
            # views throughout, including the E8M0 planes and signed zeros.
            for held in batched((e for e in group if table[e] >= 0), 8):
                src = self._tensor([table[e] for e in held], torch.long)
                dst = self._tensor([wave.experts[e] for e in held], torch.long)
                self._copy_rows(self.prepared, prepared, src, dst)
            for lane, reads in batches:
                pager.copy(stream, _slots(prepared), ((lane.start + i, wave.experts[e]) for i, e in enumerate(reads)))
                lane.copied = stream.record_event()
            total += self._run_wave(run, wave, wave.experts, ids, output)
        output.copy_(total)

    def _run_wave(self, run, wave: Wave, experts: dict[int, int], ids: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """The output of the experts in a wave's slots."""
        slot_table = None
        used_entry = None
        for entry in self.pager._table_pool:
            if entry[3] is None or entry[3].query():
                host, view, gpu, _ = entry
                host.fill_(-1)
                for expert, slot in experts.items():
                    view[expert] = slot
                gpu.copy_(host, non_blocking=True)
                slot_table = gpu
                used_entry = entry
                break
        if slot_table is None:
            table = [-1] * (store.EXPERTS + 1)
            for expert, slot in experts.items():
                table[expert] = slot
            slot_table = self._tensor(table, torch.int32)
        try:
            run(wave.prepared[self.shape], slot_table[ids], output)
        finally:
            done = current_stream().record_event()
            if used_entry is not None:
                used_entry[3] = done
            wave.free = done
        return output


# --- What vLLM calls ------------------------------------------------------------------------------


@cache
def pager() -> Pager | None:
    directory = os.environ.get("ML5_EXPERT_STORE")
    if not directory:
        return None
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_tp_group

    tp, config = get_tp_group(), get_current_vllm_config()
    parallel = config.parallel_config
    parts = parallel.num_ubatches if parallel.use_ubatching else 1
    try:
        path, manifest = store.validated_pack(config.model_config.model, directory, tp.world_size, tp.rank_in_group)
        budget, staging = (float(os.environ[name]) for name in ("ML5_EXPERT_GIB", "ML5_EXPERT_STAGING_GIB"))
        layout = _layout_id(manifest, staging)
        if not all(math.isfinite(value) and value > 0 for value in (budget, staging)):
            raise ValueError("the expert and staging budgets must be finite and positive")
    except (OSError, ValueError, KeyError):
        _agree_pack(tp, parts, failed=True)
        raise
    _agree_pack(tp, parts, layout=layout)
    instance = Pager(path, budget, staging, torch.device("cuda", torch.cuda.current_device()), tp, parts, manifest=manifest)
    atexit.register(instance.save_on_exit)
    return instance


def prepare_long_prefill() -> None:
    """Return idle allocator segments once, before a large eager TP2 forward under UMA pressure."""
    p = pager()
    if p is None or p.tp != 2 or p.parts != 1 or p.reclaimed or torch.cuda.is_current_stream_capturing():
        return
    # GB10 GPU allocations and the watchdog draw from the same memory.
    # An idle rank with room, or a cache with little to give, need not drain.
    try:
        available = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:")) * 1024
    except (OSError, StopIteration, ValueError, IndexError):
        return
    floor = int(os.environ.get("ML5_MIN_FREE_GIB", "12")) << 30
    if available >= floor + (4 << 30):
        return
    idle = torch.cuda.memory_reserved(p.device) - torch.cuda.memory_allocated(p.device)
    if idle >= 512 << 20:
        logger.info("Large prefill with %d MiB available and %d MiB idle in the CUDA allocator",
                    available >> 20, idle >> 20)
        torch.cuda.empty_cache()
        p.reclaimed = True


def _layout_id(manifest, staging: float) -> int:
    """Rank and available GiB may differ. The profile shape and wave partition must agree."""
    # Reject a bad launcher setting inside the all-rank error vote, before
    # any healthy peer enters the separate slot/profile collectives.
    _pack_tp(manifest)
    mode = os.environ.get("ML5_PAGER_IO") or "auto"
    if mode not in ("auto", "pread", "uring"):
        raise ValueError(f"unknown ML5_PAGER_IO mode {mode!r}")
    data = [store.layout_digest(manifest), staging, STEP_TOKENS, WAVE, mode]
    return int.from_bytes(hashlib.sha256(json.dumps(data, sort_keys=True).encode()).digest()[:7])


def _agree_pack(tp, parts: int, failed: bool = False, *, layout: int = 0) -> None:
    """Do not strand a healthy peer in the slot/profile collectives."""
    if tp.world_size == 1:
        return
    bounds = torch.tensor([int(failed), parts, -parts, layout, -layout], device="cpu", dtype=torch.int64)
    dist.all_reduce(bounds, op=dist.ReduceOp.MAX, group=tp.cpu_group)
    if failed:
        return  # the local caller raises the original error
    if bounds[0]:
        raise RuntimeError("another rank cannot open its native expert pack")
    if bounds[1] != -bounds[2]:
        raise RuntimeError("the ranks selected different prefill microbatch counts")
    if bounds[3] != -bounds[4]:
        raise RuntimeError("the ranks selected different native packs or pager layouts")


def _number(layer_name: str) -> int:
    return int(re.search(r"\blayers\.(\d+)\.", layer_name)[1])


def routed_width(neurons: int) -> int:
    """Only paged TP3 uses the extra zero-filled lanes in the prepared tiles."""
    p = pager()
    return 3 * store.packed_width(neurons, 3) if p is not None and p.tp == 3 else neurons


def slots(experts: int) -> int:
    """How many experts of a layer vLLM allocates."""
    return experts if (p := pager()) is None else p.slots


def layer(layer_name: str) -> Layer:
    return pager().named[layer_name]


def share_waves(experts, layer) -> tuple:
    """Have b12x see the shared slots as experts like those of ``layer`` too. Returns the key to that view."""
    shapes = (*(getattr(layer, name).shape[1:] for name in _WEIGHTS),)
    for wave in pager().waves:
        if shapes in wave.prepared:
            continue
        sizes = [WAVE * shape.numel() for shape in shapes]
        parts = [part.view(WAVE, *shape) for part, shape in zip(wave.storage[: sum(sizes)].split(sizes), shapes)]
        experts.quant_config._w1.scale, experts.quant_config._w2.scale = parts[1], parts[3]
        wave.prepared[shapes] = experts._prepare_experts(
            w1=parts[0], w2=parts[2], activation=layer.activation, params_dtype=experts.moe_config.in_dtype
        )
        start, end = wave.storage.data_ptr(), wave.storage.data_ptr() + wave.storage.nbytes
        assert all(start <= base < end for base in _slots(wave.prepared[shapes]).base), "b12x has made a copy"
    return shapes


def attach(layer, prepared, shape: tuple) -> Layer:
    """Fill the slots of a layer, whose weights b12x has prepared."""
    from vllm.model_executor.layers.fused_moe.b12x import score_in_order

    paged = pager().named[layer.layer_name] = Layer(pager(), _number(layer.layer_name), prepared, shape)
    paged.scoring = score_in_order
    return paged
