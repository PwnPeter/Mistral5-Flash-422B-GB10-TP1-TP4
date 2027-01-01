# SPDX-License-Identifier: Apache-2.0
"""Lossless MXFP8 for b12x. Commit a shape only after byte, product and timing checks."""
import ctypes
import logging
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from ml5_spark import STRANDS_CAP_MIB, sm121

logger = logging.getLogger("vllm.ml5_spark.strands")
TRIAL_BYTES = 48 << 20  # rotate more than one Spark L2 through the graph
ROWS = range(1, 17)
MARGIN = 0.98

# Logical split count and effective warps per split. All 16 row counts agree
# on SM121 for these K. test_strands checks the pinned b12x planner.
LAYOUT = {
    384: (1, 3), 512: (1, 4), 640: (1, 2), 896: (1, 2),
    1792: (1, 4), 2048: (4, 8), 2432: (2, 1), 2816: (2, 2),
    3840: (2, 3), 5632: (2, 4), 7552: (2, 1),
}


class Args(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ("data", "headers", "planes", "scales", "values", "x", "y", "partials")] + [
        (name, ctypes.c_int) for name in ("rows", "n", "k", "splits", "warps", "deep")
    ]


@dataclass
class Strands:
    data: torch.Tensor
    headers: torch.Tensor
    planes: torch.Tensor
    scales: torch.Tensor
    n: int
    k: int
    across: frozenset[int]
    rows: frozenset[int] = frozenset(ROWS)
    deep: frozenset[int] = frozenset()
    prefetched: torch.Tensor | None = None
    # Unplanned callers keep a native fallback for a partial mask.
    keep_plain: bool | None = None

    @property
    def nbytes(self):
        return self.data.nbytes + self.headers.nbytes + self.planes.nbytes + self.scales.nbytes


@cache
def _kernel():
    lib = ctypes.CDLL(os.environ.get("ML5_STRANDS_LIB") or str(Path(__file__).with_name("libml5_strands.so")))
    if lib.ml5_strands_abi_v2() != ctypes.sizeof(Args):
        raise RuntimeError("Strands argument layout disagrees with libml5_strands")
    lib.ml5_strands.argtypes = [ctypes.c_void_p, ctypes.POINTER(Args), ctypes.c_void_p]
    return lib.ml5_strands


def _launch(p, rows, values=None, x=None, y=None, raw=None):
    splits, warps = LAYOUT.get(p.k, (1, 1))
    scratch = x.new_empty((splits, rows, p.n), dtype=torch.float32) if rows in p.across else None
    tensors = (p.data, p.headers, p.planes, p.scales, values, x, y, scratch)
    args = Args(*(a.data_ptr() if a is not None else None for a in tensors), rows, p.n, p.k, splits, warps, rows in p.deep)
    stream = torch.cuda.current_stream(p.data.device).cuda_stream if p.data.is_cuda else 0
    sm121._check(_kernel()(stream, ctypes.byref(args), None if raw is None else raw.data_ptr()))


def pack(values, scales):
    """Keep the original E4M3 bytes, including signed zeros, and transpose UE8M0 pairs for MMA."""
    n, k = values.shape
    if (not n or not k or n % 16 or k % 128 or n * k >= 2**31
            or values.dtype not in (torch.float8_e4m3fn, torch.uint8)
            or not values.is_contiguous() or values.data_ptr() % 16
            or scales.shape != (n, k // 32) or scales.element_size() != 1
            or scales.device != values.device or not scales.is_contiguous()):
        raise ValueError("need contiguous 16 by 128 MXFP8 tiles with 1 by 32 scales")
    tiled = scales.view(torch.uint8).view(n // 16, 2, 8, k // 64, 2).permute(0, 3, 2, 4, 1).contiguous()
    tiles = n * k // 1024
    data = values.new_empty((tiles, 224), dtype=torch.int32)
    raw = data.new_empty((tiles, 32))
    splits, warps = LAYOUT.get(k, (1, 1))
    p = Strands(data, data.new_empty((tiles, 2)), raw, tiled, n, k, frozenset(ROWS) if splits * warps > 8 else frozenset())
    _launch(p, -2, values=values)
    ends = p.headers[:, 1].cumsum(0, dtype=torch.int32)
    p.headers[:, 1].copy_(ends)
    p.planes = raw.new_empty((int(ends[-1]) + 3) & ~3)  # deep prefetch rounds to 16 bytes
    _launch(p, -1, raw=raw)
    return p


def unpack(p):
    values = p.data.new_empty((p.n, p.k), dtype=torch.float8_e4m3fn)
    _launch(p, 0, values=values)
    return values


@contextmanager
def unpacked_beside(layer, side):
    """Unpack a released matrix during its eager SP gather, for the next restore only."""
    coded = getattr(layer, "_ml5_strands", None)
    if (coded is None or side is None or layer.b12x_mxfp8_packed_weight.weight.values.numel()
            or torch.cuda.is_current_stream_capturing()):
        yield
        return
    main = torch.cuda.current_stream()
    # Allocate on the consumer stream so its next allocation can reuse the storage.
    values = coded.data.new_empty((coded.n, coded.k), dtype=torch.float8_e4m3fn)
    side.wait_stream(main)
    try:
        with torch.cuda.stream(side):
            _launch(coded, 0, values=values)
        yield
    finally:
        main.wait_stream(side)
    coded.prefetched = values


def multiply(p, x):
    if (x.ndim != 2 or x.shape[0] not in ROWS or x.shape[1] != p.k
            or x.device != p.data.device or x.dtype != torch.bfloat16
            or not x.is_contiguous() or x.data_ptr() % 16):
        raise ValueError("Strands needs 1..16 aligned contiguous BF16 rows")
    y = x.new_empty((x.shape[0], p.n))
    _launch(p, x.shape[0], x=x, y=y)
    return y


def restore(weight, coded):
    """One temporary for a native GEMM. The original b12x MMA scale tensor stays resident."""
    if weight.weight.values.numel():
        return weight
    values, coded.prefetched = coded.prefetched, None
    return replace(weight, weight=replace(weight.weight, values=unpack(coded) if values is None else values))


def _checked(weight):
    if weight.weight.scale_rows is None or getattr(weight.weight, "values_tiled", None) is not None:
        raise ValueError("need a single matrix with compact scales")
    values, scales = weight.weight.values, weight.weight.scale_rows[0]
    coded = pack(values, scales)
    original = coded.scales.permute(0, 4, 2, 1, 3).reshape_as(scales)
    values_ok = (unpack(coded).view(torch.uint8) == values.view(torch.uint8)).all()
    scales_ok = (original == scales.view(torch.uint8)).all()
    if not (values_ok & scales_ok):
        raise ValueError("MXFP8 round trip lost bits")
    return coded


def _released(weight, coded):
    if coded.keep_plain or (coded.keep_plain is None and len(coded.rows) != len(ROWS)):
        return 0
    native = weight.weight.values.nbytes + weight.weight.scale_rows.nbytes
    return native


def _install(layer, coded):
    weight = layer.b12x_mxfp8_packed_weight
    if _released(weight, coded):
        empty = weight.weight.values.new_empty(0)
        layer.b12x_mxfp8_packed_weight = replace(weight, weight=replace(weight.weight, values=empty, scale_rows=None))
    layer._ml5_strands = coded


def _capture(call):
    call()  # initialize lazy state outside capture
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    try:
        results = call()
    finally:
        graph.capture_end()
    graph.replay()
    return graph, results


def _time(graphs, event_pool=None):
    """Rotate all schedules between timed replays. Hold every output until the last replay."""
    pairs = [[] for _ in graphs]
    active = [i for i, graph in enumerate(graphs) if graph is not None]
    # Each rotation is on one stream. Once its last event has completed
    # and all intervals have been read, the next window can reuse every
    # pair. Keep the pool local to this shape and device.
    if event_pool is None:
        event_pool = []
    while len(event_pool) < 5 * len(active):
        event_pool.append((torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)))
    events = iter(event_pool)
    for _ in range(5):
        for i in active:
            start, stop = next(events)
            start.record()
            graphs[i][0].replay()
            stop.record()
            pairs[i].append((start, stop))
        active.append(active.pop(0))
    stop.synchronize()
    return [sorted(a.elapsed_time(b) for a, b in events)[2] * 1000 if events else float("inf") for events in pairs]


def _price(graphs, event_pool=None):
    """Median of three local relative costs. Each window rotates five replays.

    Compare against the native graph in the *same* window before reducing
    across ranks. A failed measurement never becomes a vote for installation.
    """
    windows = [_time(graphs, event_pool) for _ in range(3)]
    native = [row[0] for row in windows]
    if not all(math.isfinite(t) and t > 0 for t in native):
        return [math.inf] * len(graphs)
    base = median(native)
    return [base] + [
        base * median(t / ref for t, ref in zip(column, native))
        if all(math.isfinite(t) and t > 0 for t in column) else math.inf
        for column in list(zip(*windows))[1:]
    ]


def _sample_count(n, k):
    # Even the literal plane alone must cycle through more than one Spark L2.
    return -(-TRIAL_BYTES // (n * k * 7 // 8))


def _rotation(weights, packed):
    """Give singletons and small classes distinct cold addresses on both paths."""
    weights, packed = list(weights), list(packed)
    p = packed[0]
    while len(weights) < _sample_count(p.n, p.k):
        w = weights[0].weight
        copy = replace(w, values=w.values.clone(), scale_rows=w.scale_rows.clone(), scale_mma=w.scale_mma.clone())
        weights.append(replace(weights[0], weight=copy))
        packed.append(replace(p, data=p.data.clone(), headers=p.headers.clone(), planes=p.planes.clone(), scales=p.scales.clone()))
    return weights, packed


def _trial(weights, packed, modes):
    from b12x.gemm import mxfp8_linear

    weights, packed = _rotation(weights, packed)
    device = packed[0].data.device
    x = torch.randn(16, packed[0].k, device=device, dtype=torch.bfloat16,
                    generator=torch.Generator(device=device).manual_seed(4107))
    times, event_pool = [], []
    for rows in ROWS:
        def native():
            return [mxfp8_linear.mm(x[:rows], weight, expected_m=rows) for weight in weights]

        def coded():
            return [multiply(p, x[:rows]) for p in packed]

        try:
            graphs = [_capture(native)]
        except (RuntimeError, ValueError) as error:
            logger.warning("Strands [%d,%d] M=%d b12x trial failed: %s", packed[0].n, packed[0].k, rows, error)
            times.append([float("inf")] * (1 + len(modes)))
            continue
        for mode in modes:
            for p in packed:
                p.across = frozenset(ROWS) if mode == "split" else frozenset()
                p.deep = frozenset(ROWS) if mode == "deep" else frozenset()
            try:
                graphs.append(_capture(coded))
            except (RuntimeError, ValueError) as error:
                logger.warning("Strands [%d,%d] M=%d %s rejected: %s", p.n, p.k, rows, mode, error)
                graphs.append(None)
        sample = _price(graphs, event_pool)
        reference = torch.cat(graphs[0][1])
        finite = reference.isfinite().all()
        ref = reference.view(torch.int16)
        valid = [i for i in range(1, len(graphs)) if graphs[i] is not None]
        matches = [finite & (ref == torch.cat(graphs[i][1]).view(torch.int16)).all() for i in valid]
        for i, ok in zip(valid, torch.stack(matches).tolist() if matches else ()):
            if not ok:
                logger.warning("Strands [%d,%d] M=%d %s replay mismatch", p.n, p.k, rows, modes[i-1])
                sample[i] = float("inf")
        times.append(sample)
        del graphs
    return torch.tensor(times, dtype=torch.float64, device="cpu")


def _choose(times):
    """The fastest valid common schedule per M. -1 leaves that row count on b12x."""
    valid = torch.isfinite(times) & (times > 0)
    candidates = times[:, 1:].masked_fill(~valid[:, 1:], float("inf"))
    best, winners = candidates.min(1)
    return winners.masked_fill(~valid[:, 0] | (best > MARGIN * times[:, 0]), -1).tolist()


def _modes(k):
    splits, warps = LAYOUT[k]
    if splits * warps > 8:
        return ["split"]
    modes = ["CTA", "split"] if splits > 1 else ["CTA"]
    if k // (64 * splits * warps) >= 5:
        modes.append("deep")
    return modes


def _calibrate(layers, n, k, group, budget, mixed=None):
    modes = _modes(k)
    samples = layers[:_sample_count(n, k)]
    packed = None
    try:
        weights = [l.b12x_mxfp8_packed_weight for l in samples]
        packed = [_checked(w) for w in weights]
        times = _trial(weights, packed, modes)
        del weights
    except (ValueError, RuntimeError) as error:
        logger.warning("Strands [%d,%d] stays native: %s", n, k, error)
        times = torch.full((len(ROWS), 1 + len(modes)), float("inf"), dtype=torch.float64, device="cpu")
    # A fast rank must never hide a regression on the slowest link in the chain.
    valid = torch.isfinite(times) & (times > 0)
    relative = (times / times[:, :1]).masked_fill(~(valid & valid[:, :1]), float("inf"))
    if group.world_size > 1:
        torch.distributed.all_reduce(relative, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group)
    choices = _choose(relative)
    retain = any(getattr(layer, "_ml5_keep_plain", False) for layer in layers)
    if mixed is not None and (retain or -1 in choices) and any(i >= 0 for i in choices):
        # For a streamed matrix both time and cost scale with bytes. Rank by fractional
        # gain at C1..4 verification sizes. Every peer must sort on the same MAX vote.
        gain = sum(1 - relative[m-1, choices[m-1]+1].item()
                   for m in (1, 2, 3, 4, 6, 8, 9, 12, 16) if choices[m-1] >= 0)
        mixed.append((gain, n, k, times, choices))
        return 0, 0
    return _commit(layers, n, k, group, budget, times, choices, packed)


def _commit(layers, n, k, group, budget, times, choices, packed=None):
    modes = _modes(k)
    count_per_batch = _sample_count(n, k)
    rows = frozenset(r for r, i in zip(ROWS, choices) if i >= 0)
    across = frozenset(r for r, i in zip(ROWS, choices) if i >= 0 and modes[i] == "split")
    deep = frozenset(r for r, i in zip(ROWS, choices) if i >= 0 and modes[i] == "deep")
    done = saved = 0
    # Commit a rotation at a time so an all-M win never stages a whole class twice.
    while rows and done < len(layers):
        batch = layers[done:done + count_per_batch]
        ready = []
        pending = saved
        for i, layer in enumerate(batch):
            keep_plain = getattr(layer, "_ml5_keep_plain", len(rows) < len(ROWS))
            if keep_plain and budget + pending < n * k * 7 // 8:
                break
            try:
                w = layer.b12x_mxfp8_packed_weight
                p = packed[i] if done == 0 and packed is not None else _checked(w)
            except (ValueError, RuntimeError) as error:
                logger.warning("Strands [%d,%d] remaining weights stay native: %s", n, k, error)
                break
            p.rows, p.across, p.deep = rows, across, deep
            p.keep_plain = keep_plain
            delta = _released(w, p) - p.nbytes
            if budget + pending + delta < 0:
                break
            pending += delta
            ready.append((p, pending))
        take = len(ready)
        if group.world_size > 1:
            # A full rank or a failed byte check limits every rank to the same prefix.
            count = torch.tensor(take, device="cpu")
            torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
            take = int(count)
        for layer, (p, saved) in zip(batch, ready[:take]):
            _install(layer, p)
        done += take
        if take < len(batch):
            break
    mask = "".join("-" if i < 0 else modes[i][0].upper() for i in choices)
    logger.info("Strands %d/%d [%d,%d] M=1..16 mask=%s rotation=%d replay_us b12x/%s %s saved_bytes=%d",
                done, len(layers), n, k, mask, count_per_batch, "/".join(modes),
                " ".join("/".join(f"{t:.1f}" for t in row) for row in times.tolist()), saved)
    return done, saved


def _agreed_credit(group, credit):
    available = torch.tensor(credit, dtype=torch.int64, device="cpu")
    torch.distributed.all_reduce(available, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    return int(available)


def _plan_copies(layers, n, k, choices, remaining):
    """Reserve every outstanding encoding before buying any second copies.

    At worst every tile has a literal exception plane. Replacing the
    original values and compact scales then costs just the two header
    words per 1024 values. This bound also covers the last plane's padding.
    Existing MMA scales stay live in either layout. Reprice each class
    with the actual savings of its predecessors on the tightest rank.
    """
    cost = n * k * 33 // 32
    for layer in layers:
        keep = (-1 in choices or layer._ml5_keep_plain) and cost <= remaining
        layer._ml5_keep_plain = keep
        if keep:
            remaining -= cost


@torch.inference_mode()
def prepare(models, group):
    """After native warmup, before graph capture. Hold only one shape's trial weights at a time."""
    classes = {}
    seen = set()
    overlapped = set()
    for model in models:
        for layer in model.modules():
            # Only a voted GDP or QKV gather can hide reconstruction.
            if getattr(layer, "_ml5_gdp_gather", None) is not None:
                overlapped.add(id(layer.wqkv_gate))
            if getattr(layer, "_ml5_qkv_gather", None) is not None:
                overlapped.add(id(layer.qkv_proj))
            w = getattr(layer, "b12x_mxfp8_packed_weight", None)
            if w is None or hasattr(layer, "_ml5_strands") or getattr(layer, "_ml5_prefill_only", False) or id(layer) in seen:
                continue
            seen.add(id(layer))
            n, k = w.out_features, w.in_features
            # Above 1536 N tiles b12x drops split-K, including TP1's GDP gate.
            if n > 1536 * 16 and k in LAYOUT and LAYOUT[k][0] > 1:
                continue
            if n % 16 == 0 and k in LAYOUT and w.padded_in_features == k:
                classes.setdefault((n, k), []).append(layer)
    if not classes:
        return
    if group.world_size in (3, 4):
        for layers in classes.values():
            for layer in layers:
                layer._ml5_keep_plain = id(layer) not in overlapped
    del w
    _kernel()  # A missing library or incompatible ABI must fail before calibration.
    start, before = perf_counter(), torch.cuda.memory_allocated()
    done = saved = 0
    cap = STRANDS_CAP_MIB if group.world_size in (3, 4) else 0
    budget = min(cap, max(0, int(os.environ.get("ML5_STRANDS_MIB", 0)))) << 20
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Release all-M winners first. Defer only timing tables, never whole packed classes.
        mixed = []
        for n, k in sorted(classes):
            used, delta = _calibrate(classes[n, k], n, k, group, budget + saved, mixed)
            done += used
            saved += delta
        # A plain prefill copy must never price a winning decode matrix
        # out of the installation. Keep TP3's existing safety reserve.
        reserve = (200 << 20) if group.world_size == 3 else 0
        resident = group.world_size in (3, 4)
        if resident:
            # Mixed masks may need b12x even during decode. Then prefer
            # small matrices to avoid more eager unpack launches per MiB.
            mixed.sort(key=lambda plan: (-1 not in plan[4], plan[1] * plan[2], -plan[0]))
            reserved = sum(len(classes[n, k]) * (n * k // 128) for _, n, k, _, _ in mixed)
            native_need = sum(len(classes[n, k]) * (n * k * 33 // 32)
                              for _, n, k, _, choices in mixed if -1 in choices)
        else:
            # Paged TP2 runs release-only Strands (ML5_STRANDS_MIB=0): commit all-M
            # winners that strictly free UMA RAM and skip mixed plain-retained copies.
            if group.world_size == 2 and os.environ.get("ML5_EXPERT_STORE"):
                mixed.clear()
            else:
                mixed.sort(key=lambda plan: -plan[0])
        while mixed:
            credit = max(0, budget + saved - reserve)
            if resident:
                # A rank-local branch here can put different geometry classes
                # in the same collective. Vote *before* selecting either end.
                credit = _agreed_credit(group, credit)
                release = native_need > credit - reserved and native_need > 0 and -1 not in mixed[-1][4]
                _, n, k, times, choices = mixed.pop(-1 if release else 0)
                layers = classes[n, k]
                cost = n * k * 33 // 32
                if -1 in choices:
                    native_need -= len(layers) * cost
                # A partially funded class may pay for another native
                # copy itself. Even with an empty literal plane, its saving
                # over the reserved bound is at most 1/8 byte per element.
                # Install the inevitable releases first, then vote once more.
                spare = credit - reserved
                possible = (spare + len(layers) * n * k // 8) // cost
                if not release and max(0, spare // cost) < possible < len(layers):
                    head, layers = layers[:-possible], layers[-possible:]
                    _plan_copies(head, n, k, choices, 0)
                    used, delta = _commit(head, n, k, group, credit, times, choices)
                    done += used
                    saved += delta
                    reserved -= len(head) * (n * k // 128)
                    if used < len(head):
                        # The common prefix ended at a failed byte check
                        # or allocation. Do not jump past it on any rank.
                        reserved -= len(layers) * (n * k // 128)
                        continue
                    credit = _agreed_credit(group, max(0, budget + saved - reserve))
                _plan_copies(layers, n, k, choices, 0 if release else credit - reserved)
                reserved -= len(layers) * (n * k // 128)
            else:
                _, n, k, times, choices = mixed.pop(0)
                layers = classes[n, k]
            used, delta = _commit(layers, n, k, group, credit, times, choices)
            done += used
            saved += delta
    stream.synchronize()
    torch.cuda.empty_cache()
    kept = sum(hasattr(layer, "_ml5_strands") and bool(layer.b12x_mxfp8_packed_weight.weight.values.numel())
               for layers in classes.values() for layer in layers)
    logger.info("Strands active=%d candidates=%d saved_bytes=%d allocated_delta=%d pack_bench_s=%.3f "
                "plain_retained=%d budget_mib=%d", done, len(seen), saved, torch.cuda.memory_allocated() - before,
                perf_counter() - start, kept, budget >> 20)
