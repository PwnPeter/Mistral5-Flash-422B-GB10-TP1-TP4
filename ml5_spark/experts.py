# SPDX-License-Identifier: Apache-2.0
"""The experts on an NVMe drive, for one and two Sparks.

    python3 -m ml5_spark.experts /model /model/ml5-ranks --tp 2

writes one file for each rank: its share of every expert, tiled exactly as b12x's kernels read it from
memory, one record per expert. The pager (pager.py) reads records at run time, so they are whole 4 KiB
blocks, for O_DIRECT. The .json next to it says where each layer is. `launch.sh pack` runs this, once.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import math
import os
import re
import shutil
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass
from itertools import accumulate, chain
from pathlib import Path

import torch
import torch.distributed as dist

from ml5_spark.snapshot import host_buffer, uncached

EXPERTS = 512
BLOCK = 4096
TILE = 256  # a rank's neurons fill whole tiles, or b12x would make copies of them
DISK_RESERVE_GIB = 3  # what a store leaves free
PACK_FORMAT_VERSION = "ml5-b12x-mxfp4-native-v1"  # bump only for an incompatible on-disk representation
BATCH = 64  # experts at a time
THREADS = 16
PAGED_AHEAD = 512 << 20
AHEAD = 2 << 30  # bytes of the checkpoint that wait for vLLM
SWAP = 256 << 20  # bytes of the matrices that the ranks read together, each time
DTYPES = {"U8": torch.uint8, "BF16": torch.bfloat16, "F32": torch.float32}  # all that Mistral's has
SECTIONS = ("w1_fp4", "w1_blockscale", "w2_fp4", "w2_blockscale")  # b12x's names, in the order of a record
PARTS = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")  # the checkpoint's
Rows = slice | tuple[slice, slice]  # one part of a tensor, or two


def store_path(directory: str, tp: int, rank: int) -> Path:
    return Path(directory, f"experts-{rank}of{tp}.bin")


def key(model_dir: str) -> str:
    """A read-only checkpoint identity, independent of the serving image and mount point."""
    files = []
    for path in sorted(Path(model_dir).glob("*.safetensors")):
        stat = path.stat()
        files.append((path.name, stat.st_size, stat.st_mtime_ns))
    return hashlib.sha256(json.dumps([files, PACK_FORMAT_VERSION]).encode()).hexdigest()


def layout_digest(index: dict) -> str:
    """A rank-independent description. Older v1 manifests need no rewrite."""
    geometry = [index["format"], index["key"], index["tp"], index["layers"]]
    return hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()


def find(model_dir: str, directory: str, tp: int, rank: int) -> Path:
    return validated_pack(model_dir, directory, tp, rank)[0]


def validated_pack(model_dir: str, directory: str, tp: int, rank: int) -> tuple[Path, dict]:
    """Return the manifest that passed validation, without a second unverified read."""
    flag = " --paged-tp3" if tp == 3 else ""
    path = store_path(directory, tp, rank)
    remedy = f"write it with `launch.sh pack --tp {tp}{flag}` on the node that has the checkpoint's drive"
    manifest = path.with_suffix(".json")
    if not manifest.exists():
        raise FileNotFoundError(f"no {manifest}: {remedy}")
    try:
        index = json.loads(manifest.read_text())
        if (index["format"], index["key"], index["tp"], index["rank"]) != (PACK_FORMAT_VERSION, key(model_dir), tp, rank):
            raise ValueError
        expected, seen = 0, set()
        for entry in index["layers"]:
            sections = entry["sections"]
            if (type(entry["layer"]) is not int or entry["layer"] < 0 or entry["layer"] in seen
                    or type(entry["offset"]) is not int or entry["offset"] != expected
                    or type(entry["bytes"]) is not int or len(sections) != len(SECTIONS)
                    or any(type(n) is not int or n <= 0 or n % 16 for n in sections)
                    or entry["bytes"] != -(-sum(sections) // BLOCK) * BLOCK):
                raise ValueError
            seen.add(entry["layer"])
            expected += EXPERTS * entry["bytes"]
        if not expected or path.stat().st_size != expected:
            raise ValueError
        if "layout_sha256" in index and index["layout_sha256"] != layout_digest(index):
            raise ValueError
    except (ValueError, KeyError, TypeError, FileNotFoundError) as error:
        raise ValueError(f"{path} is incomplete or from another checkpoint or pack format: {remedy}") from error
    return path, index


def moe_layers(names: Iterable[str], pattern: str) -> list[tuple[int, str]]:
    """The layers that have experts in the checkpoint, as (vLLM's number, prefix of their names).

    The checkpoint counts attention, GDP and dense layers one by one, and has an MoE under the number of the
    attention or GDP before it. vLLM's block is an attention or GDP and what follows it. The draft model's
    layer comes after the last block."""
    blocks = [*accumulate(kind in "M*" for kind in pattern)]  # up to and with each number
    found = {match[1] for name in names if (match := re.fullmatch(r"(mtp_layers\.0|layers\.\d+)\.experts\.0\.w1\.weight", name))}
    target = sorted(int(prefix.removeprefix("layers.")) for prefix in found - {"mtp_layers.0"})
    return [(blocks[i] - 1, f"layers.{i}.") for i in target] + [(blocks[-1], "mtp_layers.0.")] * ("mtp_layers.0" in found)


@dataclass
class Swap:
    """Matrices that the ranks read together, because each needs other columns of them.

    A file has a matrix row by row, so each rank would have to read it whole. With this, each reads its share of the rows, and
    they swap: a rank gets its columns of all rows, and has them of the others."""

    group: dist.ProcessGroup  # of gloo: from memory to memory, on the cable of the control address
    rank: int
    size: int
    columns: Callable[[str], Sequence[slice] | None]  # each rank's. None: a tensor that every rank reads for itself
    broken: bool = False  # one did not go through: the next would meet the others' in its place
    bytes: int = 0  # that came from the others
    seconds: float = 0.0  # that it took, with the waits for the slowest

    def __call__(self, got: torch.Tensor, sizes_got: list[int], sent: torch.Tensor, sizes_sent: list[int]) -> None:
        began = time.perf_counter()
        try:
            dist.all_to_all_single(got, sent, sizes_got, sizes_sent, group=self.group)
        except Exception as error:
            raise RuntimeError("the ranks could not swap the columns of the experts: with ML5_LOAD_EXCHANGE=0 each reads all of them") from error
        self.seconds += time.perf_counter() - began
        self.bytes += len(got) - sizes_got[self.rank]


def _pieces(spans: list[list[tuple[slice, slice]]]) -> tuple[torch.Tensor, list[list[torch.Tensor]], list[int]]:
    """For each rank these rows and columns of some matrices: a buffer that holds them all, each of them in it, and each rank's bytes."""
    shapes = [[(rows.stop - rows.start, columns.stop - columns.start) for rows, columns in one] for one in spans]
    sizes = [[rows * columns for rows, columns in one] for one in shapes]
    buffer = host_buffer(sum(map(sum, sizes)), torch.uint8)
    pieces = iter(buffer.split([*chain(*sizes)]))
    return buffer, [[next(pieces).view(shape) for shape in one] for one in shapes], [*map(sum, sizes)]


def trim() -> None:
    """Return freed CPU arenas to the UMA allocator where libc supports it."""
    release = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if release is not None:
        release(0)


class Checkpoint:
    """The tensors of a directory of safetensors files. Its reads run in parallel, unlike those of an mmap."""

    def __init__(self, directory: str, *, paged: bool = False):
        self.paged = paged
        self.opened = ExitStack()
        with self.opened as opened:
            self._open(directory)
            self.opened = opened.pop_all()

    def close(self) -> None:
        self.opened.close()

    def _open(self, directory: str) -> None:
        self.places: dict[str, tuple[int, int, list[int], torch.dtype]] = {}
        for path in sorted(Path(directory).glob("*.safetensors")):
            fd = os.open(path, os.O_RDONLY)
            self.opened.callback(os.close, fd)
            if hasattr(os, "posix_fadvise"):  # what lies behind a part is for another rank: no read-ahead over NFS
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            header = int.from_bytes(os.pread(fd, 8, 0), "little")
            entries = json.loads(os.pread(fd, header, 8))
            entries.pop("__metadata__", None)
            self.places |= {n: (fd, 8 + header + e["data_offsets"][0], e["shape"], DTYPES[e["dtype"]]) for n, e in entries.items()}

    def read(self, name: str, rows: Rows = slice(None), pool: Executor | None = None) -> torch.Tensor:
        """A tensor. Of one that is given ``rows``, the others are memory that was never written."""
        _, _, shape, dtype = self.places[name]
        tensor = host_buffer(shape, dtype)
        for section in (rows,) if isinstance(rows, slice) else rows:
            part = tensor[section] if shape else tensor
            if pool is None:
                self._fill(part, name, part.storage_offset() * dtype.itemsize)
            else:
                jobs = [pool.submit(self._fill, block, name, block.storage_offset() * dtype.itemsize)
                        for block in part.chunk(THREADS) if block.numel()]
                for job in jobs:
                    job.result()
        return tensor

    def _fill(self, part: torch.Tensor, name: str, start: int) -> None:
        """Consecutive rows of a tensor, from this byte of it on."""
        fd, offset, _, _ = self.places[name]
        view = memoryview(part.reshape(-1).view(torch.uint8).numpy())
        done = 0
        while done < len(view):
            n = os.preadv(fd, [view[done:]], offset + start + done)
            if n == 0:
                raise EOFError(f"{name} is cut off")
            done += n
        if self.paged and done and hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, offset + start, done, os.POSIX_FADV_DONTNEED)

    def nbytes(self, name: str) -> int:
        return math.prod(self.places[name][2]) * self.places[name][3].itemsize

    def weights(self, wanted: Callable[[str], bool], rows: Callable[[str], Rows], swap: Swap | None = None) -> Iterator[tuple[str, torch.Tensor]]:
        """The wanted tensors in the order of the files, while threads read those that follow. What the ranks read together comes
        in batches, each where its first tensor is."""
        ahead: deque[tuple[list[str], Future, int]] = deque()
        waiting = 0
        limit = PAGED_AHEAD if self.paged else AHEAD
        with ThreadPoolExecutor(THREADS) as pool, ThreadPoolExecutor(1) as wire:  # one thread: all ranks swap in the same order
            for names in self._units(filter(wanted, self.places), swap):
                size = sum(map(self.nbytes, names))
                while ahead and waiting + size > limit:
                    first, read, its_size = ahead.popleft()
                    yield from zip(first, read.result(), strict=True)
                    waiting -= its_size
                    del read
                # Each vocabulary matrix drains the queue. Stripe its local rows across the idle readers.
                if size > limit and names[0] in ("output.weight", "tok_embeddings.weight"):
                    trim()
                    yield names[0], self.read(names[0], rows(names[0]), pool)
                    trim()
                    continue
                if swap and swap.columns(names[0]):
                    read = self._read_together(names, swap, pool, wire)
                else:
                    read = pool.submit(lambda name, rows: [self.read(name, rows)], names[0], rows(names[0]))
                ahead.append((names, read, size))
                waiting += size
            while ahead:
                first, read, _ = ahead.popleft()
                yield from zip(first, read.result(), strict=True)

    def _units(self, names: Iterable[str], swap: Swap | None) -> list[list[str]]:
        """What is read at once: a tensor, or a batch of those that the ranks read together. The same on every rank."""
        units, batch, size = [], [], 0
        for name in names:
            if swap is None or swap.columns(name) is None:
                units.append([name])
                continue
            if not batch or size + self.nbytes(name) > SWAP:
                batch, size = [], 0
                units.append(batch)
            batch.append(name)
            size += self.nbytes(name)
        return units

    def _read_together(self, names: list[str], swap: Swap, pool: Executor, wire: Executor) -> Future:
        """Matrices of bytes with this rank's columns in them, from its own share of their rows and what the others send of theirs."""
        ranks, columns = range(swap.size), [swap.columns(name) for name in names]
        heights = [self.places[name][2][0] for name in names]
        rows = [[slice(n * r // swap.size, n * (r + 1) // swap.size) for r in ranks] for n in heights]
        sent, to, sizes_sent = _pieces([[(rows[t][swap.rank], columns[t][r]) for t in range(len(names))] for r in ranks])

        def read(t: int) -> None:
            own, width = rows[t][swap.rank], self.places[names[t]][2][1]
            part = torch.empty((own.stop - own.start, width), dtype=torch.uint8, device="cpu")
            self._fill(part, names[t], own.start * width)
            for r in ranks:
                to[r][t].copy_(part[:, columns[t][r]])

        def finish() -> list[torch.Tensor]:
            nonlocal sent, to
            if swap.broken:
                raise RuntimeError("an earlier swap of the experts' columns failed")
            swap.broken = True
            # All participants must stop before any rank enters a failed batch.
            error = next((f.exception() for f in reads if f.exception() is not None), None)
            failed = torch.tensor(int(error is not None), device="cpu")
            dist.all_reduce(failed, group=swap.group)
            if error is not None:
                raise error
            if failed.item():
                raise RuntimeError("another rank could not read the experts' columns")
            got, of, sizes_got = _pieces([[(rows[t][r], columns[t][swap.rank]) for t in range(len(names))] for r in ranks])
            swap(got, sizes_got, sent, sizes_sent)
            swap.broken = False
            del sent, to  # before as much is taken again
            return [self._with_columns(names[t], columns[t][swap.rank], [of[r][t] for r in ranks]) for t in range(len(names))]

        reads = [pool.submit(read, t) for t in range(len(names))]
        return wire.submit(finish)

    def _with_columns(self, name: str, columns: slice, parts: list[torch.Tensor]) -> torch.Tensor:
        """The whole matrix, of which only these columns are there. They lie one row after the other and take no more memory than
        that: what is asked of other columns comes from other rows."""
        height, width = self.places[name][2]
        own = columns.stop - columns.start
        memory = torch.empty(width + height * own + width, dtype=torch.uint8, device="cpu")
        torch.cat(parts, out=memory[width : width + height * own].view(height, own))
        return memory.as_strided((height, width), (own, 1), width - columns.start)


def prepare_experts(w1: torch.Tensor, s1: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor):
    """Reference b12x layout for comparisons. Its scale clamp precludes using it to write packs."""
    from vllm.model_executor.layers.fused_moe import b12x as adapter
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    fused_moe = adapter._require_b12x_fused_moe()
    mode, source, layout = adapter._B12X_MOE_MODES["mxfp4", "mxfp8"]
    count, one = len(w1), torch.ones(len(w1), device=w1.device)
    plan = fused_moe.plan_weights(
        quant_modes=mode, source_format=source, w13_layout=layout, params_dtype=torch.bfloat16,
        activation=adapter._b12x_activation_name(MoEActivation.CLAMPED_RELU2_NO_MUL),
        num_experts=count, hidden_size=w2.shape[1], intermediate_size=2 * w2.shape[2],
    )  # fmt: skip
    return fused_moe.prepare_weights(
        plan=plan, params_dtype=torch.bfloat16, a1_gscale=one, a2_gscale=one,
        w1_fp4=w1, w1_blockscale=s1, w1_global_scale=one, w2_fp4=w2, w2_blockscale=s2, w2_global_scale=one,
    )  # fmt: skip


def pack(w1: torch.Tensor, s1: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
    """Tile the two native matrices directly into b12x standard W4A8 records.

    Equivalent to _copy_qweight_to_w4a8_rp_inplace and _copy_scale_grid_to_w4a8_sfb_inplace
    for ungated, unpadded 256 x 128 tiles. Each view also works on a strided TP2 slice.
    No intermediate unpack, sign normalization, scale clamp, or concatenation.
    """
    experts, n, k = len(w1), w1.size(1), w2.size(1)
    parts = (w1, s1, w2, s2)
    if n % TILE or k % TILE or any(
        part.dtype != torch.uint8 or part.shape != (experts, rows, columns // divisor)
        for part, rows, columns, divisor in zip(parts, (n, n, k, k), (k, k, n, n), (2, 32, 2, 32), strict=True)
    ):
        raise ValueError("the native expert planes must fill whole b12x tiles")
    sizes = [part.nbytes // experts for part in parts]
    padding = -sum(sizes) % BLOCK
    records = w1.new_empty((experts, sum(sizes) + padding))
    if padding:
        records[:, -padding:].zero_()
    offset = 0
    for codes, scales in ((w1, s1), (w2, s2)):
        nt, kt = codes.size(1) // 256, codes.size(2) // 64
        words = codes.view(torch.int32).view(experts, nt, 8, 4, 8, kt, 4, 4).permute(0, 1, 5, 6, 2, 4, 7, 3)
        blocks = scales.view(torch.int32).view(experts, nt, 32, 8, kt).permute(0, 1, 4, 2, 3)
        for plane in (words, blocks):
            end = offset + plane.nbytes // experts
            records[:, offset:end].view(torch.int32).view(plane.shape).copy_(plane)
            offset = end
    return records, sizes


def _read_batch(checkpoint: Checkpoint, prefix: str, first: int, count: int, pool: Executor, pinned: bool) -> list[torch.Tensor]:
    """Read directly into four contiguous planes, with no stack or per-expert tensor allocation."""
    planes = []
    for part in PARTS:
        _, _, shape, dtype = checkpoint.places[f"{prefix}experts.{first}.{part}"]
        if dtype != torch.uint8:
            raise ValueError(f"{part} must contain native MXFP4 bytes")
        planes.append(torch.empty((count, *shape), dtype=dtype, device="cpu", pin_memory=pinned))

    def read(i: int) -> None:
        for part, plane in zip(PARTS, planes, strict=True):
            name = f"{prefix}experts.{first + i}.{part}"
            if checkpoint.places[name][2:] != (list(plane.shape[1:]), torch.uint8):
                raise ValueError(f"inconsistent MXFP4 record for {name}")
            checkpoint._fill(plane[i], name, 0)

    for _ in pool.map(read, range(count)):
        pass
    return planes


def _write_batch(fd: int, offset: int, records: torch.Tensor, ready) -> None:
    if ready is not None:
        ready.synchronize()
    data = memoryview(records.numpy()).cast("B")
    while data:
        written = os.pwrite(fd, data, offset)
        if not written:
            raise OSError("no progress writing expert pack")
        offset += written
        data = data[written:]


def _reserve(fd: int, size: int) -> None:
    if hasattr(os, "posix_fallocate"):
        try:
            os.posix_fallocate(fd, 0, size)
        except OSError as error:
            if error.errno not in (errno.ENOSYS, errno.EOPNOTSUPP):
                raise


def packed_width(neurons: int, tp: int) -> int:
    """Whole 256-neuron tiles per rank. TP3 needs an inert tail on both projections."""
    if tp not in (1, 2, 3) or neurons <= 0 or neurons % 32 or (tp != 3 and neurons % (TILE * tp)):
        raise ValueError(f"{neurons} neurons do not fill whole tiles of {TILE} on {tp} Sparks")
    return -(-neurons // (tp * TILE)) * TILE


def rank_planes(planes, tp: int, rank: int) -> tuple[torch.Tensor, ...]:
    """Keep the original 128-neuron partition. Fill only missing lanes with zero codes and unit scales."""
    w1, s1, w2, s2 = planes
    neurons = w1.size(1)
    width = packed_width(neurons, tp)
    logical = -(-neurons // (tp * 128)) * 128
    a, b = min(rank * logical, neurons), min((rank + 1) * logical, neurons)
    share = w1[:, a:b], s1[:, a:b], w2[..., a // 2:b // 2], s2[..., a // 32:b // 32]
    if (tail := width - (b - a)) == 0:
        return share
    pad = torch.nn.functional.pad
    return (pad(share[0], (0, 0, 0, tail)), pad(share[1], (0, 0, 0, tail), value=127),
            pad(share[2], (0, tail // 2)), pad(share[3], (0, tail // 32), value=127))


def build(model_dir: str, directory: str, tp: int, device: str) -> None:
    """Write all ranks from one pass over the checkpoint."""
    with closing(Checkpoint(model_dir)) as checkpoint:
        _build(checkpoint, model_dir, directory, tp, torch.device(device))


def _build(checkpoint: Checkpoint, model_dir: str, directory: str, tp: int, device: torch.device) -> None:
    params = json.loads(Path(model_dir, "params.json").read_text())
    neurons, latent = params["moe"]["expert_hidden_dim"], params["moe"]["expert_latent_dim"]
    identity = key(model_dir)
    layers, paths = moe_layers(checkpoint.places, params["hybrid_layer_pattern"]), [store_path(directory, tp, rank) for rank in range(tp)]
    if not layers:
        raise ValueError("no routed experts found")
    width = packed_width(neurons, tp)
    Path(directory).mkdir(parents=True, exist_ok=True)
    leftovers = [file for path in paths for file in (path, path.with_suffix(".partial")) if file.exists()]
    record = -(-2 * width * latent * 17 // 32 // BLOCK) * BLOCK
    need, free = tp * len(layers) * EXPERTS * record, shutil.disk_usage(directory).free + sum(file.stat().st_size for file in leftovers)
    if need + DISK_RESERVE_GIB * 2**30 > free:
        raise OSError(f"the packs take {need / 2**30:.1f} GiB, {free / 2**30:.1f} GiB of disk are free in {directory}")
    for path in paths:
        path.with_suffix(".json").unlink(missing_ok=True)  # first: without it, the pack does not exist
    for file in leftovers:
        file.unlink()
    partial, places, offset = [path.with_suffix(".partial") for path in paths], [], 0
    pinned = device.type == "cuda"
    pending: deque[Future] = deque()
    with ExitStack() as opened:
        files = [opened.enter_context(open(path, "wb")) for path in partial]
        for file in files:
            _reserve(file.fileno(), need // tp)
        opened.enter_context(uncached([*partial, *Path(model_dir).glob("*.safetensors")]))
        pool = opened.enter_context(ThreadPoolExecutor(THREADS))
        loader = opened.enter_context(ThreadPoolExecutor(1))
        writers = opened.enter_context(ThreadPoolExecutor(2))
        batches = [(layer, prefix, first, min(BATCH, EXPERTS - first))
                   for layer, prefix in layers for first in range(0, EXPERTS, BATCH)]

        def submit(batch):
            _, prefix, first, count = batch
            return loader.submit(_read_batch, checkpoint, prefix, first, count, pool, pinned)

        reading = submit(batches[0])
        for i, (layer, prefix, first, count) in enumerate(batches):
            planes = reading.result()
            if i + 1 < len(batches):
                reading = submit(batches[i + 1])
            w1, s1, w2, s2 = (plane.to(device, non_blocking=pinned) for plane in planes)
            del planes
            for rank, file in enumerate(files):
                if len(pending) >= 2 * tp:  # Bound pinned memory even if the drive falls behind.
                    pending.popleft().result()
                records, sections = pack(*rank_planes((w1, s1, w2, s2), tp, rank))
                if records.shape != (count, record):
                    raise ValueError(f"unexpected record shape {records.shape}, expected {(count, record)}")
                if not first and not rank:
                    places.append({"layer": layer, "offset": offset, "bytes": record, "sections": sections})
                elif sections != places[-1]["sections"]:
                    raise ValueError("inconsistent prepared sections")
                ready = None
                if pinned:
                    records = torch.empty_like(records, device="cpu", pin_memory=True).copy_(records, non_blocking=True)
                    ready = torch.cuda.current_stream(device).record_event()
                pending.append(writers.submit(_write_batch, file.fileno(), offset, records, ready))
            offset += count * record
            if first + count == EXPERTS:
                print(f"{prefix}experts: {record * EXPERTS / 2**30:.2f} GiB for each rank", flush=True)
        for write in pending:
            write.result()
        for file in files:
            os.fsync(file.fileno())
    if key(model_dir) != identity:
        raise ValueError("checkpoint changed while building packs")
    for rank, (path, part) in enumerate(zip(paths, partial, strict=True)):
        part.rename(path)
        with open(part, "w") as file:  # its presence says that the pack is complete, so it must not appear half written
            index = {"format": PACK_FORMAT_VERSION, "key": identity, "tp": tp, "rank": rank, "layers": places}
            json.dump(index | {"layout_sha256": layout_digest(index)}, file)
            file.flush()
            os.fsync(file.fileno())
        part.rename(path.with_suffix(".json"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="the checkpoint's directory")
    parser.add_argument("directory", help="the directory for the packs")
    parser.add_argument("--tp", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    try:
        layouts = {layout_digest(validated_pack(args.model, args.directory, args.tp, rank)[1]) for rank in range(args.tp)}
        if len(layouts) != 1:
            raise ValueError("inconsistent native pack layouts")
        print(f"the packs for --tp {args.tp} are in {args.directory} already")
    except (FileNotFoundError, ValueError):
        began = time.monotonic()
        build(args.model, args.directory, args.tp, args.device)
        print(f"the packs for --tp {args.tp} are in {args.directory}, after {time.monotonic() - began:.0f} s")


if __name__ == "__main__":
    main()
