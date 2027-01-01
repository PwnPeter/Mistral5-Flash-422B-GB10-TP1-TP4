# SPDX-License-Identifier: Apache-2.0
"""Rank snapshots: the weights of each rank as vLLM holds them right after loading.

Each rank reads its contiguous checkpoint rows over NFS with many threads.
A snapshot skips weight preparation and contains only the local tensors in one file
per rank, all of them on the head's disk under the exported model directory, so no worker stores weights.

ML5_LOAD_EXCHANGE=1                 read disjoint expert rows on TP3/4 and swap columns on the CPU group.
ML5_SNAPSHOT_DIR=/model/ml5-ranks   use snapshots. Without a complete set, load the checkpoint.
ML5_SNAPSHOT_CREATE=1               after such a load, write them: every rank streams its
                                    weights to rank 0, the only one that needs write access.

The directory is a fingerprint of the checkpoint, the vLLM patches, experts.py and the TP layout. Names,
dtypes and shapes must match the model exactly, and every chunk is checked against its CRC.
"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import time
import weakref
import zlib
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path
from threading import Event, Thread

import torch
import torch.distributed as dist

CHUNK_BYTES = 64 << 20
THREADS = int(os.environ.get("ML5_SNAPSHOT_THREADS", "8"))
EVICT_S = 2
# What decides the format the trunk is converted to. Other settings may change freely.
WEIGHT_SETTINGS = ("VLLM_ML5_TRUNK", "VLLM_ML5_GDP", "VLLM_ML5_LATENT",
                   "VLLM_ML5_LATENT_UP", "VLLM_ML5_LATENT_DOWN", "VLLM_ML5_LATENT_UP_SHARD",
                   "VLLM_ML5_ROW_ATTENTION")
Tensors = Mapping[str, torch.Tensor]


def revision() -> str:
    """Of what makes the weights that are saved: the patches, and the code that packs experts."""
    return os.environ.get("ML5_PATCHES_REVISION", "") + hashlib.sha256(Path(__file__).with_name("experts.py").read_bytes()).hexdigest()


def fingerprint(model_dir: str, world_size: int) -> str:
    files = [(p.name, p.stat().st_size) for p in sorted(Path(model_dir).glob("*.safetensors"))]
    settings = [os.environ.get(name, "") for name in WEIGHT_SETTINGS]
    settings.append(str("ML5_EXPERT_STORE" in os.environ))  # then the experts are there and not in the snapshot
    key = [files, settings, world_size, revision()]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]


def layout(tensors: Tensors) -> list[dict]:
    """Each tensor's place in the file, one after the other."""
    entries, offset = [], 0
    for name, t in tensors.items():
        if t.is_meta or not t.is_contiguous():
            raise ValueError(f"{name} cannot be in a snapshot: it is not a contiguous tensor with data")
        size = t.numel() * t.element_size()
        entries.append({"name": name, "dtype": str(t.dtype), "shape": list(t.shape), "offset": offset, "bytes": size})
        offset += size
    return entries


def huge(memory: mmap.mmap) -> bool:
    """Hint before first touch. THP policy and promotion remain the kernel's choice."""
    if not hasattr(mmap, "MADV_HUGEPAGE"):
        return False
    try:
        memory.madvise(mmap.MADV_HUGEPAGE)
    except (OSError, ValueError):
        return False
    return True


def host_buffer(shape, dtype):
    """Large read and exchange buffers have their own lifetime and untouched rows stay lazy."""
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    size = math.prod(shape) * dtype.itemsize
    if size < 2 << 20:
        return torch.empty(shape, dtype=dtype, device="cpu")
    memory = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    huge(memory)
    return torch.frombuffer(memory, dtype=dtype).view(shape)


@contextmanager
def uncached(files: Iterable[Path], release: Callable[[], None] | None = None) -> Iterator[None]:
    """Evict the loader's file pages and trim the heap periodically and at exit on every TP."""
    fds = []
    done = Event()

    def evict() -> None:
        while True:
            last = done.wait(EVICT_S)
            for fd in fds:
                with suppress(OSError):  # Some filesystems reject this hint.
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            if release is not None:
                release()
            if last:
                return

    evictor = Thread(target=evict, daemon=True)
    try:
        if hasattr(os, "posix_fadvise"):
            for path in files:
                fds.append(os.open(path, os.O_RDONLY))
        if fds or release is not None:
            evictor.start()
        yield
    finally:
        done.set()
        if evictor.ident:
            evictor.join()
        for fd in fds:
            os.close(fd)


def _as_bytes(t: torch.Tensor) -> torch.Tensor:
    return t.detach().reshape(-1).view(torch.uint8)


def _chunks(tensors: Tensors) -> Iterator[torch.Tensor]:
    for t in tensors.values():
        if t.numel():
            yield from _as_bytes(t).split(CHUNK_BYTES)


def restore(tensors: Tensors, path: Path) -> int:
    """Fill ``tensors`` from the snapshot at ``path``. Returns the bytes read."""
    manifest = json.loads(path.with_suffix(".json").read_text())
    wanted = layout(tensors)
    if manifest["tensors"] != wanted:
        have = {json.dumps(e) for e in manifest["tensors"]}
        differing = [e["name"] for e in wanted if json.dumps(e) not in have][:5]
        raise ValueError(f"{path} is not a snapshot of this model; first differences: {differing}")
    pin = any(t.is_cuda for t in tensors.values())
    # At most THREADS x CHUNK_BYTES (512 MiB by default), including copies
    # still in flight. Only the rank thread submits CUDA work. A reader must
    # observe its slot's previous copy event before it can write to the slot.
    pending = deque()
    copies = {}

    def read(offset, buffer, crc, previous):
        if previous is not None:
            previous.synchronize()
        view = memoryview(buffer.numpy())
        done = 0
        while done < len(view):
            n = os.preadv(fd, [view[done:]], offset + done)
            if n == 0:
                raise EOFError(f"{path} ends at byte {offset + done}")
            done += n
        if zlib.crc32(view) != crc:
            raise ValueError(f"{path} is corrupt at byte {offset}")

    def copy_next():
        slot, target, job = pending.popleft()
        job.result()
        target.copy_(slot[:target.numel()], non_blocking=target.is_cuda)
        if target.is_cuda:
            copies[slot.data_ptr()] = torch.cuda.current_stream(target.device).record_event()
        return slot

    offset = 0
    capacity = min(CHUNK_BYTES, max((t.numel() * t.element_size() for t in tensors.values()), default=0))
    fd = os.open(path, os.O_RDONLY)
    try:
        with ThreadPoolExecutor(THREADS) as pool:
            for target, crc in zip(_chunks(tensors), manifest["crc32"], strict=True):
                if len(pending) == THREADS:
                    slot = copy_next()
                else:
                    slot = torch.empty(capacity, dtype=torch.uint8, device="cpu", pin_memory=pin)
                done = copies.get(slot.data_ptr())
                job = pool.submit(read, offset, slot[:target.numel()], crc, done)
                pending.append((slot, target, job))
                offset += target.numel()
            while pending:
                copy_next()
    finally:
        os.close(fd)
        for event in copies.values():
            event.synchronize()
    return offset


def complete(paths: list[Path], group: dist.ProcessGroup) -> bool:
    """Whether every rank sees the files of all ranks. An interrupted creation leaves only some,
    and ranks that each decided alone would then wait for one another forever."""
    seen: list = [None] * len(paths)
    dist.all_gather_object(seen, all(p.with_suffix(".json").exists() for p in paths), group=group)
    return all(seen)


def create(tensors: Tensors, paths: list[Path], group: dist.ProcessGroup) -> None:
    """Rank 0 of ``group`` writes ``paths[r]`` with the tensors of each rank r."""
    rank = dist.get_rank(group)
    root = dist.get_global_rank(group, 0)
    layouts: list = [None] * len(paths)
    dist.all_gather_object(layouts, layout(tensors), group=group)
    if rank != 0:
        for chunk in _chunks(tensors):
            dist.send(chunk.cpu(), dst=root, group=group)
    else:
        for source, (path, entries) in enumerate(zip(paths, layouts, strict=True)):
            path.parent.mkdir(parents=True, exist_ok=True)
            partial, crcs = path.with_suffix(".partial"), []
            with open(partial, "wb") as f, uncached([partial]):
                for chunk in _chunks(tensors) if source == 0 else _receive(entries, dist.get_global_rank(group, source), group):
                    data = memoryview(chunk.cpu().numpy())
                    crcs.append(zlib.crc32(data))
                    f.write(data)
                f.flush()
                os.fsync(f.fileno())
            partial.rename(path)
            with open(partial, "w") as f:  # last, and not half written: a snapshot without its manifest does not exist
                json.dump({"tensors": entries, "crc32": crcs}, f)
                f.flush()
                os.fsync(f.fileno())
            partial.rename(path.with_suffix(".json"))
    dist.barrier(group=group)


def _receive(entries: list[dict], source: int, group: dist.ProcessGroup) -> Iterator[torch.Tensor]:
    buffer = torch.empty(CHUNK_BYTES, dtype=torch.uint8)
    for entry in entries:
        for start in range(0, entry["bytes"], CHUNK_BYTES):
            chunk = buffer[: min(CHUNK_BYTES, entry["bytes"] - start)]
            dist.recv(chunk, src=source, group=group)
            yield chunk


def agree(key: str | None, group: dist.ProcessGroup) -> bool:
    """Whether every rank has this key: what takes all of them must not start on some."""
    keys: list = [None] * dist.get_world_size(group)
    dist.all_gather_object(keys, key, group=group)
    return key is not None and keys.count(key) == len(keys)


def _target_rows(model, tp, model_files):
    """Contiguous file rows consumed by this rank. Padded GDP heads can also read the first rows."""
    from vllm.models.mistral.mistral_large5.nvidia import model as ml5

    target = getattr(model, "language_model", model)
    if tp.world_size == 1 or not isinstance(target, ml5.MistralLarge5ForCausalLM):
        return {}
    rows = {}
    for raw, layer in (("tok_embeddings", target.model.embed_tokens), ("output", target.lm_head)):
        indices = layer.shard_indices
        rows[f"{raw}.weight"] = slice(indices.org_vocab_start_index, indices.org_vocab_end_index)
    blocks = ml5.blocks_of_sublayers(target.config.hybrid_layer_pattern)
    sizes = ml5._split_sizes(target, target.packed_modules_mapping)
    for name, (_, _, shape, _) in model_files.items():
        if not name.startswith("layers.") or ".experts." in name or not name.endswith(".weight"):
            continue
        mapped = ml5.map_ml5_weight_name(name, blocks)
        # Indexer wk is replicated even when its row count is divisible by TP.
        if mapped is None or not mapped.endswith((
            ".self_attn.wq.weight", ".self_attn.wk.weight", ".self_attn.wv.weight",
            ".self_attn.wo_gate.weight", ".mlp.w1.weight", ".mlp.shared_experts.w1.weight",
        )):
            continue
        dim, padded = sizes.get(mapped, (None, 0))
        if dim != 0 or padded < shape[0] or padded % tp.world_size:
            continue
        share = padded // tp.world_size
        local = slice(tp.rank_in_group * share, (tp.rank_in_group + 1) * share)
        if local.stop > shape[0] and ml5._NOT_AN_OUTPUT.search(mapped):
            rows[name] = (local, slice(0, padded - shape[0]))
        else:
            rows[name] = local
    return rows


def register() -> None:
    """vLLM plugin entry point: take over the `mistral` load format when snapshots are in use."""
    directory = os.environ.get("ML5_SNAPSHOT_DIR")
    if not directory and not os.getenv("ASTRA_STREAM_DIR"):
        return
    from vllm.distributed import get_tp_group
    from vllm.logger import init_logger
    from vllm.model_executor.model_loader import register_model_loader
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    from vllm.models.mistral.mistral_large5.nvidia.mlp import even_split

    from ml5_spark.experts import AHEAD, SWAP, Checkpoint, Swap, trim
    from ml5_spark.pager import pager

    logger = init_logger("vllm.ml5_spark.snapshot")

    @register_model_loader("mistral")
    class SnapshotLoader(DefaultModelLoader):
        def _get_weights_iterator(self, source):
            tp, in_store = get_tp_group(), pager() is not None
            checkpoint = Checkpoint(source.model_or_path, paged=in_store)

            shards = _target_rows(getattr(self, "loading", None), tp, checkpoint.places)

            def wanted(name: str) -> bool:
                return name.startswith("mtp_") == self.draft and not (in_store and ".experts." in name)

            def rows(name: str) -> slice | tuple[slice, slice]:
                """Of an expert's first matrix, the neurons of this rank. They are the columns of its second one."""
                if ".experts." not in name or ".w1." not in name:
                    return shards.get(name, slice(None))
                share = even_split(checkpoint.places[name][2][0], tp.world_size, 128) // tp.world_size
                return slice(tp.rank_in_group * share, (tp.rank_in_group + 1) * share)

            def columns(name: str) -> list[slice] | None:
                """Of an expert's second matrix, the bytes of each rank's neurons in every row."""
                if ".experts." not in name or not name.endswith((".w2.weight", ".w2.weight_scale")) or checkpoint.places[name][3] != torch.uint8:
                    return None
                width, neurons = checkpoint.places[name][2][1], 32 if name.endswith("_scale") else 2  # of a byte
                share = even_split(width * neurons, tp.world_size, 128) // tp.world_size // neurons
                return [slice(min(r * share, width), min((r + 1) * share, width)) for r in range(tp.world_size)]

            swap = None
            if tp.world_size in (3, 4) and not in_store:
                plan = AHEAD, SWAP, tp.world_size, [(name, *checkpoint.places[name][2:]) for name in filter(wanted, checkpoint.places)]
                ours = hashlib.sha256(repr(plan).encode()).hexdigest() if os.environ.get("ML5_LOAD_EXCHANGE") == "1" else None
                if agree(ours, tp.cpu_group):
                    swap = Swap(tp.cpu_group, tp.rank_in_group, tp.world_size, columns)
            try:
                yield from checkpoint.weights(wanted, rows, swap)
            finally:
                checkpoint.close()
                trim()
            if swap:
                logger.info("Got %.1f GiB of the experts' columns from the other ranks in %.1f s", swap.bytes / 2**30, swap.seconds)

        def load_weights(self, model, model_config) -> None:
            tp = get_tp_group()
            kind = type(model).__name__
            self.draft = "MTP" in kind
            self.loading = weakref.proxy(model)
            if not directory:
                with uncached(Path(model_config.model).glob("*.safetensors"), trim):
                    super().load_weights(model, model_config)
                return
            stem = f"{fingerprint(model_config.model, tp.world_size)}/{kind}"
            paths = [Path(directory, f"{stem}-{r}of{tp.world_size}.bin") for r in range(tp.world_size)]
            path = paths[tp.rank_in_group]
            # The drafter gets these two from the target model once it is loaded.
            skip = {"model.embed_tokens.weight", "lm_head.weight"} if self.draft else set()
            tensors = {n: t for n, t in (*model.named_parameters(), *model.named_buffers()) if n not in skip}
            if pager():
                tensors = {n: t for n, t in tensors.items() if ".experts." not in n}
            start = self.counter_before_loading_weights = time.perf_counter()  # vLLM's own iterator would set it
            if complete(paths, tp.cpu_group):
                with uncached(paths if tp.rank_in_group == 0 else [path], trim):  # rank 0's machine serves them all
                    size = restore(tensors, path)
                logger.info("Read %.1f GiB of %s in %.1f s", size / 2**30, path, time.perf_counter() - start)
                return
            logger.warning("No complete snapshot at %s: loading the checkpoint", path)
            with uncached(Path(model_config.model).glob("*.safetensors"), trim):
                super().load_weights(model, model_config)
            if os.environ.get("ML5_SNAPSHOT_CREATE") == "1":
                create(tensors, paths, tp.cpu_group)
                logger.info("Snapshot of %s written in %.1f s", kind, time.perf_counter() - start)
