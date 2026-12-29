"""Rank-local TP1/2 expert cache. Eager execution, one target pass per worker."""

import atexit
from concurrent.futures import ThreadPoolExecutor
import os
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import torch

from . import COMPACT, EXPERTS, HOT, LAYERS, STAGING, validate_pack, record_bytes, shapes
from .cache import HotSet, Reader
from .weights import Table


class Store:
    def __init__(self, root, tp, rank):
        self.tp = tp
        blocks, self.crcs = validate_pack(root, tp, rank)
        self.blocks = list(blocks)
        self.path = root / f"experts-{rank}.bin"
        self.reader = self.overflow = None
        self.requests = self.misses = self.steps = 0

    def open(self):
        # Delay pinned UMA allocation until after weight loading and head packing.
        n = record_bytes(self.tp)
        slab = torch.empty(n * STAGING + 4096, device="cpu", dtype=torch.uint8, pin_memory=True)
        start = -slab.data_ptr() % 4096
        records = slab[start:start + n * STAGING].view(STAGING, n)
        self.planes = records.split([m * k for m, k in shapes(self.tp)], dim=1)
        self.reader = Reader(self.path, self.crcs,
                             [memoryview(row.numpy()) for row in records])
        atexit.register(self.reader.close)
        self.copy_stream = torch.cuda.Stream()
        self.transfer = ThreadPoolExecutor(1, "astra-transfer")
        atexit.register(self.transfer.shutdown)

    def submit(self, hot, target, slots, ids, batch, finish):
        # Fence the previous layer's use of the shared overflow, then drain the
        # entire ring concurrently with this layer's mixer (including >16 misses).
        self.copy_stream.wait_stream(torch.cuda.current_stream(ids.device))

        def fill():
            with torch.inference_mode(), torch.cuda.stream(self.copy_stream):
                return populate(hot, target, self.planes, slots, ids, batch, finish)

        return self.transfer.submit(fill)

    def wait(self, future):
        ids = future.result()
        main = torch.cuda.current_stream(ids.device)
        main.wait_stream(self.copy_stream)
        ids.record_stream(main)
        return ids


@cache
def store(root, tp, rank):
    return Store(Path(root), tp, rank)


def remap(ids, lookup):
    mapping = [-1] * (EXPERTS + 1)
    for e, slot in lookup.items():
        mapping[e] = slot
    table = torch.tensor(mapping, dtype=torch.int32, device="cpu", pin_memory=ids.is_cuda)
    return table.to(ids.device, non_blocking=True)[ids]


def populate(hot, target, staging, slots, ids, batch, finish):
    def copy(tensors, dst_index, source, src_index):
        for dst, src in zip(tensors, source, strict=True):
            dst[dst_index].copy_(src[src_index], non_blocking=True)

    if batch.overflow:
        # Copy old hits before any stale slot can be reused by an admission.
        for e, slot in batch.hits.items():
            copy(target, e, hot, slot)
    else:
        ids = remap(ids, batch.lookup)

    def consume(i, e):
        copy(target, batch.lookup[e], staging, i)
        if batch.overflow and e in slots:
            copy(hot, slots[e], target, e)
        if ids.is_cuda:
            return torch.cuda.current_stream(ids.device).record_event()

    finish(consume)
    return ids


class StreamedExperts(torch.nn.Module):
    """Plug into MistralLatentMoE before it would allocate a full expert layer."""

    expert_map_manager = None

    def __init__(self, *, num_experts, hidden_size, intermediate_size, top_k, prefix,
                 custom_routing_function, renormalize, activation_clamped_relu2_limit,
                 reduce_results, **kwargs):
        super().__init__()
        from vllm.distributed import get_tp_group

        if ((num_experts, hidden_size, intermediate_size, top_k, activation_clamped_relu2_limit)
                != (512, 1536, 7168, 10, 16.0) or not renormalize or custom_routing_function is None):
            raise ValueError("expected Flash shortcut MoE")
        group = get_tp_group()
        self.store = store(os.environ["ASTRA_STREAM_DIR"], group.world_size, group.rank_in_group)
        block = int(prefix.split(".")[-3])  # [language_model.]model.layers.<i>.mlp.experts
        self.base = self.store.blocks.index(block) * EXPERTS
        self.route = custom_routing_function
        self.reduce_results = reduce_results
        self.moe_config = SimpleNamespace(num_experts=EXPERTS, num_local_experts=EXPERTS)
        capacities = COMPACT if os.environ.get("ASTRA_STREAM_COMPACT") == "1" else HOT
        self.hot = HotSet(capacities[group.world_size])
        self.table = self.pending = None

    def prefetch(self, shortcut, gate):
        if self.pending is not None or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("expert streaming requires serialized, eager forwards")
        logits, _ = gate(shortcut)
        weights, ids = self.route(shortcut, logits, 10, True)
        batch = self.hot.select(ids.reshape(-1).tolist())
        rank = self.store
        if not batch.misses:
            self.pending = weights, remap(ids, batch.lookup), batch, self.table, None
            return
        if rank.reader is None:
            rank.open()
        finish = rank.reader.start(self.base, batch.misses)
        if self.table is None:
            self.table = Table.empty(rank.tp, self.hot.capacity, ids.device)
        if batch.overflow:
            if rank.overflow is None:
                rank.overflow = Table.empty(rank.tp, EXPERTS, ids.device)
            target = rank.overflow
        else:
            target = self.table
        future = rank.submit(self.table.views, target.views, self.hot.slots, ids, batch, finish)
        self.pending = weights, ids, batch, target, future

    def forward(self, x):
        from vllm.distributed import tensor_model_parallel_all_reduce

        weights, ids, batch, target, future = self.pending
        rank = self.store
        if future is not None:
            ids = rank.wait(future)
        out = target.apply(x, weights, ids) if batch.lookup else torch.zeros_like(x)
        rank.requests += len(batch.lookup)
        rank.misses += len(batch.misses)
        rank.steps += 1
        if rank.steps % (LAYERS * 32) == 0:
            print(f"astra-stream unique={rank.requests} misses={rank.misses} "
                  f"bytes={rank.misses * record_bytes(rank.tp)}", flush=True)
        self.pending = None
        if self.reduce_results and rank.tp > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out
