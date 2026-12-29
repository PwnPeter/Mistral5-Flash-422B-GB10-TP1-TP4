"""GB10 gate for real checkpoint bytes, Linux direct I/O, CUDA layout and execution."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import torch

from . import HOT, block_map
from .cache import HotSet
from .pack import header, inventory, moe_layers, raw_experts
from .runtime import Store, remap
from .weights import Table, shard


@torch.inference_mode()
def verify(source, pack, tp, rank):
    from vllm.model_executor.layers.fused_moe.b12x import _canonicalize_fp4_zero_signs_

    store = Store(pack, tp, rank)
    store.open()
    headers = {p: header(p) for p in sorted(source.glob("consolidated*.safetensors"))}
    tensors = inventory(headers)
    blocks = block_map(json.loads((source / "params.json").read_bytes()), moe_layers(tensors))
    if list(blocks) != store.blocks:
        raise ValueError("pack does not match checkpoint")
    with ExitStack() as stack:
        files = {path: stack.enter_context(path.open("rb")) for path in headers}
        raw = raw_experts(files, tensors, next(iter(blocks.values())), 0, 32)
    planes = [p.cuda() for p in shard(raw, tp, rank)]
    for w in planes[::2]:
        _canonicalize_fp4_zero_signs_(w)
    reference = Table(tp, planes)
    hot = HotSet(HOT[tp])
    device = Table.empty(tp, hot.capacity, "cuda")
    torch.manual_seed(2026)
    for tokens in (1, 16, 128, 256):
        if tokens == 256:
            hot = HotSet(16)  # Exercise overflow without a 512-expert reference table.
        ids = ((torch.arange(tokens * 10, device="cuda", dtype=torch.int32)
               .view(tokens, 10) + 6) % 32)
        batch = hot.select(ids.flatten().tolist())
        target = Table.empty(tp, 32, "cuda") if batch.overflow else device
        if batch.misses:
            finish = store.reader.start(0, batch.misses)
            mapped = store.wait(store.submit(device.views, target.views, hot.slots, ids, batch, finish))
        else:
            mapped = remap(ids, batch.lookup)
        for expected, actual in zip(reference.views, device.views, strict=True):
            for e, slot in hot.slots.items():
                torch.testing.assert_close(actual[slot], expected[e], rtol=0, atol=0)
        if batch.overflow:
            for expected, actual in zip(reference.views, target.views, strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        x = torch.randn(tokens, 1536, dtype=torch.bfloat16, device="cuda")
        weights = torch.randn(tokens, 10, dtype=torch.float32, device="cuda").softmax(-1)
        baseline = reference.apply(x, weights, ids)
        output = target.apply(x, weights, mapped)
        if not torch.isfinite(output).all() or not output.count_nonzero():
            raise ValueError("invalid output")
        error = (output.float() - baseline.float()).norm() / baseline.float().norm()
        print(f"rows={tokens} misses={len(batch.misses)} relative_L2={error.item():.6g}")
        if not error <= 0.01:
            raise ValueError("relative L2 > 1%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--tp", required=True, choices=[1, 2], type=int)
    parser.add_argument("--rank", required=True, type=int)
    args = parser.parse_args()
    if args.rank not in range(args.tp):
        parser.error("invalid rank")
    verify(args.source, args.pack, args.tp, args.rank)
