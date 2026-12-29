"""One-time CPU conversion to native b12x layout, ready for aligned preadv."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
import zlib

import torch

from . import EXPERTS, FORMAT, SCHEMA, block_map, shapes
from .weights import records, shard

SUFFIXES = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def moe_layers(tensors):
    """Find complete target expert banks by their safetensors keys, excluding MTP."""
    layers = sorted({int(m[1]) for key in tensors
                     if (m := re.match(r"layers\.(\d+)\.experts\.", key))})
    for layer in layers:
        for expert in range(EXPERTS):
            for suffix in SUFFIXES:
                key = f"layers.{layer}.experts.{expert}.{suffix}"
                if key not in tensors:
                    raise ValueError(f"incomplete expert bank: missing {key}")
    return layers


def inventory(headers):
    tensors, schema = {}, {}
    for path, (base, header, size) in headers.items():
        end = 0
        for key, desc in sorted(((k, v) for k, v in header.items() if k != "__metadata__"),
                                key=lambda item: item[1]["data_offsets"][0]):
            a, b = desc["data_offsets"]
            dtype, shape = desc["dtype"], desc["shape"]
            if (key in tensors or a != end or
                    b - a != math.prod(shape) * {"U8": 1, "BF16": 2, "F32": 4}[dtype]):
                raise ValueError(f"invalid or duplicate tensor {key}")
            tensors[key] = (path, base + a, b - a, desc)
            schema[key] = (dtype, shape)
            end = b
        if base + end != size:
            raise ValueError(f"truncated or extended {path}")
    if hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != SCHEMA:
        raise ValueError("wrong checkpoint inventory")
    return tensors


def header(path):
    with path.open("rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        if not 0 < n <= 100_000_000:
            raise ValueError("safetensors header size")
        return n + 8, json.loads(f.read(n), object_pairs_hook=unique), os.fstat(f.fileno()).st_size


def common_checkpoint(dest, files, tensors):
    shared = {k: v for k, v in tensors.items() if not (k.startswith("layers.") and ".experts." in k)}
    desc = {"__metadata__": {"format": "pt"}}
    offset = 0
    for key, (_, _, size, t) in shared.items():
        desc[key] = dict(t, data_offsets=[offset, offset + size])
        offset += size
    data = json.dumps(desc, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    with dest.open("xb") as out:
        out.write(struct.pack("<Q", len(data)) + data)
        for path, start, size, _ in shared.values():
            src = files[path]
            src.seek(start)
            while size:
                part = src.read(min(size, 16 << 20))
                if not part:
                    raise EOFError(path)
                out.write(part)
                size -= len(part)
        out.flush()
        os.fsync(out.fileno())


def raw_experts(files, tensors, layer, first, count):
    planes = [torch.empty((count, *shape), dtype=torch.uint8, device="cpu") for shape in shapes(1)]
    for i in range(count):
        for plane, suffix in zip(planes, SUFFIXES, strict=True):
            key = f"layers.{layer}.experts.{first + i}.{suffix}"
            path, start, size, _ = tensors[key]
            files[path].seek(start)
            view = memoryview(plane[i].numpy()).cast("B")
            if size != len(view) or files[path].readinto(view) != size:
                raise EOFError(key)
    return planes


def pack(source, dest, tp):
    shapes(tp)
    headers = {p: header(p) for p in sorted(source.glob("consolidated*.safetensors"))}
    tensors = inventory(headers)
    layers = moe_layers(tensors)
    block_map(json.loads((source / "params.json").read_bytes()), layers)
    if dest.exists():
        raise FileExistsError(dest)
    if shutil.disk_usage(dest.parent).free < sum(size for _, _, size in headers.values()):
        raise OSError("insufficient space for native expert pack")
    tmp = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".astra-pack-"))
    try:
        for name in ("params.json", "tekken.json"):
            shutil.copyfile(source / name, tmp / name)
        meta = {"format": FORMAT, "tp": tp, "schema": SCHEMA, "layers": layers,
                "crc32": [[] for _ in range(tp)]}
        with ExitStack() as stack:
            files = {path: stack.enter_context(path.open("rb")) for path in headers}
            common_checkpoint(tmp / "consolidated.safetensors", files, tensors)
            writers = [stack.enter_context((tmp / f"experts-{r}.bin").open("xb")) for r in range(tp)]
            reader = stack.enter_context(ThreadPoolExecutor(1, "astra-pack"))
            for layer in layers:
                # One read ahead hides input latency while packing the previous batch.
                pending = reader.submit(raw_experts, files, tensors, layer, 0, 16)
                for first in range(0, EXPERTS, 16):
                    raw = pending.result()
                    if first + 16 < EXPERTS:
                        pending = reader.submit(raw_experts, files, tensors, layer, first + 16, 16)
                    for rank, out in enumerate(writers):
                        for row in records(shard(raw, tp, rank)).numpy():
                            meta["crc32"][rank].append(zlib.crc32(row))
                            out.write(row)
                print(f"packed mixer {layer}", flush=True)
            for out in writers:
                out.flush()
                os.fsync(out.fileno())
        (tmp / "experts.json").write_text(json.dumps(meta))
        tmp.rename(dest)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--tp", required=True, choices=[1, 2], type=int)
    args = parser.parse_args()
    with torch.inference_mode():
        pack(args.source, args.dest, args.tp)
