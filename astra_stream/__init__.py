"""TP1/2 on-disk native W4A8 expert tables for the Flash preview."""

import hashlib
import json

EXPERTS = 512
LAYERS = 36
HOT = {1: 96, 2: 320}
COMPACT = {1: 84, 2: 284}  # fit 108 GiB including the 12 GiB watchdog
STAGING = 16
GIB = 1 << 30
FORMAT = "astra-ml5-w4a8-b12x-84fa0d61-v2"
SCHEMA = "fc75e496fbcd56fa8cf5f487114754648f555726f15d132f83d2679d57da5ce4"


def block_map(params, layers):
    digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
    if digest != "2d297174b32ddda2bf7e0e8b6006f19b6c566ae5402609819deacd00f0300571":
        raise ValueError("unexpected Flash params")
    pattern = params["hybrid_layer_pattern"]
    # A checkpoint mixer and its following E sublayer share a vLLM decoder block.
    mixers = [i for i, symbol in enumerate(pattern) if symbol in "M*"]
    if not isinstance(layers, list) or len(layers) != LAYERS or any(type(i) is not int for i in layers):
        raise ValueError("invalid expert layers")
    mapping = {block: i for block, i in enumerate(mixers) if i in layers}
    if list(mapping.values()) != layers or any(pattern[i + 1:i + 2] != "E" for i in layers):
        raise ValueError("expert layers do not match Flash decoder blocks")
    return mapping


def read_manifest(root, tp, rank):
    if tp not in HOT or rank not in range(tp):
        raise ValueError("invalid expert shard")
    manifest = json.loads((root / "experts.json").read_bytes())
    if (manifest.get("format"), manifest.get("tp"), manifest.get("schema")) != (FORMAT, tp, SCHEMA):
        raise ValueError("wrong expert format, checkpoint or TP")
    blocks = block_map(json.loads((root / "params.json").read_bytes()), manifest.get("layers", []))
    count = len(blocks) * EXPERTS
    checksums = manifest.get("crc32", [])
    if (not isinstance(checksums, list) or len(checksums) != tp
            or not isinstance(checksums[rank], list) or len(checksums[rank]) != count
            or any(type(c) is not int or not 0 <= c < 2**32 for c in checksums[rank])):
        raise ValueError("invalid expert checksums")
    return blocks, checksums[rank]


def validate_pack(root, tp, rank):
    blocks, checksums = read_manifest(root, tp, rank)
    count = len(checksums)
    if (root / f"experts-{rank}.bin").stat().st_size != count * record_bytes(tp):
        raise ValueError("wrong expert file length")
    return blocks, checksums


def shapes(tp):
    if tp not in HOT:
        raise ValueError("expert streaming requires TP1 or TP2")
    n = 7168 // tp
    return (n, 768), (n, 48), (1536, n // 2), (1536, n // 32)


def record_bytes(tp):
    return sum(m * k for m, k in shapes(tp))


def budget(tp, compact=False):
    """GiB per rank. Resident and framework are allowances to check on GB10."""
    size = record_bytes(tp) / GIB
    return {
        "resident": {1: 44, 2: 24}[tp],
        "hot": (COMPACT if compact else HOT)[tp] * LAYERS * size,
        "overflow": EXPERTS * size,
        "staging": STAGING * size + 4096 / GIB,
        "kv": 2,
        "framework": 11,
    }
