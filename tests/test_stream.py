"""Model dimensions, production b12x layout, and real preadv cache replay on CPU."""

import ast
import gzip
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

import torch
import spark

from astra_stream import (COMPACT, EXPERTS, FORMAT, HOT, LAYERS, SCHEMA, block_map, budget,
                          read_manifest, record_bytes, shapes, validate_pack)
from astra_stream.cache import HotSet, Reader
from astra_stream.pack import SUFFIXES, common_checkpoint, header, inventory, moe_layers, raw_experts
from astra_stream.runtime import populate
from astra_stream.weights import records, shard

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from patched import site_packages  # noqa: E402


def reference(planes):
    """Run the pinned vLLM and b12x Torch packers without importing a CUDA runtime."""
    src = site_packages()
    b = src / "flashinfer/experimental/b12x/moe"
    ops = {"torch": torch}
    for path, names in [
        (src / "vllm/model_executor/layers/fused_moe/b12x.py", {"_canonicalize_fp4_zero_signs_"}),
        (b / "_shared/kernels/w4a8/weights.py", {"normalize_w4a8_weight_pack"}),
        (b / "fused_moe/_impl.py", {
            "_copy_qweight_to_w4a8_rp_inplace", "_copy_scale_grid_to_w4a8_sfb_inplace",
            "_w4a8_rp_shape", "_w4a8_sfb_shape", "_tensor_numel",
            "_validate_e8m0_scale_w4a8_convertible", "_logical_weight_to_w4a8_rp_inplace",
            "_e8m0_scale_to_w4a8_sfb_inplace",
        }),
    ]:
        tree = ast.parse(path.read_text())
        tree.body = [node for node in tree.body if
                     (isinstance(node, ast.FunctionDef) and node.name in names) or
                     (isinstance(node, ast.ImportFrom) and node.module == "__future__") or
                     (isinstance(node, (ast.Assign, ast.AnnAssign))
                      and ast.unparse(node).startswith("W4A8_"))]
        exec(compile(tree, str(path), "exec"), ops)
    out = []
    for p in planes:
        count, n, k = p.shape
        data = p.clone()
        if k in (48, 112, 224):
            packed = ops["_e8m0_scale_to_w4a8_sfb_inplace"](data, weight_E=count, rows=n, k_dim=k*32)
        else:
            ops["_canonicalize_fp4_zero_signs_"](data)
            packed = ops["_logical_weight_to_w4a8_rp_inplace"](data, size_n=n, size_k=k*2)
        out.append(packed.view(torch.uint8).view(count, -1))
    return torch.cat(out, dim=1)


class Stream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(ROOT / "tests/fixtures/flash-headers.json.gz") as f:
            cls.headers = json.load(f)
        cls.layers = moe_layers({k for shard in cls.headers.values() for k in shard})

    def setUp(self):
        (ROOT / ".work.nosync").mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT / ".work.nosync")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "params.json").write_bytes((ROOT / "tests/fixtures/params.json").read_bytes())

    def manifest(self, tp):
        meta = {"format": FORMAT, "tp": tp, "schema": SCHEMA, "layers": self.layers,
                "crc32": [[0] * (LAYERS * EXPERTS) for _ in range(tp)]}
        (self.root / "experts.json").write_text(json.dumps(meta))
        return meta

    def test_patched_target_allocation_and_router(self):
        from astra_stream import runtime
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.distributed import parallel_state
        from vllm.models.mistral.mistral_large5.nvidia.moe import MistralLatentMoE
        from vllm.models.mistral.mistral_large5.quant_config import MistralLarge5QuantConfig
        from vllm.utils.torch_utils import set_default_torch_dtype

        blocks = list(block_map(json.loads((ROOT / "tests/fixtures/params.json").read_text()), self.layers))
        cfg = SimpleNamespace(
            hidden_size=5632, moe_latent_size=1536, n_routed_experts=512, n_shared_experts=1,
            activation_tanh_clamp_scale=16.0, num_residual_streams=3, rms_norm_eps=1e-5,
            moe_intermediate_size=7168, num_experts_per_tok=10, scoring_func="sigmoid",
            routed_scaling_factor=3.16, router_bias_space="logit",
        )
        for tp in HOT:
            self.manifest(tp)
            # Allocation is a meta-device check. The real length guard is tested below.
            self.enterContext(patch.object(runtime, "validate_pack", read_manifest))
            config = VllmConfig()
            config.quant_config = MistralLarge5QuantConfig(mxfp8_linears=False)
            group = SimpleNamespace(world_size=tp, rank_in_group=tp-1)
            with (set_current_vllm_config(config), torch.device("meta"),
                  set_default_torch_dtype(torch.bfloat16),
                  patch.dict(os.environ, {"ASTRA_STREAM_DIR": str(self.root)}),
                  patch.object(parallel_state, "_TP", group)):
                mlp = MistralLatentMoE(vllm_config=config, config=cfg,
                                       prefix=f"language_model.model.layers.{blocks[-1]}.mlp")
            self.assertIsInstance(mlp.experts, runtime.StreamedExperts)
            for layer in (mlp.routed_expert_down_proj, mlp.routed_expert_up_proj,
                          mlp.shared_experts.w1, mlp.shared_experts.w2):
                self.assertEqual(layer.weight.dtype, torch.bfloat16)
            self.assertEqual(list(mlp.experts.parameters()), [])
            self.assertEqual(mlp.experts.base, 35 * 512)
            self.assertEqual(mlp.experts.hot.capacity, HOT[tp])
            with (set_current_vllm_config(config), torch.device("meta"),
                  set_default_torch_dtype(torch.bfloat16),
                  patch.dict(os.environ, ASTRA_STREAM_DIR=str(self.root), ASTRA_STREAM_COMPACT="1"),
                  patch.object(parallel_state, "_TP", group)):
                compact = MistralLatentMoE(vllm_config=config, config=cfg,
                                           prefix=f"language_model.model.layers.{blocks[-1]}.mlp")
            self.assertEqual(compact.experts.hot.capacity, COMPACT[tp])
            logits = torch.linspace(-1, 1, 512).view(1, -1)
            bias = torch.zeros(512)
            bias[0] = 3
            weights, ids = mlp.experts.route(None, logits, 10, True, router_biases=bias)
            self.assertEqual(ids.tolist(), [[0, *range(511, 502, -1)]])
            selected = logits.sigmoid().gather(1, ids.long())
            self.assertTrue(torch.equal(weights, selected / selected.sum() * 3.16))

    def test_inventory_and_mapping(self):
        from vllm.models.mistral.common.layer_pattern import blocks_of_sublayers
        headers = self.headers
        self.assertEqual(len(headers), 13)
        source = {p: (0, h, max(d["data_offsets"][1] for n, d in h.items() if n != "__metadata__"))
                  for p, h in headers.items()}
        tensors = inventory(source)
        self.assertEqual(len(tensors), 77432)
        params = json.loads((ROOT / "tests/fixtures/params.json").read_text())
        mixer = block_map(params, moe_layers(tensors))
        self.assertEqual(self.layers[:4], [5, 7, 9, 12])
        self.assertNotIn(6, mixer.values())
        self.assertEqual(list(mixer.values()), self.layers)
        self.assertEqual(len(mixer), LAYERS)
        block_indices = blocks_of_sublayers(params["hybrid_layer_pattern"])
        for block, index in mixer.items():
            self.assertEqual(block, block_indices[index])
            for expert in range(EXPERTS):
                for key, shape in zip(SUFFIXES, shapes(1)):
                    _, _, _, desc = tensors[f"layers.{index}.experts.{expert}.{key}"]
                    self.assertEqual(desc["shape"], list(shape))
        # Charge the entire vision encoder even on TP2, plus replicated router,
        # indexer, MQA KV and latent-down projection, and a 1% BF12 escape rate.
        self.assertFalse(any(name.endswith("qscale_weight") for name in tensors))
        projection = re.compile(r"(?:(?:layers|mtp_layers)\.\d+\.(?:attention\.(?:w[qkvo]|wo_gate|indexer\.wq_b)"
                         r"|(?:ffn\.ffn|shared_experts)\.w[12]|routed_expert_(?:up|down)_proj)|mtp_linear)\.weight")
        for tp in HOT:
            total = projected = 0
            for name, (_, _, size, desc) in tensors.items():
                if name.startswith("layers.") and ".experts." in name:
                    continue
                if projection.fullmatch(name):
                    projected += 1
                    self.assertEqual(desc["dtype"], "BF16")
                    kv = name.endswith(("attention.wk.weight", "attention.wv.weight")) and desc["shape"][0] == 256
                    if not kv and ".indexer." not in name and "routed_expert_down" not in name:
                        size /= tp
                elif name in ("output.weight", "tok_embeddings.weight"):
                    size *= (262656 if tp == 3 else 262144) / 262144 / tp
                elif ".experts." in name:
                    if tp >= 3:
                        continue  # MTP experts already charged in the full 37-layer table.
                    size /= tp
                total += size
            self.assertEqual(projected, 422)
            # Charge both target head formats for streaming, only BF12+CSR at graph capture.
            rows = (262656 if tp == 3 else params["vocab_size"]) // tp
            if tp >= 3:
                total -= rows * params["dim"] * 2
            total += rows * params["dim"] * (1.5 + .01 * 4 + 18/32 + .29) + 4*(rows + 1)
            allowance = budget(tp)["resident"]
            self.assertLess(total / 2**30, allowance)
        params["gdp"]["n_v_heads"] = 42
        with self.assertRaises(ValueError):
            block_map(params, self.layers)
        del source[next(iter(source))]
        with self.assertRaises(ValueError):
            inventory(source)

    def test_discovery_uses_keys_and_requires_every_expert_plane(self):
        keys = {f"layers.{layer}.experts.{expert}.{suffix}"
                for layer in (102, 3) for expert in range(EXPERTS) for suffix in SUFFIXES}
        keys.add("mtp_layers.0.experts.0.w1.weight")
        self.assertEqual(moe_layers(keys), [3, 102])
        keys.remove("layers.102.experts.511.w2.weight_scale")
        with self.assertRaisesRegex(ValueError, "incomplete expert bank"):
            moe_layers(keys)

    def test_rank_manifest_rejects_misordered_and_truncated_banks(self):
        for tp in HOT:
            meta = self.manifest(tp)
            rank = tp - 1
            blocks, crcs = read_manifest(self.root, tp, rank)
            self.assertEqual(list(blocks.values()), self.layers)
            self.assertEqual(len(crcs), LAYERS * EXPERTS)
            (self.root / f"experts-{rank}.bin").write_bytes(bytes(4096))
            with self.assertRaisesRegex(ValueError, "length"):
                validate_pack(self.root, tp, rank)
            path = self.root / "experts.json"
            for layers in (self.layers[::-1], [6, *self.layers[1:]], self.layers[:-1]):
                path.write_text(json.dumps(dict(meta, layers=layers)))
                with self.assertRaisesRegex(ValueError, "layers"):
                    read_manifest(self.root, tp, rank)
            meta["crc32"][rank].pop()
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "checksums"):
                read_manifest(self.root, tp, rank)

    def test_exact_record_and_cache_limits(self):
        for tp in HOT:
            costs = budget(tp)
            self.assertEqual(record_bytes(tp), 2 * 7168 * 1536 * 17 // 32 // tp)
            self.assertEqual(record_bytes(tp) % 4096, 0)
            self.assertEqual(costs["hot"], 36 * HOT[tp] * record_bytes(tp) / (1 << 30))
            self.assertEqual(costs["overflow"], 512 * record_bytes(tp) / (1 << 30))
            self.assertLess(sum(costs.values()), 105)
            small = budget(tp, compact=True)
            self.assertEqual(small["hot"], 36 * COMPACT[tp] * record_bytes(tp) / (1 << 30))
            self.assertTrue(107 < sum(small.values()) + 12 <= 108)
            self.assertLess(sum(costs.values()) + 6, 112)
            self.assertGreaterEqual({1: 112, 2: 115}[tp] - sum(costs.values()), 10)

    def test_real_expert_b12x_bytes_and_shards(self):
        g = torch.Generator().manual_seed(7)
        planes = [torch.randint(248 if i % 2 else 256, (2, *shape), generator=g, dtype=torch.uint8)
                  for i, shape in enumerate(shapes(1))]
        for tp in HOT:
            locals_ = [shard(planes, tp, rank) for rank in range(tp)]
            for j in range(4):
                self.assertTrue(torch.equal(planes[j], torch.cat([p[j] for p in locals_], dim=1+j//2)))
            for local in locals_:
                packed = records(local)
                self.assertEqual(tuple(packed.shape), (2, record_bytes(tp)))
                self.assertTrue(torch.equal(packed, reference(local)))
        planes[1][0, 0, 0] = 248
        with self.assertRaisesRegex(ValueError, "saturate"):
            records(planes)

    def test_mtp_stays_resident(self):
        src, dest = self.root / "source", self.root / "common.safetensors"
        tensors, parts = {}, []
        with src.open("wb") as out:
            for i, (name, (m, n)) in enumerate(zip(SUFFIXES, shapes(1))):
                blob = bytes([i + 1]) * (m * n)
                parts.append(blob)
                tensors[f"layers.5.experts.1.{name}"] = src, out.tell(), len(blob), {}
                out.write(blob)
            for name in ("layers.5.router_biases", "mtp_layers.0.experts.1.w1.weight"):
                tensors[name] = src, out.tell(), 8, {"shape": [8], "dtype": "U8"}
                out.write(b"abcdefgh")
        with src.open("rb") as f:
            planes = raw_experts({src: f}, tensors, 5, 1, 1)
            self.assertEqual([x.numpy().tobytes() for x in planes], parts)
            common_checkpoint(dest, {src: f}, tensors)
        base, desc, end = header(dest)
        self.assertEqual(set(desc), {"__metadata__", "layers.5.router_biases",
                                     "mtp_layers.0.experts.1.w1.weight"})
        self.assertEqual(end-base, 16)
        self.assertEqual(dest.read_bytes()[base:], b"abcdefgh" * 2)

    def test_native_rank_offset_four_plane_replay(self):
        rng = torch.Generator().manual_seed(721)
        raw = [torch.randint(248, (3, *shape), generator=rng, dtype=torch.uint8)
               for shape in shapes(1)]
        for tp, rank in ((1, 0), (2, 0), (2, 1)):
            path = self.root / f"experts-{rank}.bin"
            payload = records(shard(raw, tp, rank))
            path.write_bytes(payload.numpy().tobytes())
            n = record_bytes(tp)
            sizes = [m * k for m, k in shapes(tp)]
            ring = torch.empty((1, n), dtype=torch.uint8)
            cache = torch.empty((2, n), dtype=torch.uint8)
            reader = Reader(path, [zlib.crc32(row) for row in payload.numpy()],
                            [memoryview(ring[0].numpy())], direct=False)
            try:
                # Nonzero record offset and two misses force reuse of the sole staging slot.
                hot = HotSet(2)
                ids = torch.tensor([1, 0, 1, -1], dtype=torch.int32)
                batch = hot.select(ids.tolist())
                views = cache.split(sizes, dim=1)
                local = populate(views, views, ring.split(sizes, dim=1), hot.slots, ids, batch,
                                 reader.start(1, batch.misses))
                self.assertEqual(local[-1].item(), -1)
                self.assertTrue(torch.equal(cache[local[:-1]], payload[[2, 1, 2]]))
            finally:
                reader.close()

    def test_lru_padding_frequency_and_errors(self):
        hot = HotSet(3)
        hot.select([17, 18, -1])
        hot.select([19])
        self.assertEqual(hot.select([17] * 40).misses, [])
        hot.select([20])
        self.assertEqual(set(hot.slots), {17, 19, 20})
        hot.select([21, 22, 23, 24])
        self.assertIn(17, hot.slots)
        for bad in (512, -2):
            with self.assertRaises(ValueError):
                hot.select([bad])

    def test_threaded_preadv_replay(self):
        rng = random.Random(12)
        payload = [rng.randbytes(4096) for _ in range(EXPERTS)]
        path = self.root / "experts.bin"
        path.write_bytes(b"".join(payload))
        ring = torch.empty((8, 4096), dtype=torch.uint8)
        buffers = [memoryview(row.numpy()) for row in ring]
        reader = Reader(path, [zlib.crc32(p) for p in payload], buffers, direct=False)
        self.addCleanup(reader.close)
        for tp, capacity in HOT.items():
            hot = HotSet(capacity)
            cache = torch.empty((capacity, 4096), dtype=torch.uint8)
            work = torch.empty((EXPERTS, 4096), dtype=torch.uint8)
            for batch_size in ([8192, 1, 4, 16, 1, 99, 2, 4] * 10):
                routes = [rng.randrange(EXPERTS) for _ in range(batch_size * 10)]
                batch = hot.select(routes)
                self.assertEqual(set(batch.misses), set(routes)-set(batch.hits))
                self.assertEqual(len(set(batch.misses)), len(batch.misses))
                finish = reader.start(0, batch.misses)
                active = work if batch.overflow else cache
                ids = torch.tensor(routes + [-1], dtype=torch.int32)
                local = populate([cache], [active], [ring], hot.slots, ids, batch, finish)
                self.assertEqual(local.tolist(), [batch.lookup[e] for e in routes] + [-1])
                for e in set(routes):
                    self.assertEqual(payload[e], active[batch.lookup[e]].numpy().tobytes())
                for e, slot in hot.slots.items():
                    self.assertEqual(payload[e], cache[slot].numpy().tobytes())
                self.assertLessEqual(len(hot.slots), HOT[tp])

    def test_read_errors_are_fatal(self):
        path = self.root / "experts.bin"
        path.write_bytes(bytes(4096))
        buffers = [memoryview(bytearray(4096))]
        with self.assertRaises(ValueError):
            Reader(path, [0, 1], buffers, direct=False)
        reader = Reader(path, [0], buffers, direct=False)
        self.addCleanup(reader.close)
        with self.assertRaisesRegex(ValueError, "corrupt"):
            reader.start(0, [0])(lambda i, e: self.fail())
        path.write_bytes(bytes(1024))
        with self.assertRaises(EOFError):
            reader.start(0, [0])(lambda i, e: self.fail())


if __name__ == "__main__":
    unittest.main()
