"""The real model at its real size: every tensor of Mistral's checkpoint finds its place on one to four Sparks.

vLLM's own configuration, model and loader code, with the launcher's weight formats. Sizes are checked with tensors that
have a shape and no data; what the shards hold, with a model of a few layers on the CPU.
"""

import argparse
import copy
import gzip
import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.update(VLLM_ML5_TRUNK="mxfp8", VLLM_ML5_GDP="mxfp8", VLLM_ML5_LATENT="mxfp8", VLLM_ML5_LATENT_UP_SHARD="1")

import spark
import torch
from vllm.models.mistral.mistral_large5.nvidia import model as ml5
from vllm.models.mistral.mistral_large5.nvidia.mtp import _shard_eagle_inputs

sys.path.insert(0, str(spark.patched.ROOT / "third_party/sparknet"))
from ml5_spark import experts, launch  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
CHECKPOINT = spark.checkpoint(spark.PARAMS)
DTYPES = {"U8": torch.uint8, "BF16": torch.bfloat16, "F32": torch.float32}
SPARKS = (1, 2, 3, 4)


b12x = spark.patched.pieces(spark.SITE / "flashinfer/experimental/b12x/moe/fused_moe/_impl.py", "_w4a8_rp_shape", "_w4a8_sfb_shape")


def in_b12x(neurons: int, latent: int = 1536) -> int:
    """Bytes of an expert in memory, where its two matrices are in b12x's tiles: words of weights, and of their scales."""
    return sum(4 * math.prod(shape(*size)) for size in ((neurons, latent), (latent, neurons)) for shape in (b12x._w4a8_rp_shape, b12x._w4a8_sfb_shape))


def config_for(params: dict, count: int):
    with tempfile.TemporaryDirectory() as directory:
        return spark.engine_config(params, count, Path(directory))


class SizeTest(unittest.TestCase):
    def test_tp4_bf16_control_fits_the_same_preflight_floor(self):
        with mock.patch.dict(os.environ, launch.REFERENCE):
            config = config_for(spark.PARAMS, 4)
            target = spark.build(config, spark.Group(4), 0, device="meta")
        dense = [p for name, p in target.named_parameters() if ".mlp.experts." not in name]
        self.assertFalse(any(p.dtype == torch.float8_e4m3fn for p in dense))
        plan = launch.memory_plan(4, argparse.Namespace(kv_gib=None, reference=True))
        self.assertLess(sum(p.nbytes for p in dense), plan["weights"] << 30)
        self.assertEqual(sum(plan.values()), 108)

    def test_short_profile_restores_full_trunk_and_image_policy_on_error(self):
        from types import SimpleNamespace
        from vllm.v1.worker.gpu_worker import _short_profile
        from vllm.model_executor.warmup.b12x_warmup import _plan_longest_step
        from vllm.model_executor.layers.fused_moe.b12x import B12xExperts

        for tp in (3, 4):
            config = config_for(spark.PARAMS, tp)
            model = spark.build(config, spark.Group(tp), 0, device="meta")
            trunk = model.language_model.model
            original = [layer.next_wide_reads for layer in trunk.layers]
            images = SimpleNamespace(skip_mm_profiling=False)
            worker = SimpleNamespace(get_model=lambda: model, device="meta",
                                     model_config=SimpleNamespace(multimodal_config=images))
            with mock.patch.object(model, "embed_multimodal") as vision:
                with mock.patch.dict(os.environ, VLLM_ML5_SHORT_PROFILE="0"), _short_profile(worker):
                    self.assertEqual(trunk.end_layer, 52)
                    vision.assert_not_called()
                with mock.patch.dict(os.environ, VLLM_ML5_SHORT_PROFILE="1"):
                    with self.assertRaisesRegex(RuntimeError, "dummy"), _short_profile(worker):
                        self.assertEqual(trunk.end_layer, 5)
                        self.assertIs(trunk.layers[4].next_wide_reads, original[-1])
                        self.assertTrue(images.skip_mm_profiling)
                        self.assertEqual(vision.call_args.kwargs["images"][0].shape, (3, 448, 448))
                        raise RuntimeError("dummy")
                    with _short_profile(worker, vision=False):
                        self.assertEqual(trunk.end_layer, 5)
                        self.assertFalse(images.skip_mm_profiling)
                        vision.assert_called_once()
                    self.assertFalse(images.skip_mm_profiling)
                    self.assertEqual(trunk.end_layer, 52)
                    self.assertEqual([layer.next_wide_reads for layer in trunk.layers], original)
                    images.skip_mm_profiling = True
                    with _short_profile(worker):
                        self.assertEqual(trunk.end_layer, 5)
                    vision.assert_called_once()
                    self.assertTrue(images.skip_mm_profiling)
            providers = [mock.Mock(spec=B12xExperts) for _ in range(36)]
            layers = [SimpleNamespace(b12x_warmup_provider=p, activation="relu") for p in providers]
            for p in providers:
                p.moe_config = SimpleNamespace(experts_per_token=10)
                p._prepared.return_value.hidden_size = 1536
            _plan_longest_step(SimpleNamespace(modules=lambda: [object(), *layers]), launch.CHUNK[tp])
            for p in providers:
                p.workspace_shapes.assert_called_once_with(M=launch.CHUNK[tp], K=1536, N=0, topk=10,
                    global_num_experts=0, local_num_experts=0, expert_tokens_meta=None, activation="relu")

    def test_real_b12x_candidates_and_single_reader_prologues(self):
        from image_check import SHAPES
        from ml5_spark.strands import LAYOUT
        from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel as Kernel
        from vllm.models.mistral.mistral_large5.nvidia import sp_residual as sp

        shapes = set()
        for tp in (3, 4):
            config, group = config_for(spark.PARAMS, tp), spark.Group(tp)
            with (
                mock.patch.dict(os.environ, VLLM_ML5_SP_RESIDUAL="2048", VLLM_ML5_SP_MXFP8_AG="1",
                                VLLM_ML5_SP_MXFP8_GDP_AG="1", VLLM_ML5_SP_MXFP8_QKV_AG="1"),
                mock.patch.object(ml5, "PREFETCH_ENABLED", True),
                mock.patch.object(torch.cuda, "Stream"), mock.patch.object(torch.cuda, "Event"),
                mock.patch.object(Kernel, "is_supported", return_value=(True, None)),
            ):
                target = spark.build(config, group, 0, device="meta")
                draft = spark.build(config, group, 0, device="meta", draft=True)
                trunk = target.language_model.model
                self.assertTrue(trunk.sp_residual.applies(2048))
                self.assertFalse(trunk.sp_residual.applies(2030))
                local = [l.sp_residual_local_prologue for l in trunk.layers if l.sp_residual_local_prologue]
                self.assertEqual((len(local), sum(p.local_moe for p in local)), (40, 36))
                self.assertTrue(all(p.mxfp8_ffn and not p.mxfp8_mixer for p in local))
                for model, count in ((target, 268), (draft, 8)):
                    readers = [l for l in model.modules() if getattr(getattr(l, "weight", None), "dtype", None) == torch.float8_e4m3fn]
                    self.assertEqual(len(readers), count)
                    self.assertTrue(all(isinstance(l.quant_method.kernel, Kernel) for l in readers))
                    shapes.update(tuple(l.weight.shape) for l in readers)
                eligible = [l for l in target.modules() if getattr(l, "_ml5_sp_gather", False)]
                self.assertEqual(len(eligible), 92)
                qkvs = [m for m in trunk.modules() if getattr(m, "_ml5_qkv_candidate", False)]
                self.assertEqual(len(qkvs), 12)
                self.assertTrue(all(m.qkv_proj in eligible and not hasattr(m, "_ml5_qkv_gather") for m in qkvs))
                self.assertEqual({m.qkv_proj.output_size_per_partition for m in qkvs}, {3328 if tp == 3 else 2560})
                gdps = [m for m in trunk.modules() if getattr(m, "_ml5_gdp_candidate", False)]
                self.assertEqual(len(gdps), 40)
                self.assertTrue(all(m.wqkv_gate in eligible and not hasattr(m, "_ml5_gdp_gather") for m in gdps))
                self.assertEqual({tuple(m.w_decay_beta.weight.shape) for m in gdps}, {({3: 56, 4: 40}[tp], 5632)})
                with mock.patch.dict(os.environ, VLLM_ML5_SP_MXFP8_GDP_AG="0", VLLM_ML5_SP_MXFP8_QKV_AG="0"):
                    control = spark.build(config, group, 0, device="meta")
                    self.assertEqual(sum(getattr(m, "_ml5_sp_gather", False) for m in control.modules()), 40)
                    self.assertFalse(any(getattr(m, "_ml5_gdp_candidate", False) for m in control.modules()))
                # Exercise ColumnParallelLinear and ModelOpt's real forward dispatch.
                from vllm.model_executor.kernels.linear.mxfp8 import b12x as backend
                x = torch.empty(2051, 5632, device="meta", dtype=torch.float8_e4m3fn)
                scale = torch.empty(2051, 176, device="meta", dtype=torch.uint8)
                q = sp.QuantizedActivation(x, scale, torch.bfloat16, x.shape, sp.kMxfp8Dynamic)
                self.check_gdp_forward(trunk, gdps[0], q, tp)
                self.check_qkv_forward(trunk, qkvs[0], q, tp)
                for linear in (eligible[0], qkvs[0].qkv_proj, eligible[-1]):
                    linear.b12x_mxfp8_packed_weight = object()
                    with mock.patch.object(backend, "_import_b12x_mxfp8") as api:
                        out, _ = linear(q)
                        self.assertIs(out, api.return_value.mm.return_value)
                        api.return_value.mm.assert_called_once_with(
                            (x, scale), linear.b12x_mxfp8_packed_weight, bias=None, out_dtype=torch.bfloat16, expected_m=2051
                        )
                with mock.patch.dict(os.environ, VLLM_ML5_SP_MXFP8_AG="0"):
                    self.assertFalse(any(sp.takes_gathered_mxfp8(l) for l in eligible))
        self.assertEqual(shapes, SHAPES)
        self.assertEqual({k for _, k in shapes}, set(LAYOUT))

    def check_qkv_forward(self, trunk, attn, act, tp):
        from ml5_spark import spatial
        layer = next(l for l in trunk.layers if l.self_attn is attn)
        positions = torch.arange(2051, device="meta")
        local = torch.empty(-(-2051 // tp), 5632, device="meta", dtype=torch.bfloat16)
        projections = (local.new_empty(2051, 1024), local.new_empty(2051, 136))
        wide = local.new_empty(2051, attn.qkv_proj.output_size_per_partition)
        with (mock.patch.object(attn, "_ml5_qkv_gather", tp, create=True),
              mock.patch.object(attn.qkv_proj, "forward", return_value=(wide, None)) as qkv,
              mock.patch.object(attn.indexer, "forward", side_effect=StopIteration) as index,
              mock.patch.object(ml5, "sp_residual_ops", return_value=(mock.Mock(), mock.Mock())),
              mock.patch.object(spatial, "gather_qkv", return_value=(act, projections)) as gather):
            with self.assertRaises(StopIteration):
                layer(positions, local, ((local, None),), sp_residual=True)
            gather.assert_called_once_with(local, 2051, attn.indexer, tp, None, attn.qkv_proj)
            qkv.assert_called_once_with(act)
            index.assert_called_once_with(projections)

    def check_gdp_forward(self, trunk, attn, act, tp):
        from ml5_spark import spatial
        from vllm.models.mistral.mistral_large5.nvidia import gdp

        layer = next(l for l in trunk.layers if l.self_attn is attn)
        positions = torch.arange(2051, device="meta")
        local = torch.empty(-(-2051 // tp), 5632, device="meta", dtype=torch.bfloat16)
        logits = local.new_empty(2051, len(attn.w_decay_beta.weight))
        wide = local.new_empty(2051, attn.wqkv_gate.output_size_per_partition)
        with (mock.patch.object(attn, "_ml5_gdp_gather", (None, None), create=True),
              mock.patch.object(attn, "_use_fused_decode_prep", return_value=False),
              mock.patch.object(attn, "_decay_beta", side_effect=AssertionError("duplicate logits")),
              mock.patch.object(attn.wqkv_gate, "forward", return_value=(wide, None)) as gate,
              mock.patch.object(attn.o_norm, "forward", side_effect=lambda out, _: out),
              mock.patch.object(gdp, "call_row_parallel", side_effect=lambda _, out: (out, None)),
              mock.patch.object(torch.ops.vllm, "mistral_large5_gdp_attention") as core,
              mock.patch.object(ml5, "sp_residual_ops", return_value=(mock.Mock(), mock.Mock())),
              mock.patch.object(spatial, "gather_gdp", return_value=(act, logits)) as gather,
              mock.patch.object(ml5, "maybe_scatter_sublayer", side_effect=StopIteration) as scatter):
            with self.assertRaises(StopIteration):
                layer(positions, local, ((local, None),), sp_residual=True)
            gather.assert_called_once_with(local, 2051, None, None, None, attn.wqkv_gate)
            gate.assert_called_once_with(act)
            mixed, decay, beta, hidden, output = core.call_args.args
            self.assertIs(hidden, local)
            self.assertEqual([len(t) for t in (mixed, decay, beta, output, scatter.call_args.args[1])], [2051] * 5)

    def test_the_checkpoint_is_mistral_s(self):
        """`spark.checkpoint` derives every name, type and shape from params.json; these are the headers of Mistral's 13 files."""
        files = json.loads(gzip.decompress((FIXTURES / "flash-headers.json.gz").read_bytes())).values()
        published = {name: (entry["dtype"], tuple(entry["shape"])) for file in files for name, entry in file.items() if name != "__metadata__"}
        self.assertEqual(len(published), 77_432)
        self.assertEqual(CHECKPOINT, published)

    def test_the_experts_are_those_that_vllm_has(self):
        """The pager gives a layer's experts to vLLM's layer of that number."""
        blocks = ml5.blocks_of_sublayers(spark.PARAMS["hybrid_layer_pattern"])
        *target, (after_the_last, prefix) = experts.moe_layers(CHECKPOINT, spark.PARAMS["hybrid_layer_pattern"])
        for number, at in target:
            self.assertEqual(ml5.map_ml5_weight_name(f"{at}experts.0.w1.weight", blocks), f"model.layers.{number}.mlp.experts.0.w1.weight")
        self.assertEqual((after_the_last, prefix), (max(blocks) + 1, "mtp_layers.0."))
        draft = spark.build(config_for(spark.PARAMS, 1), spark.Group(1), 0, device="meta", draft=True)
        self.assertTrue(any(f".layers.{after_the_last}.mlp.experts." in name for name, _ in draft.named_parameters()))

    def test_nfs_rows_from_the_published_headers(self):
        from ml5_spark.snapshot import _target_rows
        from types import SimpleNamespace

        files = {n: (None, 0, shape, DTYPES[dtype]) for n, (dtype, shape) in CHECKPOINT.items()}
        for tp in (3, 4):
            group, config = spark.Group(tp), config_for(spark.PARAMS, tp)
            for rank in range(tp):
                model = spark.build(config, group, rank, device="meta")
                rows = _target_rows(model, SimpleNamespace(world_size=tp, rank_in_group=rank), files)
                self.assertEqual(len(rows), 214)
                self.assertFalse(any(".indexer." in n for n in rows))
                saved = 0
                for name, sections in rows.items():
                    _, _, shape, dtype = files[name]
                    parts = (sections,) if isinstance(sections, slice) else sections
                    read = sum(len(range(*s.indices(shape[0]))) for s in parts)
                    saved += (shape[0] - read) * math.prod(shape[1:]) * dtype.itemsize
                expected = 18581815296 if tp == 4 else (16254763008, 16254763008, 16488333312)[rank]
                self.assertEqual(saved, expected, (tp, rank))
                # W1 belongs to this rank's neurons. W2 rows are disjoint, including scales.
                fetched = -saved
                for name, (_, _, shape, dtype) in files.items():
                    rows, *tail = shape or (1,)
                    if ".experts." in name:
                        if ".w1." in name:
                            share = 1792 if tp == 4 else 2432
                            rows = min(share, rows - rank * share)
                        else:
                            rows = rows * (rank + 1) // tp - rows * rank // tp
                    fetched += rows * math.prod(tail) * dtype.itemsize
                wanted = 73467936342 if tp == 4 else (94922063446, 94922063446, 92709830230)[rank]
                self.assertEqual(fetched, wanted, (tp, rank))

    def test_every_tensor_finds_its_place(self):
        self.check_tensors(pure=False)

    def test_every_tensor_finds_its_place_in_bf16(self):
        self.check_tensors(pure=True)

    def check_tensors(self, pure):
        """Of the experts, which are all alike, the first and the last."""

        def weights():
            for name, (dtype, shape) in CHECKPOINT.items():
                if not (expert := re.search(r"\.experts\.(\d+)\.", name)) or expert[1] in ("0", "511"):
                    yield name, torch.empty(shape, dtype=DTYPES[dtype], device="meta")

        # Meta devices have no CUDA event pool. Apply just the production weight policy.
        def shapes_only(weight):
            if pure:
                raise AssertionError("unexpected MXFP8 conversion")
            return weight.to(ml5.MXFP8_VALUE_DTYPE), weight.new_empty(weight.shape[0], weight.shape[1] // 32, dtype=torch.uint8)

        self.enterContext(mock.patch.dict(os.environ, launch.BF16 if pure else launch.TRUNK))
        self.enterContext(mock.patch.object(ml5, "_TRUNK_TO_MXFP8", not pure))
        self.enterContext(mock.patch.object(ml5, "_synthesize_mxfp8", shapes_only))
        in_all = []
        for count in SPARKS:
            config, group = config_for(spark.PARAMS, count), spark.Group(count)
            sizes, parts = set(), set()
            for rank in range(count):
                model = spark.build(config, group, rank, device="meta")
                self.assertEqual(any(p.dtype == torch.float8_e4m3fn for p in model.parameters()), not pure)
                loaded, load = set(), model.language_model.load_weights
                model.language_model.load_weights = lambda named: loaded.update(load(named))
                model.load_weights(weights())
                self.assertEqual({name for name, _ in model.language_model.named_parameters()} - loaded, set())
                draft = spark.build(config, group, rank, device="meta", draft=True)
                self.assertEqual({name for name, _ in draft.named_parameters()} - draft.load_weights(weights()), set())
                sizes.add(sum(weight.nbytes for weight in model.parameters()) / 2**30)
                everything = {f"draft {n}": w for n, w in draft.named_parameters() if "embed_tokens" not in n and "lm_head" not in n}
                everything |= dict(model.named_parameters())
                in_experts = sum(weight.nbytes for name, weight in everything.items() if ".mlp.experts." in name) / 2**30
                parts.add((sum(weight.nbytes for weight in everything.values()) / 2**30 - in_experts, in_experts))
            self.assertEqual((len(sizes), len(parts)), (1, 1), "every Spark holds as much as the others")
            # The launcher's plan has the output head in BF12 in place of BF16, and in the drafts' 4 and 2 bits.
            others, in_experts = parts.pop()
            head = spark.PARAMS["vocab_size"] * spark.PARAMS["dim"] / count / 2**30
            others += head * (1.5013 - 2 + 4.5 / 8 + 2 / 8)
            planned, whole = launch.WEIGHTS[count]
            if pure:
                planned = launch.BF16_GIB[count]
            with self.subTest(count=count, others=others):
                self.assertTrue(planned - 1 < others <= planned)
            resident = launch.memory_plan(count, argparse.Namespace(env=[], kv_gib=None, reference=False, pure_bf16_trunk=pure))["experts"]
            if count > 2:  # else the rest are in the packs: test_experts.py
                neurons = -(-7168 // count // 128) * 128  # of an expert, on each Spark
                self.assertEqual(in_experts * 2**30, 37 * 512 * 2 * neurons * 1536 * 17 // 32)  # all that Mistral's have
                resident = 37 * 512 * in_b12x(neurons) / 2**30
                self.assertTrue(whole - 1 < resident <= whole, (count, resident))
            in_all.insert(0, f"{others + resident:.1f}")
            print(f"{count} Sparks: {sizes.pop():.2f} GiB of weights each; the plan's parts: {others:.2f}, experts {in_experts:.2f}")
        label = "BF16 control" if pure else "Loaded: weights and experts"
        self.assertIn(f"| {label} | {' | '.join(in_all)} |\n", (spark.patched.ROOT / "ARCHITECTURE.md").read_text())


class ContentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = params = copy.deepcopy(spark.PARAMS) | {"dim": 256, "n_layers": 5, "hybrid_layer_pattern": "M-*EM"}
        params["dsa"]["sharing"] = "off,off,full,off,off"
        params["moe"] |= {"num_experts": 16, "expert_latent_dim": 768}
        params["vision_encoder"] |= {"num_hidden_layers": 1, "hidden_size": 256}
        random = torch.Generator().manual_seed(1)
        cls.checkpoint = {}
        for name, (dtype, shape) in spark.checkpoint(params).items():
            if dtype == "U8":
                cls.checkpoint[name] = torch.randint(0, 256, shape, dtype=torch.uint8, generator=random)
            else:
                cls.checkpoint[name] = torch.randn(shape, generator=random).to(DTYPES[dtype])

    def shards(self, count: int) -> list[dict[str, torch.Tensor]]:
        """Each Spark's weights of the target and draft model, those of merged projections apart again."""
        config, group, ranks = config_for(self.params, count), spark.Group(count), []
        for rank in range(count):
            ranks.append({})
            for draft in (False, True):
                model = spark.build(config, group, rank, device="cpu", draft=draft)
                model.load_weights(self.checkpoint.items())
                for name, weight in model.named_parameters():
                    if draft and ("embed_tokens" in name or "lm_head" in name):
                        continue  # shared with the target
                    module = model.get_submodule(name.rpartition(".")[0])
                    parts = getattr(module, "output_partition_sizes", [weight.shape[0]])
                    for i, part in enumerate(weight.data.split(parts)):
                        ranks[-1][f"{draft} {name} {i}"] = part.view(torch.uint8) if part.dtype == ml5.MXFP8_VALUE_DTYPE else part
        return ranks

    def test_shards_add_up_to_the_whole_weight(self):
        """What each Spark holds in MXFP8, side by side, is what one Spark holds, and after it only silent units."""
        ((whole),) = self.shards(1)
        self.assertGreater(sum(name.endswith("weight_scale 0") for name in whole), 15)
        for count in SPARKS[1:]:
            ranks, split = self.shards(count), 0
            for name, one in whole.items():
                parts = [rank[name] for rank in ranks]
                dims = [d for d in range(one.ndim) if parts[0].shape[d] != one.shape[d]]
                if not dims:
                    self.assertTrue(all(torch.equal(part, one) for part in parts), name)
                    continue
                (dim,), split = dims, split + 1
                together = torch.cat(parts, dim)
                self.assertTrue(torch.equal(together.narrow(dim, 0, one.shape[dim]), one), f"{name} on {count} Sparks")
                added = together.narrow(dim, one.shape[dim], together.shape[dim] - one.shape[dim])
                if count != 3:
                    self.assertEqual(added.numel(), 0, name)
                elif not re.search(r"qkv\S* [013]|conv1d|w_decay_beta|A_log|dt_bias|o_norm|scale", name):
                    self.assertFalse(added.any(), f"{name}: units that were added must stay silent")
            self.assertGreater(split, 30)

    def test_shards_of_experts_add_up_to_whole_experts(self):
        """Every neuron of the checkpoint is on one of the Sparks, bit for bit."""
        for count in (3, 4):
            ranks = self.shards(count)
            for at, layer in (("layers.2.", "False language_model.model.layers.1."), ("mtp_layers.0.", "True model.layers.3.")):
                names = [name for name in ranks[0] if name.startswith(f"{layer}mlp.experts.")]
                self.assertEqual(len(names), 4, names)
                for e in range(self.params["moe"]["num_experts"]):
                    parts = zip(experts.PARTS, ("w13_weight 0", "w13_weight_scale 0", "w2_weight 0", "w2_weight_scale 0"), (0, 0, 1, 1))
                    for part, vllms, dim in parts:
                        (name,), whole = (name for name in names if name.endswith(vllms)), self.checkpoint[f"{at}experts.{e}.{part}"]
                        together = torch.cat([rank[name][e] for rank in ranks], dim)
                        self.assertTrue(torch.equal(together.narrow(dim, 0, whole.shape[dim]), whole), f"{name} on {count} Sparks")

    def test_the_draft_model_s_input_is_split_like_its_weights(self):
        dim = spark.PARAMS["dim"]
        embedded, hidden = torch.arange(1.0, 2 * dim + 1).view(1, -1).split(dim, -1)
        for count in SPARKS:
            whole = torch.cat([_shard_eagle_inputs(embedded, hidden, rank, count) for rank in range(count)], -1)
            self.assertTrue(torch.equal(whole[:, : 2 * dim], torch.cat((embedded, hidden), -1)))
            self.assertFalse(whole[:, 2 * dim :].any())


if __name__ == "__main__":
    unittest.main()
