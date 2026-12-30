"""One and two Sparks that read most of their experts from the NVMe drive compute the dense model of test_equivalence.py too.

Everything between the checkpoint's files and b12x's kernels is the real thing: the store and its builder, the loader,
b12x's packing, vLLM's b12x backend, the pager with its thread and its kernels. Only the experts are fewer neurons wide.
"""

import json
import os
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest import mock

os.environ["ML5_TEST_MOE"] = '{"expert_latent_dim": 256, "expert_hidden_dim": 1024}'

import cpu_b12x
import spark
import torch
from cpu_pager import pager
from safetensors.torch import save_file
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.model_loader import get_model_loader
from vllm.models.mistral.mistral_large5.nvidia import moe

from ml5_spark import experts, snapshot

through_b12x = Mxfp4MoEMethod.apply
import test_equivalence as model  # noqa: E402

Mxfp4MoEMethod.apply = through_b12x  # which test_equivalence.py goes around
model._on_cpu.impl("ml5_ask_for_experts", moe._ml5_ask_for_experts, "CPU")
experts.DISK_RESERVE_GIB = 0  # a Mac may have less


def kernel(x, routing, ids, weights_of):
    return model.experts(x, routing, ids, lambda slot: [model.dequantized(*w) for w in weights_of(slot)])


class PagedRank(model.Rank):
    def __init__(self, config, group, rank):
        self.config = config
        super().__init__(config, group, rank)
        in_store = {n.rpartition(".")[2] for m in (self.model, self.draft) for n, _ in m.named_parameters() if ".experts." in n}
        assert in_store == {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"}  # so snapshots may leave these out
        for module in (*self.model.modules(), *self.draft.modules()):
            if isinstance(method := getattr(module, "quant_method", None), Mxfp4MoEMethod):
                method.process_weights_after_loading(module)

    def load(self, model) -> None:
        draft = "MTP" in type(model).__name__
        with set_current_vllm_config(self.config):
            get_model_loader(self.config.load_config).load_weights(
                model, self.config.speculative_config.draft_model_config if draft else self.config.model_config
            )


class Paged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.checkpoint, cls.stores = Path(directory.name, "model"), Path(directory.name, "experts")
        cls.checkpoint.mkdir()
        (cls.checkpoint / "params.json").write_text(json.dumps(model.SMALL))
        for part in range(3):
            weights = {name: model.tensor(name).clone(memory_format=torch.contiguous_format) for name in [*model.CHECKPOINT][part::3]}
            save_file(weights, cls.checkpoint / f"consolidated-{part}.safetensors")
        cpu_b12x.install(kernel)

    def sparks(self, count: int, slots: int, buffers: int = 80) -> list[PagedRank]:
        group, pagers = spark.Group(count), []
        experts.main([str(self.checkpoint), str(self.stores), "--tp", str(count)])
        for rank in range(count):
            path = experts.find(str(self.checkpoint), str(self.stores), count, rank)
            entries = json.loads(path.with_suffix(".json").read_text())["layers"]
            self.assertEqual(path.stat().st_size, sum(experts.EXPERTS * entry["bytes"] for entry in entries))
            record = max(entry["bytes"] for entry in entries)
            budget = slots * sum(entry["bytes"] for entry in entries) + (buffers + 2 * pager.WAVE) * record + 4096
            with torch.device("meta"):  # as in test_pager.py
                pagers.append(pager.Pager(path, budget / 2**30, buffers * record / 2**30, torch.device("cpu")))
            self.addCleanup(pagers[-1].close)
            self.assertEqual(pagers[-1].slots, slots)
        self.enterContext(mock.patch.object(pager, "pager", lambda: pagers[group.rank]))
        self.enterContext(mock.patch.dict(os.environ, ML5_SNAPSHOT_DIR="/none"))
        self.enterContext(mock.patch.object(snapshot, "complete", lambda paths, group: False))
        snapshot.register()
        config = spark.engine_config(model.SMALL, count, self.checkpoint, enforce_eager=True, mm_encoder_attn_backend="TORCH_SDPA")
        ranks = [PagedRank(config, group, rank) for rank in range(count)]
        self.group, self.pagers = group, pagers
        return ranks

    def missed(self) -> list[int]:
        """How many of the experts that each rank's layers needed were not resident, so far."""
        counts = []
        for self.group.here.rank in range(self.group.world_size):
            totals = pager._integers(5, pager.ctypes.c_uint64)
            pager.library().ml5_totals(pager.pager().host, totals)
            counts.append(totals[1] + totals[3])
        return counts

    def check(self, count: int, slots: int, buffers: int = 80) -> list[PagedRank]:
        ranks = self.sparks(count, slots, buffers)
        results = self.group.run(*(rank.run for rank in ranks))  # steps of up to eight tokens
        model.Equivalence.check_against_the_dense_model(self, results[0])
        in_steps = self.missed()
        other = [[token * 7 % 262144 for token in text] for text in model.TEXTS]
        prompts = [(request, 0, text) for request, text in enumerate(other)]  # 36 tokens at once
        for hidden in self.group.run(*(lambda rank=rank: rank.prefill(prompts) for rank in ranks)):
            self.assertTrue(torch.equal(hidden, torch.cat([model.DENSE.hidden(text) for text in other])))
        self.assertEqual(len(set(in_steps)), 1)
        self.assertEqual(len(set(self.missed())), 1)
        for peer in self.pagers[1:]:
            for a, b in zip(self.pagers[0].layers, peer.layers, strict=True):
                self.assertTrue(torch.equal(a.table, b.table))
        for in_steps, in_all in zip(in_steps, self.missed(), strict=True):
            self.assertGreater(min(in_steps, in_all - in_steps), pager.WAVE)
        return ranks

    def test_pack_preserves_every_native_code_and_scale_including_negative_zero(self):
        inputs = [torch.arange(2 * r * c, dtype=torch.int64).byte().reshape(2, r, c)
                  for r, c in ((512, 128), (512, 8), (256, 256), (256, 16))]
        records, sizes = experts.pack(*inputs)
        planes = records[:, :sum(sizes)].split(sizes, dim=1)
        for i in range(2):
            for start, r, c in ((0, 512, 256), (2, 256, 512)):
                codes, scales = (part[i].view(torch.int32) for part in planes[start:start + 2])
                got = cpu_b12x.unpacked(codes, scales, r, c)
                for tensor, source in zip(got, inputs[start:start + 2], strict=True):
                    self.assertTrue(torch.equal(tensor, source[i]))

    def test_fused_pack_matches_the_serving_layout_for_both_strided_rank_slices(self):
        random = torch.Generator().manual_seed(7)
        w1, s1, w2, s2 = [torch.randint(0, limit, (2, r, c), dtype=torch.uint8, generator=random)
                          for r, c, limit in ((1024, 128, 256), (1024, 8, 248), (256, 512, 256), (256, 32, 248))]
        for a, b in ((0, 1024), (0, 512), (512, 1024)):
            share = w1[:, a:b], s1[:, a:b], w2[..., a//2:b//2], s2[..., a//32:b//32]
            packed = experts.prepare_experts(*(part.contiguous().clone() for part in share))
            records, sizes = experts.pack(*share)
            for name, plane in zip(experts.SECTIONS, records[:, :sum(sizes)].split(sizes, dim=1), strict=True):
                expected = getattr(packed, name).contiguous().view(torch.uint8).reshape(2, -1)
                self.assertTrue(torch.equal(plane, expected), (name, a, b))
            self.assertFalse(records[:, sum(sizes):].any())

    def test_shortcut_issues_only_one_exact_topk_before_the_mixer(self):
        layer, fake = mock.Mock(), mock.Mock(experts_per_token=10)
        with (mock.patch.dict(moe._PAGED_MOES, {42: fake}), mock.patch.object(pager, "layer", return_value=layer),
              mock.patch.object(moe, "dbo_enabled", return_value=False)):
            for rows in (pager.STEP_TOKENS, pager.STEP_TOKENS + 1, 6500):
                logits = torch.empty(rows, 512)
                pair = torch.empty(rows, 10), torch.zeros(rows, 10, dtype=torch.int32)
                fake.routing_function.return_value = pair
                self.assertIs(moe._ml5_ask_for_experts(logits, 42), logits)
                self.assertIs(moe.MistralLatentMoE._routing_asked_for(fake), pair)
                self.assertIsNone(fake.routed)
                fake.routing_function.assert_called_once()
                fake.routing_function.reset_mock()
                operation = layer.ask if rows <= pager.STEP_TOKENS else layer.prefetch
                operation.assert_called_once_with(pair[1])
                operation.reset_mock()
            with mock.patch.object(moe, "dbo_enabled", return_value=True):
                moe._ml5_ask_for_experts(logits, 42)
                fake.routing_function.assert_not_called()

    def test_a_decode_step_also_guesses_for_the_next_moe_and_a_prompt_does_not(self):
        layers = {"here": mock.Mock(), "next": mock.Mock()}
        ids, likely = (torch.full((2, 10), i, dtype=torch.int32) for i in (1, 2))
        here = mock.Mock(experts_name="here", experts_per_token=10, following=43)
        here.routing_function.return_value = None, ids
        following = mock.Mock(experts_name="next", following=None)
        following.likely_experts.return_value = likely
        with (mock.patch.dict(moe._PAGED_MOES, {42: here, 43: following}), mock.patch.object(pager, "layer", layers.get),
              mock.patch.object(moe, "dbo_enabled", return_value=False)):
            streams = torch.empty(pager.STEP_TOKENS, 8)
            moe._ml5_ask_for_experts(torch.empty(pager.STEP_TOKENS, 512), 42, streams)
            layers["here"].ask.assert_called_once_with(ids, (layers["next"], likely))
            following.likely_experts.assert_called_once_with(streams)
            moe._ml5_ask_for_experts(torch.empty(pager.STEP_TOKENS + 1, 512), 42, streams)
            layers["here"].prefetch.assert_called_once_with(ids)
            following.likely_experts.assert_called_once()
            self.assertEqual(layers["next"].mock_calls, [])

    def test_shared_experts_fork_before_paged_compute_and_join_after_projection(self):
        order = []
        def mark(label, tensor):
            order.append(label)
            return tensor
        x = torch.ones(3, 8)
        layer = SimpleNamespace(streamed=False, asks_ahead=True, _overlap_shared_experts=True, up_sharded=True,
                                reduce_combined=False, hidden_size=8, experts=lambda a, _: mark("paged", a),
                                routed_expert_norm=lambda a: a, routed_expert_up_proj=lambda a: (mark("up", a), None))
        with (mock.patch.object(moe, "dbo_enabled", return_value=False),
              mock.patch.object(moe, "tensor_model_parallel_all_reduce", lambda a: mark("reduce", a)),
              mock.patch.object(torch.ops.vllm, "ml5_shared_experts_fork", lambda ffn, dep, key: mark("fork", ffn)),
              mock.patch.object(torch.ops.vllm, "ml5_shared_experts_join", lambda token, *args: mark("join", token))):
            routed, result = moe.MistralLatentMoE.forward(layer, x, x, x, router_logits=x, routed_input=x)
        self.assertIsNone(routed)
        self.assertTrue(torch.equal(result, x * 2))
        self.assertEqual(order, ["fork", "paged", "reduce", "up", "join"])

    def test_ordered_scores_through_the_patched_b12x_backend(self):
        from vllm.model_executor.layers.fused_moe.b12x import score_in_order

        def score(rank, prompts):
            token = score_in_order.set(True)
            try:
                hidden = rank.prefill(prompts)
                return hidden, rank.target.compute_logits(hidden[-1:])
            finally:
                score_in_order.reset(token)

        for count in (1, 2, 3):
            with self.subTest(count=count):
                ranks = self.sparks(count, 156)
                for length in (4, 16):
                    text = model.TEXTS[0][:length]
                    expected = model.DENSE.hidden(text)
                    readings = []
                    for labels in ((1024, 1025), (1025, 1024)):
                        results = self.group.run(*(lambda rank=rank: score(rank, [(0, 0, text)]) for rank in ranks))
                        for hidden, _ in results:
                            self.assertTrue(torch.equal(hidden, expected))
                        logits = results[0][1]
                        self.assertTrue(torch.equal(logits, model.DENSE.logits(expected[-1:])))
                        readings.append(model.binary_score(logits, labels))
                    self.assertLessEqual(abs(sum(readings) - 1), .015)
                    self.assertEqual(sum(readings), 1.)

    def test_three_sparks_with_padded_native_tiles(self):
        self.check(3, 250)

    def test_one_spark_with_a_third_of_the_experts_in_memory(self):
        self.check(1, 156)

    def test_two_sparks_with_half_of_the_experts_in_memory(self):
        self.check(2, 250)

    def test_two_sparks_that_read_what_the_next_moe_will_probably_need(self):
        ranks = self.check(2, 250, 144)
        for rank, paging in zip(ranks, self.pagers, strict=True):
            trunk = [m for m in rank.model.modules() if isinstance(m, moe.MistralLatentMoE)]
            self.assertGreater(len(trunk), 1)
            self.assertEqual([m.following for m in trunk], [*map(id, trunk[1:]), None])
            begun, used, complete, _ = pager.prestage_stats(paging.host)
            self.assertTrue(begun >= used >= complete > 0, (begun, used, complete))
        for draft in (m for m in ranks[0].draft.modules() if isinstance(m, moe.MistralLatentMoE)):
            self.assertIsNone(draft.following)


if __name__ == "__main__":
    unittest.main()
