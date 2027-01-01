"""Real TP3/TP4 model geometry, synthetic replay prices and worst-case storage."""
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import test_split as fixture
import torch
from test_strands import Rows, Weight
from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel

from ml5_spark import launch, strands, warmup


def _worst_encoding(weight):
    """The wire layout's literal 8th bit on every tile, no compression credit."""
    n, k = weight.out_features, weight.in_features
    tiles = n * k // 1024
    def empty(*shape):
        return torch.empty(*shape, dtype=torch.int32, device="meta")
    return strands.Strands(empty(tiles, 224), empty(tiles, 2), empty(tiles, 32),
                           weight.weight.scale_rows, n, k, frozenset())


def _prices(weights, packed, modes):
    # At least one real vetoed row in both classes implicated in the audit.
    times = torch.full((16, 1 + len(modes)), 97., dtype=torch.float64)
    times[:, 0] = 100.
    if (packed[0].n, packed[0].k) in ((5632, 896), (7552, 5632)):
        times[-1, 1:] = 98.001
    return times


class Geometry(unittest.TestCase):
    def test_savings_realized_on_one_class_can_pay_for_the_next_plain_copy(self):
        layers = []
        for n in (896, 1808):
            values = torch.empty((n, 384), dtype=torch.float8_e4m3fn, device="meta")
            scales = torch.empty((1, n, 12), dtype=torch.uint8, device="meta")
            weight = Weight(Rows(values, scales, scales.clone()), n, 384)
            layers.append(SimpleNamespace(b12x_mxfp8_packed_weight=weight))

        def encode(weight):
            p = _worst_encoding(weight)
            if p.n == 896:
                p.planes = p.planes[:0]
            return p

        # Together the two literal encodings exceed 1 MiB. The first
        # contains no exceptions, so the second copy now fits as well.
        group = SimpleNamespace(world_size=4, cpu_group=object())
        with (mock.patch.dict(os.environ, ML5_STRANDS_MIB="1"),
              mock.patch.object(strands, "_kernel"), mock.patch.object(strands, "_trial", _prices),
              mock.patch.object(strands, "_checked", encode), mock.patch.object(torch, "cuda") as cuda,
              mock.patch.object(torch.distributed, "all_reduce")):
            cuda.memory_allocated.return_value = 0
            strands.prepare([SimpleNamespace(modules=lambda: iter(layers))], group)
        self.assertGreater((896 + 1808) * 384 * 133 // 128, 1 << 20)
        self.assertLessEqual(sum(layer._ml5_strands.nbytes for layer in layers), 1 << 20)
        self.assertTrue(all(layer._ml5_strands.keep_plain for layer in layers))

    def test_retained_prefill_copy_fits_when_every_class_wins_some_rows(self):
        for chosen in ("abd", "abdc"):
            with self.subTest(chosen=chosen):
                self.check(chosen)

    def model(self, chosen):
        tp = len(chosen)
        nodes = launch.load_nodes(chosen)
        env = launch.node_environment(nodes, nodes[0] | {"memory_gib": 117})
        config = fixture.config_for(fixture.spark.PARAMS, tp)
        peers = fixture.spark.Group(tp)
        with (mock.patch.dict(os.environ, env), mock.patch.object(fixture.ml5, "PREFETCH_ENABLED", True),
              mock.patch.object(torch.cuda, "Stream"), mock.patch.object(torch.cuda, "Event"),
              mock.patch.object(B12xMxfp8LinearKernel, "is_supported", return_value=(True, None))):
            models = [fixture.spark.build(config, peers, 0, device="meta", draft=draft) for draft in (False, True)]
        linears, prefill_only, gates = [], [], set()
        for model in models:
            for layer in model.modules():
                if getattr(layer, "_ml5_gdp_candidate", False):
                    layer._ml5_gdp_gather = object()
                    gates.add(layer.wqkv_gate)
                weight = getattr(layer, "weight", None)
                if getattr(weight, "dtype", None) == torch.float8_e4m3fn:
                    n, k = weight.shape
                    scales = torch.empty((1, n, k // 32), device="meta", dtype=torch.uint8)
                    layer.b12x_mxfp8_packed_weight = Weight(Rows(weight, scales, scales.clone()), n, k)
                    if getattr(layer, "_ml5_prefill_only", False):
                        prefill_only.append(layer)
                    else:
                        linears.append(layer)
        self.assertEqual((len(gates), len(linears), len(prefill_only)), (40, 276, 24))
        forms = warmup._linear_shapes(models)
        self.assertEqual(sum("compact" in f for f in forms.values()), 4)
        return models, linears, gates, env

    def test_tp3_audit_budget_and_a_tighter_peer_never_lose_decode_to_copies(self):
        models, linears, gates, env = self.model("abd")
        originals = [layer.b12x_mxfp8_packed_weight for layer in linears]
        group = SimpleNamespace(world_size=3, cpu_group=object())
        # Also stress the case where every class needs a fallback at M=16.
        def partial(weights, packed, modes):
            times = _prices(weights, packed, modes)
            times[-1, 1:] = 99.
            return times

        for prices in (_prices, partial):
            results = []
            for local in (585, 3072):
                def peer(tensor, op, group):
                    if op == torch.distributed.ReduceOp.MIN and tensor.item() > 276:
                        # The peer has the same worst-case encoding, but only
                        # 585 MiB before the reserve and any earlier releases.
                        tensor.sub_((local - 585) << 20)
                with (mock.patch.dict(os.environ, env | {"ML5_STRANDS_MIB": str(local)}),
                      mock.patch.object(strands, "_kernel"), mock.patch.object(strands, "_trial", prices),
                      mock.patch.object(strands, "_checked", _worst_encoding), mock.patch.object(torch, "cuda") as cuda,
                      mock.patch.object(torch.distributed, "all_reduce", peer)):
                    cuda.memory_allocated.return_value = 0
                    strands.prepare(models, group)
                self.assertEqual(sum(hasattr(layer, "_ml5_strands") for layer in linears), 276)
                copies, cost = [], 0
                for layer, native in zip(linears, originals, strict=True):
                    coded = layer._ml5_strands
                    copies.append(bool(layer.b12x_mxfp8_packed_weight.weight.values.numel()))
                    self.assertEqual(copies[-1], coded.keep_plain)
                    self.assertIn(3, coded.rows)
                    if prices is partial or (coded.n, coded.k) in ((5632, 896), (7552, 5632)):
                        self.assertNotIn(16, coded.rows)
                    cost += coded.nbytes - strands._released(native, coded)
                    del layer._ml5_strands
                    layer.b12x_mxfp8_packed_weight = native
                self.assertLessEqual(cost, (585 - 200) << 20)
                self.assertGreater(sum(copies), 0)
                self.assertLess(sum(copies), 236)
                results.append(copies)
            self.assertEqual(*results)

    def check(self, chosen):
        tp = len(chosen)
        nodes = launch.load_nodes(chosen)
        models, linears, gates, env = self.model(chosen)
        originals = [layer.b12x_mxfp8_packed_weight for layer in linears]
        # Identity collectives model equally priced, equally provisioned peers.
        group = SimpleNamespace(world_size=tp, cpu_group=object())
        with (mock.patch.dict(os.environ, env), mock.patch.object(strands, "_kernel"),
              mock.patch.object(strands, "_trial", _prices), mock.patch.object(strands, "_checked", _worst_encoding),
              mock.patch.object(torch, "cuda") as cuda, mock.patch.object(torch.distributed, "all_reduce") as vote):
            cuda.memory_allocated.return_value = 0
            strands.prepare(models, group)
        votes = {call.kwargs["op"] for call in vote.call_args_list}
        self.assertEqual(votes, {torch.distributed.ReduceOp.MIN, torch.distributed.ReduceOp.MAX})
        self.assertEqual(sum(hasattr(layer, "_ml5_strands") for layer in linears), 276)
        used = 0
        for layer in linears:
            packed, coded = layer.b12x_mxfp8_packed_weight, layer._ml5_strands
            self.assertEqual(coded.keep_plain, layer not in gates)
            self.assertEqual(bool(packed.weight.values.numel()), layer not in gates)
            if layer not in gates:
                self.assertIs(strands.restore(packed, coded), packed)
            if (coded.n, coded.k) in ((5632, 896), (7552, 5632)):
                self.assertNotIn(16, coded.rows)
            used += coded.nbytes - (coded.n * coded.k * 33 // 32 if layer in gates else 0)
        self.assertLessEqual(used, (int(env["ML5_STRANDS_MIB"]) - (200 if tp == 3 else 0)) << 20)
        # A vetoed GDP gather cannot hide reconstruction. With sufficient
        # measured headroom even those forty gates can retain both copies.
        for layer, weight in zip(linears, originals, strict=True):
            del layer._ml5_strands
            layer.b12x_mxfp8_packed_weight = weight
        for model in models:
            for layer in model.modules():
                if getattr(layer, "_ml5_gdp_candidate", False):
                    layer._ml5_gdp_gather = None
        env = launch.node_environment(nodes, nodes[0] | {"memory_gib": 120})
        with (mock.patch.dict(os.environ, env), mock.patch.object(strands, "_kernel"),
              mock.patch.object(strands, "_trial", _prices), mock.patch.object(strands, "_checked", _worst_encoding),
              mock.patch.object(torch, "cuda") as cuda, mock.patch.object(torch.distributed, "all_reduce")):
            cuda.memory_allocated.return_value = 0
            strands.prepare(models, group)
        self.assertTrue(all(layer._ml5_strands.keep_plain for layer in linears))
        self.assertTrue(all(layer.b12x_mxfp8_packed_weight is w for layer, w in zip(linears, originals, strict=True)))
        self.assertLessEqual(sum(layer._ml5_strands.nbytes for layer in linears),
                             (int(env["ML5_STRANDS_MIB"]) - (200 if tp == 3 else 0)) << 20)


if __name__ == "__main__":
    unittest.main()
