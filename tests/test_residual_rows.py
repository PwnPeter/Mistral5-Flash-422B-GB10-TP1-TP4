"""Three and four Sparks that each keep only their share of a step's residual rows (0318) compute the dense model of
test_equivalence.py too, bit for bit: vLLM's model code, with the engine's settings, on one thread for each Spark."""

import contextlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.update(VLLM_ML5_OVERLAP_SHARED_EXPERTS="1")

import spark
import test_equivalence as whole
import torch
from vllm.models.mistral.mistral_large5.nvidia import model, moe, prefetch, sp_residual
from vllm.utils import torch_utils

from ml5_spark import sm121

for op, run in {
    "ml5_prefetch_all_reduce": prefetch._prefetch_all_reduce, "ml5_shortcut_all_reduce": prefetch._shortcut_all_reduce,
    "ml5_shared_experts_fork": moe._ml5_shared_experts_fork, "ml5_shared_experts_join": moe._ml5_shared_experts_join,
}.items():  # fmt: skip
    torch_utils.vllm_lib.impl(op, run, "CPU")
STEPS = [3, 6, *(4 * len(window) for window in whole.WINDOWS)]  # the tokens of each step of `Rank.run`


beside: list[int] = []  # the ranks that ran something on their side stream, each time


def sparks(count: int, fewest: int | None, work=whole.Rank.run):
    """What each of so many Sparks computes, the rows that it kept in the steps that were split, and the shapes of all that
    was sent. `fewest`: the setting, None for none."""
    beside.clear()
    groups, kept, quiet, group = [], [], mock.MagicMock(), spark.Group
    settings = {} if fewest is None else {"VLLM_ML5_SP_RESIDUAL": str(fewest)}
    shard = lambda x: kept.append((group.here.rank, len(rows := sp_residual.sp_shard(x)))) or rows  # noqa: E731
    with (
        mock.patch.dict(os.environ, settings), mock.patch.object(model, "sp_shard", shard),
        mock.patch.object(spark, "Group", lambda size: groups.append(group(size)) or groups[-1]),
        # As on a Spark, the layers leave their sums to the decoder layer.
        mock.patch.object(model, "PREFETCH_ENABLED", True), mock.patch.object(sm121, "launch_prefetch", quiet),
        mock.patch.object(prefetch, "OVERLAP_SHORTCUT", True), mock.patch.object(torch.Tensor, "record_stream", quiet),
        mock.patch.object(prefetch, "current_stream", quiet), mock.patch.object(torch.cuda, "current_stream", quiet),
        mock.patch.object(torch.cuda, "Stream", quiet), mock.patch.object(torch.cuda, "Event", quiet),
        mock.patch.object(torch.cuda, "stream", lambda stream: beside.append(group.here.rank) or contextlib.nullcontext()),
    ):  # fmt: skip
        results = whole.sparks(count, work)
    return results, kept, groups[0].collectives


class ResidualRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (cls.one,), *_ = sparks(1, 2)
        ((cls.resumed, _),), *_ = sparks(1, 2, whole.Rank.resume)

    def test_split_steps_compute_the_dense_model(self):
        """Prompts in chunks and decode windows, of lengths that the Sparks can share evenly and of others."""
        whole.Equivalence.check_against_the_dense_model(self, self.one)
        for count in (3, 4):
            ranks, kept, _ = sparks(count, 2)
            self.assertEqual(sorted(kept), sorted((rank, -(-rows // count)) for rank in range(count) for rows in STEPS))
            # Each MoE routes beside the mixer's sum and has its shared experts beside the latent one. The drafter only has these.
            self.assertEqual(len(beside), count * (2 * whole.PATTERN.count("E") * len(STEPS) + 1))
            for rank, results in enumerate(ranks):
                for name, expected in self.one.items():
                    if rank == 0 or results[name] is not None:  # only the first Spark gets the logits
                        self.assertTrue(torch.equal(results[name], expected), f"{name} on {count} Sparks")

    def test_both_gathers_beside_compute_match_dense(self):
        with mock.patch.object(model, "_OVERLAP_GATHER", 2), mock.patch.object(moe, "_OVERLAP_GATHER", 2):
            for count in (3, 4):
                ranks, _, _ = sparks(count, 2)
                self.assertEqual(len(beside), count * (4 * whole.PATTERN.count("E") * len(STEPS) + 1))
                for rank, results in enumerate(ranks):
                    for name, expected in self.one.items():
                        if rank == 0 or results[name] is not None:
                            self.assertTrue(torch.equal(results[name], expected), (name, count, rank))

    def test_a_split_prompt_keeps_the_states_for_the_prefix_cache(self):
        for count in (3, 4):
            ranks, kept, _ = sparks(count, 2, whole.Rank.resume)
            self.assertEqual(len(kept), 2 * count)
            for before, resumed in ranks:
                self.assertTrue(torch.equal(before, self.resumed))
                self.assertTrue(torch.equal(resumed, self.resumed))

    def test_a_shorter_step_is_what_it_was(self):
        """The same sums of the same shapes in the same order, and nothing split."""
        _, kept, sent = sparks(3, None)
        self.assertEqual(kept, [])
        _, kept, sent_now = sparks(3, max(STEPS) + 1)
        self.assertEqual((kept, sent_now), ([], sent))
        some, kept, _ = sparks(3, max(STEPS))
        self.assertEqual(sorted(kept), sorted([(rank, 3) for rank in range(3)] * STEPS.count(8)))
        for name, expected in self.one.items():
            self.assertTrue(torch.equal(some[0][name], expected), name)

    def test_one_collective_reproduces_full_matrix_quantization(self):
        from vllm.model_executor.kernels.linear.mxfp8 import b12x
        from types import SimpleNamespace

        source = spark.SITE / "flashinfer/experimental/b12x/gemm/_shared/wo_mxfp8.py"
        scale_of = spark.patched.pieces(source, "_scale_u8_from_max_abs", torch=torch, FP8_E4M3_MAX=448.)._scale_u8_from_max_abs

        def quantize(x):
            blocks = x.float().reshape(len(x), -1, 32)
            exponents = scale_of(blocks.abs().amax(-1))
            raw = (blocks / torch.exp2(exponents.float() - 127).unsqueeze(-1)).to(torch.float8_e4m3fn)
            return raw.view(torch.uint8).reshape_as(x), exponents

        def kernel(x, values, scales, mma):
            self.assertEqual(values.data_ptr() + x.numel(), scales.data_ptr())
            self.assertEqual(mma.numel(), -(-len(x) // 128) * 128 * (x.shape[1] // 32))
            raw, exponent = quantize(x)
            values.view(torch.uint8).view_as(x).copy_(raw)
            scales[0].copy_(exponent)

        q = mock.Mock(side_effect=kernel)
        provider = SimpleNamespace(quantize_mxfp8_rows_cute=q)
        self.enterContext(mock.patch.dict(sys.modules, {"b12x._lib.quant.mxfp8_rows": provider}))
        for tp in (3, 4):
            for tokens in (2048, 2051):
                x = torch.randn(tokens, 128, dtype=torch.bfloat16)
                x[0].zero_()
                x[-1, 3] = -0.
                values, scales = quantize(x)
                blocks = torch.nn.functional.pad(x, (0, 0, 0, -tokens % tp)).chunk(tp)
                peers = [torch.cat([plane.flatten() for plane in quantize(b)])[None] for b in blocks]
                self.assertEqual(peers[0].shape, (1, len(blocks[0]) * 132))
                q.reset_mock()
                def gather(buf, dim):
                    self.assertEqual((buf.dtype, dim), (torch.uint8, 0))
                    self.assertTrue(torch.equal(buf, peers[0]))
                    return torch.cat([buf, *peers[1:]], dim)

                with (
                    mock.patch.dict(os.environ, VLLM_ML5_SP_MXFP8_AG="1"),
                    mock.patch.object(sp_residual, "tensor_model_parallel_all_gather", side_effect=gather) as collective,
                    mock.patch.object(b12x, "_import_b12x_mxfp8") as backend,
                ):
                    act = sp_residual.gather_mxfp8(blocks[0], tokens)
                    q.assert_called_once()
                    self.assertIs(q.call_args.args[0], blocks[0])
                    collective.assert_called_once()
                    self.assertTrue(torch.equal(act.data.view(torch.uint8), values))
                    self.assertTrue(torch.equal(act.scale, scales))
                    self.assertTrue(act.data.is_contiguous() and act.scale.is_contiguous())
                    layer = SimpleNamespace(b12x_mxfp8_packed_weight=object())
                    b12x._apply_b12x_mxfp8_packed_linear(layer, act, None)
                    backend.return_value.mm.assert_called_once_with(
                        (act.data, act.scale), layer.b12x_mxfp8_packed_weight, bias=None, out_dtype=x.dtype, expected_m=tokens
                    )

    def test_qkv_uses_original_bf16_index_rows_and_a_unanimous_vote(self):
        from ml5_spark import spatial
        from types import SimpleNamespace

        def quantize(x, values, scales, mma):
            values.copy_(x.unsqueeze(-1))
            scales.fill_(127)

        def project(x):
            self.assertEqual(x.dtype, torch.bfloat16)
            self.assertGreaterEqual(len(x), 2048)
            return x[:, :32], x[:, -18:]

        def gate(x):
            values = x if isinstance(x, torch.Tensor) else x.data
            return values.to(torch.float8_e4m3fn).bfloat16(), None

        provider = SimpleNamespace(quantize_mxfp8_rows_cute=quantize)
        self.enterContext(mock.patch.dict(sys.modules, {"b12x._lib.quant.mxfp8_rows": provider}))
        indexer = SimpleNamespace(project_rows=project, n_heads=2, head_dim=16,
                                  wk_weights_proj=SimpleNamespace(weight=torch.empty(18, 128)))
        for tp in (3, 4):
            group = SimpleNamespace(world_size=tp, cpu_group=object())
            layers = [SimpleNamespace(_ml5_qkv_candidate=True, indexer=indexer, qkv_proj=gate) for _ in range(12)]
            model = SimpleNamespace(modules=lambda: iter(layers))
            for tokens in (2051, 6500, 8192, 9216):
                x = torch.randn(tokens, 128, dtype=torch.bfloat16)
                x[-1, -1] = -0.
                blocks = torch.nn.functional.pad(x, (0, 0, 0, -tokens % tp)).chunk(tp)
                packets = torch.cat([spatial._qkv_packet(b, indexer) for b in blocks])
                self.assertEqual(packets.shape, (tp, len(blocks[0]) * (132 + 2 * 50)))
                group.all_gather = mock.Mock(return_value=packets)
                act, (q, kw) = spatial.gather_qkv(blocks[0], tokens, indexer, group)
                group.all_gather.assert_called_once()
                self.assertTrue(torch.equal(group.all_gather.call_args.args[0], packets[:1]))
                self.assertTrue(spatial._same_bits(q, x[:, :32]) and spatial._same_bits(kw, x[:, -18:]))
                self.assertFalse(spatial._same_bits(q, act.data[:, :32].bfloat16()))

            def vote(flags, op, group):
                self.assertEqual(op, torch.distributed.ReduceOp.MIN)
                if flags.numel() == 12:
                    flags[4] = 0

            original = spatial._qkv_packet
            def corrupt(x, idx):
                packet = original(x, idx)
                packet[0, -1] ^= 1
                return packet

            with mock.patch.object(torch.distributed, "all_reduce", side_effect=vote):
                spatial.prepare_qkv(model, group)
                self.assertEqual([m._ml5_qkv_gather is group for m in layers], [i != 4 for i in range(12)])
                with mock.patch.object(spatial, "_qkv_packet", corrupt):
                    spatial.prepare_qkv(model, group)
                self.assertTrue(all(m._ml5_qkv_gather is None for m in layers))
                with mock.patch.object(spatial, "_qkv_packet", side_effect=RuntimeError("probe failed")):
                    spatial.prepare_qkv(model, group)
                self.assertTrue(all(m._ml5_qkv_gather is None for m in layers))

    def test_chain3_single_packed_relay_starts_shared_before_routed_gemms(self):
        from ml5_spark import spatial
        from types import SimpleNamespace

        x = torch.empty(3, 5632, dtype=torch.bfloat16)
        packets = torch.arange(3 * x.numel() * 33 // 32).byte().view(3, -1)
        values, scales = spatial._planes(packets, x, 8)
        order = []

        def send(rows, dim):
            order.append("relay")
            self.assertEqual((rows.shape[1], dim), (16, 0))
            self.assertTrue(torch.equal(rows.flatten(), packets[0]))
            self.assertEqual(rows.numel() * 64, x.nbytes * 33)
            return packets.view(-1, 16)

        def shared(act):
            order.append("shared")
            self.assertTrue(torch.equal(act.data.view(torch.uint8), values.view(torch.uint8)))
            self.assertTrue(torch.equal(act.scale, scales))
            return routed * 2

        def experts(a, logits):
            router.then()
            order.append("routed")
            return a

        routed = torch.ones(8, 8)
        router = SimpleNamespace(then=None)
        experts.router = SimpleNamespace(custom_routing_function=router)
        layer = SimpleNamespace(streamed=False, asks_ahead=False, _overlap_shared_experts=True, up_sharded=True,
                                reduce_combined=False, experts=experts, routed_expert_norm=lambda a: a,
                                routed_expert_up_proj=lambda a: (a, None), hidden_size=8)
        main, side, fork, done = (mock.Mock() for _ in range(4))
        with (mock.patch.object(spatial, "CHAIN3", True),
              mock.patch("vllm.distributed.tensor_model_parallel_all_gather", side_effect=send),
              mock.patch.object(spatial, "quantize_rows", return_value=packets[:1]),
              mock.patch.dict(moe._OVERLAP_SHARED_REG, {id(layer): (shared, side, fork, done)}),
              mock.patch.object(moe, "_OVERLAP_GATHER", 2),
              mock.patch.object(moe, "tensor_model_parallel_all_reduce", lambda a: a),
              mock.patch.object(torch.cuda, "current_stream", return_value=main),
              mock.patch.object(torch.cuda, "stream", return_value=contextlib.nullcontext())):
            _, combined = moe.MistralLatentMoE.forward(
                layer, lambda: spatial.gather_ffn(x, 8), x, x, router_logits=x, routed_input=routed,
                gather_routed=lambda a: a, scatter=lambda a: a)
            self.assertEqual(order, ["relay", "shared", "routed"])
            self.assertIsNone(router.then)
            self.assertTrue(torch.equal(combined, routed * 3))
            main.wait_event.assert_called_once_with(done)

            # Decode receives both planes from the fused mixer. The op schema
            # carries both through the join even under graph compilation.
            act = spatial.gather_ffn(x, 8)
            order.clear()
            layer.experts = lambda a, _: order.append("routed") or a
            with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
                _, combined = moe.MistralLatentMoE.forward(
                    layer, act, x, x, router_logits=x, routed_input=routed)
            self.assertEqual(order, ["shared", "routed"])
            self.assertTrue(torch.equal(combined, routed * 3))
            fake = moe._ml5_shared_experts_join_fake(routed, act.data, routed.bfloat16(), id(layer), 8, act.scale)
            self.assertEqual((fake.shape, fake.dtype), (routed.shape, torch.bfloat16))

    def test_ffn_planar_gathers_and_shared_split(self):
        from ml5_spark import spatial
        from types import SimpleNamespace

        for tp in (3, 4):
            rows, k = 17, 128
            x = torch.empty(rows, k, dtype=torch.bfloat16)
            packets = torch.arange(tp * rows * 132).byte().view(tp, -1)
            tokens = rows * tp - 1
            values, scale = spatial._planes(packets, x, tokens)
            planes = [p.contiguous().view(rows * tp, -1) for p in packets.split((x.numel(), rows * 4), dim=1)]
            with (mock.patch("vllm.distributed.tensor_model_parallel_all_gather", side_effect=planes) as send,
                  mock.patch.object(spatial, "quantize_rows", return_value=packets[:1])):
                act = spatial.gather_ffn(x, tokens)
            for call, plane in zip(send.call_args_list, planes, strict=True):
                self.assertEqual(call.args[1], 0)
                self.assertTrue(torch.equal(call.args[0], plane[:rows]))
            self.assertEqual(act.data.data_ptr(), planes[0].data_ptr())
            self.assertEqual(act.scale.data_ptr(), planes[1].data_ptr())
            self.assertTrue(torch.equal(act.data.view(torch.uint8), values.view(torch.uint8)))
            self.assertTrue(torch.equal(act.scale, scale))

            order = []
            def mark(label, value):
                order.append(label)
                return value

            main, side, fork, done = (mock.Mock() for _ in range(4))
            first = torch.ones(tokens, 8)
            shared = SimpleNamespace(first_half=lambda a: mark("w1", first) if a is act else None,
                                     second_half=lambda a: mark("w2", a * 2))
            layer = SimpleNamespace(streamed=False, asks_ahead=False, _overlap_shared_experts=True, up_sharded=True, reduce_combined=False,
                                    experts=lambda a, _: mark("experts", a), routed_expert_norm=lambda a: a,
                                    routed_expert_up_proj=lambda a: (mark("up", a), None), hidden_size=8)
            with (mock.patch.dict(moe._OVERLAP_SHARED_REG, {id(layer): (shared, side, fork, done)}),
                  mock.patch.object(moe, "_OVERLAP_GATHER", True),
                  mock.patch.object(moe, "tensor_model_parallel_all_reduce", lambda a: mark("sum", a)),
                  mock.patch.object(torch.cuda, "current_stream", return_value=main),
                  mock.patch.object(torch.cuda, "stream", return_value=contextlib.nullcontext()) as stream):
                for ffn in (act.data.view(torch.uint8).to(torch.bfloat16), act):
                    order.clear()
                    shared.first_half = lambda a: mark("w1", first) if a is ffn else None
                    stream.reset_mock()
                    main.reset_mock()
                    side.reset_mock()
                    routed, combined = moe.MistralLatentMoE.forward(
                        layer, ffn, x, x, router_logits=x, routed_input=first,
                        gather_routed=lambda a: mark("gather", a), scatter=lambda a: a)
                    self.assertIsNone(routed)
                    self.assertTrue(torch.equal(combined, first * 3))
                    self.assertEqual(order, ["w1", "gather", "experts", "w2", "sum", "up"])
                    self.assertEqual(stream.call_args_list, [mock.call(side)] * 2)
                    self.assertEqual(side.wait_event.call_args_list, [mock.call(fork)] * 2)
                    main.wait_event.assert_called_once_with(done)
                    self.assertNotIn(id(layer), moe._OVERLAP_SHARED_OUT)

    def test_project_while_values_travel_and_join_before_tail(self):
        from ml5_spark import spatial
        from types import SimpleNamespace

        for tp in (3, 4):
            x = torch.randn(17, 128, dtype=torch.bfloat16)
            index = SimpleNamespace(n_heads=2, head_dim=16, project_rows=lambda z: (z[:, :32], z[:, -18:]))
            weights = torch.randn(tp, 8, 128, dtype=x.dtype)
            group, main, side = mock.Mock(rank_in_group=1), mock.Mock(), mock.Mock()
            order = []
            main.wait_event.side_effect = lambda event: order.append("wait")
            side.record_event.side_effect = lambda: order.append("ready")
            group.all_gather.side_effect = lambda b, d: order.append(b.numel()) or b.repeat(tp, 1)
            def quantize(z, buf):
                order.append("quantize")
                buf[:, :z.numel() * 33 // 32].fill_(127)
            with (mock.patch.object(spatial, "_quantize_into", quantize),
                  mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
                  mock.patch.object(torch.cuda, "current_stream", return_value=main),
                  mock.patch.object(torch.cuda, "stream", return_value=contextlib.nullcontext())):
                for method, aux, extra in ((spatial.gather_qkv, index, 100), (spatial.gather_gdp, weights, tp * 16)):
                    tokens = tp * len(x) - 1
                    order.clear()
                    act, got = method(x, tokens, aux, group, side, None)
                    self.assertEqual(order, ["ready", "quantize", x.numel(), "wait", len(x) * (4 + extra)])
                    self.assertEqual(act.data.shape, (tokens, 128))
                    self.assertTrue(act.scale.eq(127).all())
                    if method is spatial.gather_qkv:
                        for a, b in zip(got, index.project_rows(x), strict=True):
                            self.assertTrue(spatial._same_bits(a, b.repeat(tp, 1)[:tokens]))
                    else:
                        self.assertTrue(spatial._same_bits(got, (x @ weights[1].T).repeat(tp, 1)[:tokens]))
                with self.assertRaisesRegex(ValueError, "BF16"):
                    spatial.gather_qkv(x.float(), tokens, index, group, side, None)
                index.project_rows = mock.Mock(side_effect=RuntimeError("failed"))
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    spatial.gather_qkv(x, tokens, index, group, side, None)
                main.wait_stream.assert_called_once_with(side)

    def test_gdp_packet_keeps_bf16_logits_and_has_a_unanimous_startup_gate(self):
        from ml5_spark import spatial
        from types import SimpleNamespace

        def quantize(x, values, scales, mma):
            values.copy_(x.unsqueeze(-1))
            scales.fill_(127)

        class Linear:
            def __init__(self, weight):
                self.weight = weight

            def __call__(self, x):
                return x @ self.weight.T, None

        def gate(x):
            if isinstance(x, sp_residual.QuantizedActivation):
                x = x.data
            return x.to(torch.float8_e4m3fn).bfloat16(), None

        provider = SimpleNamespace(quantize_mxfp8_rows_cute=quantize)
        self.enterContext(mock.patch.dict(sys.modules, {"b12x._lib.quant.mxfp8_rows": provider}))
        for tp, outputs in ((3, 56), (4, 40)):
            tokens, k = 2051, 128
            x = torch.randn(tokens, k, dtype=torch.bfloat16)
            x[:, 0] = torch.arange(tokens).bfloat16()
            blocks = torch.nn.functional.pad(x, (0, 0, 0, -tokens % tp)).chunk(tp)
            shards = torch.zeros(tp, outputs, k, dtype=torch.bfloat16)
            for i, w in enumerate(shards):
                w[:, 0] = i + 1
                w[:, 7] = torch.arange(outputs)
            with mock.patch.object(torch, "mm", wraps=torch.mm) as mm:
                packets = [spatial._gdp_packet(b, shards) for b in blocks]
                self.assertEqual(len(mm.call_args_list), tp**2)
                for call in mm.call_args_list:
                    self.assertEqual(call.args[0].shape, (len(blocks[0]), k))
                    self.assertEqual(call.args[1].shape, (k, outputs))
                    self.assertNotIn("out", call.kwargs)  # Keep native output alignment even at odd M.
            for rank in range(tp):
                group = SimpleNamespace(rank_in_group=rank, world_size=tp, cpu_group=object(),
                                        all_gather=mock.Mock(return_value=shards[:, None]))
                layer = SimpleNamespace(_ml5_gdp_candidate=True, w_decay_beta=Linear(shards[rank]), wqkv_gate=gate)
                model = SimpleNamespace(modules=lambda: [layer])
                with mock.patch.object(torch.distributed, "all_reduce") as vote:
                    spatial.prepare_gdp(model, group)
                    self.assertIsNotNone(layer._ml5_gdp_gather)
                    self.assertEqual(vote.call_args.kwargs, dict(op=torch.distributed.ReduceOp.MIN, group=group.cpu_group))
                if rank == 0:
                    layers = [SimpleNamespace(_ml5_gdp_candidate=True, w_decay_beta=Linear(shards[rank]), wqkv_gate=gate)
                              for _ in range(40)]
                    with (mock.patch.object(group, "all_gather", return_value=shards[:, None].expand(-1, 40, -1, -1)),
                          mock.patch.object(torch.distributed, "all_reduce")):
                        spatial.prepare_gdp(SimpleNamespace(modules=lambda: layers), group)
                    self.assertEqual(sum(m._ml5_gdp_gather is not None for m in layers), 40)
                with mock.patch.object(group, "all_gather", return_value=torch.cat(packets)) as wire:
                    act, got = spatial.gather_gdp(blocks[rank], tokens, *layer._ml5_gdp_gather)
                    wire.assert_called_once()
                    payload, dim = wire.call_args.args
                    self.assertEqual((payload.numel(), dim), (len(blocks[0]) * (132 + 2 * outputs * tp), 0))
                    self.assertTrue(torch.equal(payload, packets[rank]))
                self.assertTrue(torch.equal(got.view(torch.int16), (x @ shards[rank].T).view(torch.int16)))
                self.assertTrue(torch.equal(act.data.view(torch.uint8), x.to(torch.float8_e4m3fn).view(torch.uint8)))
                def veto(flags, **kw):
                    if flags.numel() == 1:
                        flags.zero_()
                with mock.patch.object(torch.distributed, "all_reduce", side_effect=veto):
                    spatial.prepare_gdp(model, group)
                    self.assertIsNone(layer._ml5_gdp_gather)
                bad = shards.clone()
                bad[rank, 0, 0].view(torch.int16).bitwise_xor_(1)
                with (mock.patch.object(group, "all_gather", return_value=bad[:, None]),
                      mock.patch.object(torch.distributed, "all_reduce")):
                    spatial.prepare_gdp(model, group)
                    self.assertIsNone(layer._ml5_gdp_gather)
                with (mock.patch.object(torch.distributed, "all_reduce", side_effect=lambda flags, **kw: flags.zero_()),
                      mock.patch.object(group, "all_gather", side_effect=AssertionError("inconsistent ranks"))):
                    spatial.prepare_gdp(model, group)
                    self.assertIsNone(layer._ml5_gdp_gather)
                layer.wqkv_gate = lambda inp: (gate(inp)[0] if isinstance(inp, torch.Tensor) else gate(inp)[0] + 1, None)
                with mock.patch.object(torch.distributed, "all_reduce"):
                    spatial.prepare_gdp(model, group)
                    self.assertIsNone(layer._ml5_gdp_gather)

    def test_where_it_is_off(self):
        def split(count: int = 3, fewest: str = "2048", layers_sum: bool = False, **settings) -> bool:
            with tempfile.TemporaryDirectory() as directory:
                config = spark.engine_config(whole.SMALL, count, Path(directory), enforce_eager=True, enable_prefix_caching=True, **settings)
            with (
                mock.patch.dict(os.environ, VLLM_ML5_SP_RESIDUAL=fewest), mock.patch.object(model, "PREFETCH_ENABLED", not layers_sum),
                mock.patch.object(torch.cuda, "Stream", mock.MagicMock()), mock.patch.object(torch.cuda, "Event", mock.MagicMock()),
            ):  # fmt: skip
                trunk = spark.build(config, spark.Group(count), 0, device="meta").language_model.model
            applies = trunk.sp_residual is not None and trunk.sp_residual.applies
            return bool(applies) and [applies(tokens) for tokens in (1, 2030, 2047, 2048, 16384)] == [False] * 3 + [True] * 2

        self.assertTrue(split(3) and split(4))
        self.assertFalse(split(2) or split(1) or split(fewest="0") or split(layers_sum=True))
        self.assertFalse(split(enable_dbo=True, dbo_schedule="all-reduce-overlap"))


if __name__ == "__main__":
    unittest.main()
