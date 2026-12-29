"""Wave 11 host contracts and pager I/O. No GPU measurements are simulated here."""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass, field, make_dataclass
from pathlib import Path
from types import SimpleNamespace as Record
from unittest import mock

import test_pager as fixture
import torch
from cpu_pager import pager
from patched import pieces, site_packages
from test_launch import launch, option, planned

from ml5_spark import depth, sm121, strands, warmup

ROOT = Path(__file__).resolve().parents[1]
TRIANGLE = ROOT / "nodes-triangle3.example.json"
NVIDIA = site_packages() / "vllm/models/mistral/mistral_large5/nvidia"


class Deployment(unittest.TestCase):
    def test_triangle_and_every_open_chain(self):
        for chosen in (None, *launch.CHAINS):
            nodes = launch.load_triangle(TRIANGLE) if chosen is None else launch.load_nodes(chosen)
            self.assertEqual(launch.is_chain(nodes), chosen is not None)
            for node in nodes:
                command, env = launch.rank_command(nodes, node, planned())
                self.assertEqual(option(command, "--tensor-parallel-size"), "3")
                self.assertNotIn("--language-model-only", command)
                self.assertEqual(env["SPARKNET_ROCE_TOPOLOGY"], "direct" if chosen is None else "chain3")
                self.assertEqual("NET_SIRCL_TOPOLOGY" in env, chosen is not None)
                self.assertEqual(env.get("NCCL_NET") == "sircl", chosen is not None)
                self.assertEqual(int(env["ML5_STRANDS_MIB"]), 3072)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td, "missing-link.json")
            doc = json.loads(TRIANGLE.read_text())
            del doc["nodes"][2]["roce_peer_hcas"]["0"]
            path.write_text(json.dumps(doc))
            with self.assertRaises(SystemExit):
                launch.load_triangle(path)
        with self.assertRaises(SystemExit):
            launch.load_triangle(launch.NODES)

    def test_chain_mixer_requires_a_measured_bucket(self):
        for topology, rows in (("chain3", {3, 12}), ("ring4", set(range(1, 17))), ("direct", set(range(1, 17)))):
            module = pieces(NVIDIA / "prefetch.py", "mixer_overlap", "fuse_mixer",
                            _TOPOLOGY=topology, _CHAIN_ROWS={3, 12}, FUSE_MIXER=True, OVERLAP_SHORTCUT=True,
                            dbo_enabled=lambda: False, torch=torch, CUDAGraphMode=Record(PIECEWISE="split"),
                            get_forward_context=lambda: Record(cudagraph_runtime_mode="full"))
            self.assertEqual({m for m in range(18) if module.fuse_mixer(m)}, rows)
        rt = Record(topology="direct", world_size=3, rank=2, stripe_count=2, _blocks=16,
                    _slot_bytes=262144, _layout=Record(slots=2, flag_stride=128), _trace_base=0,
                    should_allreduce=lambda tensor: True)
        update = torch.empty(4, 5632, dtype=torch.bfloat16)
        self.assertTrue(sm121.can_fuse(Record(disabled=False, _runtime=rt), update))
        rt.stripe_count = 1
        self.assertFalse(sm121.can_fuse(Record(disabled=False, _runtime=rt), update))

    def test_image_selection_in_a_fresh_interpreter(self):
        code = """from ml5_spark import launch as l
print(l.IMAGE, l.NAME)"""
        for image, secondary, name, wanted in (
                ("ml5-first:a", "ml5-second:b", "ml5-test", "ml5-first:a ml5-test"),
                ("", "ml5-second:b", "", "ml5-second:b ml5-second"),
                ("  ", "ml5-second:b", "ml5-override", "ml5-second:b ml5-override"),
                ("", "", "ml5-standalone", "ml5-standalone:latest ml5-standalone"),
                ("localhost:5000/ml5-release@sha256:" + "a" * 64, "", "",
                 "localhost:5000/ml5-release@sha256:" + "a" * 64 + " ml5-release")):
            env = dict(os.environ, IMAGE=image, ML5_IMAGE=secondary, ML5_TEST_NAME=name)
            env["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(ROOT / "third_party/sparknet"),
                                                 env.get("PYTHONPATH", "")))
            self.assertEqual(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip(), wanted)

    def test_guardrails_and_headroom(self):
        for options in (["--language_model_only"], ["--quantization=awq"], ["--load-format", "dummy"],
                        ["--limit-mm-per-prompt", '{"image":0}'], ["--limit-mm-per-prompt.image.count=0"]):
            with self.assertRaises(SystemExit):
                launch.check_target(options)
        launch.check_target(["--limit-mm-per-prompt", '{"image":{"count":2}}'])
        for layout in ("abd", "abdc"):
            nodes = launch.load_nodes(layout)
            floor = 114 if layout == "abd" else 112
            for memory, kv, mib in ((floor + 1, 0, 1024), (floor + 3, 0, 3072),
                                    (floor + 4, 3, 1024), (120, 0, 5632)):
                opts = planned(kv_gib=launch.KV_GIB[len(layout)] + kv, env=[("ML5_STRANDS_MIB", "9999")])
                _, env = launch.rank_command(nodes, nodes[0] | {"memory_gib": memory}, opts)
                self.assertEqual(int(env["ML5_STRANDS_MIB"]), mib)
        for layout in ("a", "ab", "ca"):
            nodes = launch.load_nodes(layout)
            command, env = launch.rank_command(nodes, nodes[0], planned())
            self.assertEqual(env["ML5_PAGER_IO"], "pread")
            self.assertNotIn("--language-model-only", command)
            self.assertEqual(env.get("VLLM_ML5_TP1_TRIALS"), "0" if len(layout) == 1 else None)


class Calibration(unittest.TestCase):
    def test_three_local_windows_keep_the_strict_peer_veto(self):
        windows = [[100., 94., 100.], [50., 70., 49.5], [200., 192., 197.]]
        with mock.patch.object(strands, "_time", side_effect=windows):
            costs = strands._price([object()] * 3)
        self.assertEqual(costs, [100., 96., 99.])
        local = torch.tensor([costs], dtype=torch.float64)
        self.assertEqual(strands._choose(local), [0])
        peer = torch.tensor([[100., 98.0001, 98.0001]], dtype=torch.float64)
        self.assertEqual(strands._choose(torch.maximum(local, peer)), [-1])
        self.assertEqual(strands.MARGIN, .98)
        for bad in (math.inf, math.nan, 0., -1.):
            with mock.patch.object(strands, "_time", side_effect=[[1., .9], [1., bad], [1., .9]]):
                self.assertEqual(strands._price([1, 2]), [1., math.inf])
            with mock.patch.object(strands, "_time", side_effect=[[1., .9], [bad, .8], [1., .9]]):
                self.assertEqual(strands._price([1, 2]), [math.inf, math.inf])


class PagedDepth(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ, ML5_EXPERT_STORE="/packs"))
        self.enterContext(mock.patch.multiple(depth, LANES=True, MIN_DEPTH=1, EXPLORE=32, TP1_TRIALS=None))
        self.now = 0.
        self.enterContext(mock.patch.object(depth, "perf_counter", lambda: self.now))

    def step(self, control, k, cost, n=1, accepted=None):
        self.now += cost
        control.finished([k + 1] * n)
        for i in range(n):
            control.observe(k, k if accepted is None else accepted, str(i))

    def test_delayed_retirement_and_interruptions_do_not_shorten_a_trial(self):
        control = depth.DepthController([3], .2)
        for _ in range(3):
            self.step(control, 1, 1.)
        self.assertEqual(control.choose(3), 2)
        self.step(control, 1, 1.)  # in flight before the change
        for _ in range(2):
            self.assertEqual(control.choose(3), 2)
            self.step(control, 2, 1.1)
            control.finished([])  # mixed or prefill
        self.assertNotIn((1, 2), control.samples)
        for _ in range(3):
            self.assertEqual(control.choose(3), 2)
            self.step(control, 2, 1.1)
        self.assertEqual(control.samples[1, 2], 2)
        self.assertEqual(control.choose(3), 3)

    def test_probe_prices_are_local_to_concurrency_and_recover_after_a_stall(self):
        c = depth.DepthController([3], .2)
        for k, cost in ((1, 1.), (2, 1.03), (3, 2.)):
            for _ in range(3):
                self.assertEqual(c.plan(3, {"0": 1}), k)
                self.step(c, k, cost)
        self.assertEqual(c.plan(3, {"0": 1}), 2)
        self.assertEqual(c.plan(2, {str(i): 1 for i in range(4)}), 1)
        for cost in (1., 40., 1., 1., 1.):
            self.step(c, 2, cost)
        self.assertAlmostEqual(c.seconds[1, 2], 1.015)
        self.assertEqual(c.explore(range(1, 4)), None)
        for _ in range(32):
            self.step(c, 2, 1.)
        self.assertEqual(c.explore(range(1, 4)), 1)
        self.assertEqual(c.clocks.keys(), {1})

    def test_paged_prices_can_reject_costly_depth_and_choose_a_cheap_third(self):
        for costs, wanted in (((1., 1.9, 2.9), 1), ((1., 1.04, 1.08), 3)):
            c = depth.DepthController([3], .2)
            for _ in range(18):
                k = c.choose(3)
                self.step(c, k, costs[k - 1])
            self.assertEqual(c.choose(3), wanted)
            self.assertLessEqual(c.choose(2, 4), 2)

    def test_tp1_requires_sustained_two_draft_yield_before_a_third_trial(self):
        with mock.patch.object(depth, "TP1_TRIALS", "1"):
            for cost, wanted in ((1.05, 3), (2., 2)):
                c = depth.DepthController([3], .27)
                for _ in range(22):
                    k = c.choose(3)
                    if k == 3:
                        self.assertGreaterEqual(c.samples[1, 2], 8)
                    self.step(c, k, (1., 1.02, cost)[k - 1])
                self.assertEqual(c.choose(3), wanted)
                self.assertEqual(c.choose(1, 4), 1)
                self.assertNotIn((4, 3), c.samples)


class Traffic(unittest.TestCase):
    open, step, absent = fixture.Pager.open, fixture.Pager.step, fixture.Pager.absent
    check_slots = fixture.Pager.check_slots

    def test_prefill_starts_both_lanes_before_ranking_promotions(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.store = fixture.Store(Path(directory))
        lib = pager.library()
        with mock.patch.dict(os.environ, ML5_PAGER_IO="pread"):
            p = self.open(120, 144)
            layer = p.layers[0]
            cold = self.absent(layer)[:160]
            ids = torch.tensor(cold, dtype=torch.int32).reshape(-1, 10)
            events = []
            def trace(action, call):
                def wrapped(*args):
                    events.append(action)
                    return call(*args)
                return wrapped
            with (mock.patch.object(lib, "ml5_read_batch", side_effect=trace("read", lib.ml5_read_batch)),
                  mock.patch.object(lib, "ml5_plan", side_effect=trace("rank", lib.ml5_plan))):
                self.step(layer, ids)
            self.assertEqual(events, ["read", "read", "rank", "read"])

    def test_small_ring_bursts_fan_out_without_waiting_for_sq_overflow(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.store = fixture.Store(Path(directory))
        with mock.patch.dict(os.environ, ML5_PAGER_IO="uring", ML5_PAGER_RINGS="2", ML5_PAGER_QD="64"):
            p = self.open()
            layer = p.layers[1]
            self.assertEqual(fixture.io(p)[0], 128)
            self.assertEqual(layer.number, 4)
            before = pager.ring_stats(p.host)
            for n in (1, 2, 4, 7, 10):
                ids = self.absent(layer)[:n]
                self.step(layer, torch.tensor(ids + [-1] * (10 - n), dtype=torch.int32).reshape(1, 10))
                after = pager.ring_stats(p.host)
                self.assertEqual(after[0] - before[0], int(n > 2))
                self.assertEqual(len(after), 5)
                self.assertGreater(after[1], before[1])
                self.assertGreater(after[2], before[2])
                if n > 2:
                    self.assertEqual(sum(after[3:]) - sum(before[3:]), 3 * n)
                before = after
            self.assertTrue(all(x > 0 for x in before[3:]))


class Prefill(unittest.TestCase):
    def metadata(self):
        def gather(cache, table, workspace, **kwargs):
            return workspace

        def kernel(q, kv, indices, scale, sink, counts, out):
            # Consume only entries allowed by the same mask as the BF16 kernel.
            self.calls.append((indices, counts))
            valid = (indices[:, 0] >= 0) & (indices[:, 0] < len(kv))
            valid &= torch.arange(indices.shape[-1])[None, :] < counts[:, None]
            out.copy_((indices[:, 0] * valid).sum(1))

        self.calls = []
        self.remap = mock.Mock(side_effect=AssertionError("unexpected full top-k remap"))
        workspace = Record(get_simultaneous=lambda spec: (torch.empty(20, 1, 512),))
        api = pieces(NVIDIA / "sparse_mqa.py", "SparseMQAPrefillChunk", "SparseMQAPrefill",
                     "SparseMQAMetadata", "SparseMQAImpl.forward", AttentionMetadata=object,
                     dataclass=dataclass, field=field, torch=torch, cast=lambda t, x: x,
                     triton_sparse_mqa_fwd=kernel, triton_sparse_mqa_fp8_gather_bf16=gather,
                     triton_convert_req_index_to_global_index=self.remap,
                     flat_kv_row_view=lambda x, size: (x, size), current_workspace_manager=lambda: workspace)
        table = torch.tensor([[2], [1]], dtype=torch.int32)
        chunks = [api.SparseMQAPrefillChunk(slice(0, 3), slice(0, 1), table[:1], None, None, 3),
                  api.SparseMQAPrefillChunk(slice(3, 5), slice(1, 2), table[1:], None, None, 6)]
        metadata = api.SparseMQAMetadata(5, table, None, torch.tensor([0, 0, 0, 1, 1]),
                                        prefill=api.SparseMQAPrefill(None, None, chunks))
        impl = Record(prefill_kernel=kernel, dequantize_rows=gather, scale=1., dcp_world_size=1, workspace_spec=None)
        return api, impl, metadata

    def test_prefill_aliases_the_indexer_and_reuses_causal_bounds_across_layers(self):
        api, impl, metadata = self.metadata()
        topk = torch.tensor([[0, -1, -1], [1, 0, -1], [0, 2, 1], [4, 2, 1], [3, 5, 0]], dtype=torch.int32)
        self.assertIs(metadata.direct_prefill_indices(topk), topk)
        layer = Record(topk_indices_buffer=topk)
        for _ in range(2):
            out = api.forward(impl, layer, torch.zeros(5), None, None, torch.empty(3, 1, 8),
                              metadata, torch.empty(5))
            self.assertEqual(out.tolist(), [0., 1., 3., 7., 8.])
        for i, expected in enumerate(([1, 2, 3], [5, 6])):
            indices, counts = self.calls[i]
            self.assertEqual(indices.untyped_storage().data_ptr(), topk.untyped_storage().data_ptr())
            self.assertEqual(counts.tolist(), expected)
            self.assertIs(counts, self.calls[i + 2][1])
        self.remap.assert_not_called()

    def test_mixed_multi_request_incomplete_and_strided_batches_keep_the_mapping(self):
        _, _, meta = self.metadata()
        ids = torch.zeros(5, 4, dtype=torch.int32)
        self.assertIsNone(meta.direct_prefill_indices(ids[:, ::2]))
        self.assertIsNone(meta.direct_prefill_indices(ids.long()))
        self.assertIsNone(meta.direct_prefill_indices(ids[:-1]))
        meta.num_fp8_tokens = 1
        self.assertIsNone(meta.direct_prefill_indices(ids))
        meta.num_fp8_tokens = 0
        meta.prefill.chunks.pop()
        self.assertIsNone(meta.direct_prefill_indices(ids))
        meta.prefill.chunks[0].tokens = slice(5)
        meta.prefill.chunks[0].num_rows = 8
        meta.prefill.chunks[0].block_table = meta.block_table
        self.assertIsNone(meta.direct_prefill_indices(ids))
        meta.prefill = None
        self.assertIsNone(meta.direct_prefill_indices(ids))

    def test_declared_handles_match_the_pinned_runtime_for_odd_tails(self):
        path = site_packages() / "flashinfer/experimental/b12x/gemm/blockscaled"
        common = ["recipe", "in_features", "padded_in_features", "out_features"]
        plain = make_dataclass("BlockscaledQuery", common + ["num_tokens", ("expected_m", object, None)], frozen=True)
        fixed = make_dataclass("FixedBlockscaledQuery", common + ["call_kind", "max_rows", "expected_m",
                               "input_dtype", "output_dtype", "source_scale_form"], frozen=True)
        @dataclass
        class Plan:
            handle: int
            _device: object = None
            prepared: object = None

            def request(self, name, prepare_call):
                return self

        cache = {}
        preparation = pieces(path / "_preparation.py", "heuristic_plan", BlockscaledQuery=plain,
                             torch=torch, _HEURISTIC_PLANS=cache, plan=lambda q: Plan(len(cache)))
        tuning = Record(BlockscaledQuery=plain, FixedBlockscaledQuery=fixed)
        kernel = pieces(path / "_linear.py", "_fixed_plan", __package__="b12x.gemm.blockscaled")
        device = torch.device("meta")
        w = torch.empty(10752, 5632, device=device, dtype=torch.float8_e4m3fn)
        packed = Record(in_features=5632, padded_in_features=5632, out_features=10752, weight=Record(scale_mma=w))
        readers = [Record(b12x_mxfp8_packed_weight=packed, _input_quant_key=object()),
                   Record(b12x_mxfp8_packed_weight=packed, _ml5_sp_gather=True)]
        model = Record(modules=lambda: iter(readers))
        def prepare(requests):
            for req in requests:
                req.prepared = True
        session = Record(prepare=mock.Mock(side_effect=prepare))
        with (mock.patch.dict(sys.modules, {"b12x.gemm.blockscaled._preparation": preparation,
                                          "b12x.gemm.blockscaled._tuning": tuning,
                                          "b12x.preparation": Record(PreparedCall=object)}),
              mock.patch.object(warmup, "_linear_session", return_value=session)):
            warmup.prepare_mxfp8((model, model, None), 8192)
            warmup.prepare_mxfp8((model,), 8192)
            session.prepare.assert_called_once()
            self.assertEqual(len(cache), 14 * 2 + 3)
            for m in (1, 3, 16, 2048, 2051, 4096, 6500, 8192):
                x = torch.empty((m, 5632), dtype=torch.float8_e4m3fn, device=device)
                compact = torch.empty(m, 176, device=device, dtype=torch.uint8)
                for scale in ((compact, compact.flatten()) if m >= 2048 else (compact.flatten(),)):
                    plan = kernel._fixed_plan(0, x, w, "mxfp8", torch.bfloat16, scale, expected_m=m)
                    self.assertTrue(plan.prepared)
            self.assertEqual(len(cache), 31)


if __name__ == "__main__":
    unittest.main()
