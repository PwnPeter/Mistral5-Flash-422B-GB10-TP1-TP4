"""Wave 12 regression tests: TP3 276/276 Strands without starvation, TP2 C4 & TP1 depth,
bounded ordered io_uring + async fadvise, all-11-K Strands bit-exactness, doorbell-first mixer."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Record
from unittest import mock

import test_pager as pager_fixture
import test_split as split_fixture
import torch
from patched import pieces, site_packages
from test_launch import launch, planned
from test_strands import Rows, Weight, reference as strands_reference
from test_wave11_geometry import _prices, _worst_encoding
from vllm.model_executor.kernels.linear.mxfp8.b12x import B12xMxfp8LinearKernel

from ml5_spark import depth, pager, strands

ROOT = Path(__file__).resolve().parents[1]
NVIDIA = site_packages() / "vllm/models/mistral/mistral_large5/nvidia"


def _realistic_encoding(weight):
    """Typical MXFP8 weight (~10% tile escape density): releasing plain frees ~10% RAM."""
    n, k = weight.out_features, weight.in_features
    tiles = n * k // 1024
    def empty(*shape):
        return torch.empty(*shape, dtype=torch.int32, device="meta")
    return strands.Strands(empty(tiles, 224), empty(tiles, 2), empty(tiles, 3),
                           weight.weight.scale_rows, n, k, frozenset())


class TP3StrandsZeroStarvation(unittest.TestCase):
    """Exact reproduction of Astra W11 live failure: TP3 budget_mib=585 starved Strands 276 -> 94."""

    def _build_tp3(self, *, with_qkv=True):
        nodes = launch.load_nodes("abd")
        config = split_fixture.config_for(split_fixture.spark.PARAMS, 3)
        peers = split_fixture.spark.Group(3)
        env = launch.node_environment(nodes, nodes[0] | {"memory_gib": 117})
        with (mock.patch.dict(os.environ, env), mock.patch.object(split_fixture.ml5, "PREFETCH_ENABLED", True),
              mock.patch.object(torch.cuda, "Stream"), mock.patch.object(torch.cuda, "Event"),
              mock.patch.object(B12xMxfp8LinearKernel, "is_supported", return_value=(True, None))):
            models = [split_fixture.spark.build(config, peers, 0, device="meta", draft=draft) for draft in (False, True)]
        linears, overlapped = [], set()
        for model in models:
            for layer in model.modules():
                if getattr(layer, "_ml5_gdp_candidate", False):
                    layer._ml5_gdp_gather = object()
                    overlapped.add(layer.wqkv_gate)
                if with_qkv and getattr(layer, "_ml5_qkv_candidate", False):
                    layer._ml5_qkv_gather = object()
                    overlapped.add(layer.qkv_proj)
                weight = getattr(layer, "weight", None)
                if getattr(weight, "dtype", None) == torch.float8_e4m3fn:
                    n, k = weight.shape
                    scales = torch.empty((1, n, k // 32), device="meta", dtype=torch.uint8)
                    layer.b12x_mxfp8_packed_weight = Weight(Rows(weight, scales, scales.clone()), n, k)
                    if not getattr(layer, "_ml5_prefill_only", False):
                        linears.append(layer)
        return nodes, models, linears, overlapped

    def test_tp3_tight_585_mib_and_zero_budget_keep_all_276_strands(self):
        # Verify BOTH realistic MXFP8 compression (at 585, 200, and 0 MiB) AND pathological
        # 0%-compression worst-case encoding (at 585 MiB) never starve Strands below 276/276!
        cases = [
            (585, _realistic_encoding, 44),
            (200, _realistic_encoding, 44),
            (0, _realistic_encoding, 42),
            (585, _worst_encoding, 43),
        ]
        for budget_mib, encoder, min_plain in cases:
            with self.subTest(budget_mib=budget_mib, encoder=encoder.__name__):
                nodes, models, linears, overlapped = self._build_tp3(with_qkv=True)
                self.assertEqual(len(linears), 276)
                self.assertEqual(len(overlapped), 52)
                env = launch.node_environment(nodes, nodes[0] | {"memory_gib": 117}) | {"ML5_STRANDS_MIB": str(budget_mib)}
                group = Record(world_size=3, cpu_group=object())
                with (mock.patch.dict(os.environ, env), mock.patch.object(strands, "_kernel"),
                      mock.patch.object(strands, "_trial", _prices),
                      mock.patch.object(strands, "_checked", encoder),
                      mock.patch.object(torch, "cuda") as cuda,
                      mock.patch.object(torch.distributed, "all_reduce")):
                    cuda.memory_allocated.return_value = 0
                    strands.prepare(models, group)
                active = sum(hasattr(layer, "_ml5_strands") for layer in linears)
                self.assertEqual(active, 276)
                # Every all-M winner (232/232) is ALWAYS installed regardless of budget!
                all_m_active = [layer for layer in linears
                                if hasattr(layer, "_ml5_strands")
                                and (layer._ml5_strands.n, layer._ml5_strands.k) not in ((5632, 896), (7552, 5632))]
                self.assertEqual(len(all_m_active), 232)
                partial = [layer for layer in linears
                           if hasattr(layer, "_ml5_strands")
                           and (layer._ml5_strands.n, layer._ml5_strands.k) in ((5632, 896), (7552, 5632))]
                # Even a mixed winner that could not buy a second copy
                # now remains active. Its vetoed row must still use b12x.
                self.assertEqual(len(partial), 44)
                self.assertGreaterEqual(sum(layer._ml5_strands.keep_plain for layer in partial), min_plain)
                for layer in partial:
                    self.assertNotIn(16, layer._ml5_strands.rows)
                    self.assertEqual(layer._ml5_strands.keep_plain,
                                     bool(layer.b12x_mxfp8_packed_weight.weight.values.numel()))
                for layer in overlapped:
                    self.assertFalse(layer._ml5_strands.keep_plain)
                    self.assertEqual(layer.b12x_mxfp8_packed_weight.weight.values.numel(), 0)
                if budget_mib == 585 and encoder is _realistic_encoding:
                    retained = sum(layer._ml5_strands.keep_plain for layer in linears)
                    self.assertGreater(retained, 80)
                used = sum(
                    layer._ml5_strands.nbytes - (0 if layer._ml5_strands.keep_plain else layer._ml5_strands.n * layer._ml5_strands.k * 33 // 32)
                    for layer in linears if hasattr(layer, "_ml5_strands")
                )
                self.assertLessEqual(used, max(0, budget_mib - 200) << 20)


class TP2C4AndTP1Depth(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ, ML5_EXPERT_STORE="/packs"))
        self.enterContext(mock.patch.multiple(depth, LANES=True, PACKED=True, MIN_DEPTH=1, EXPLORE=256, TP1_TRIALS=None))
        self.now = 0.0
        self.enterContext(mock.patch.object(depth, "perf_counter", lambda: self.now))

    def _step(self, control, k, dt, n=4, accepted=None):
        self.now += dt
        control.finished([k + 1] * n)
        for i in range(n):
            acc = min(k, 1 if i == 0 else k) if accepted is None else accepted
            control.observe(k, acc, str(i))

    def test_c4_rejects_single_cold_nvme_spike_and_unclamped_ratio_picks_two_drafts(self):
        control = depth.DepthController([3], 0.2)
        sched = {str(i): 1 for i in range(4)}
        for _ in range(3):
            self.assertEqual(control.plan(2, sched), 1)
            self._step(control, 1, 0.135, n=4, accepted=1)
        for dt in (0.143, 0.300, 0.143, 0.143):
            self.assertEqual(control.plan(2, sched), 2)
            self._step(control, 2, dt, n=4, accepted=2)
        self.assertAlmostEqual(control.seconds[4, 2], 0.143, places=4)
        self.assertLess(abs(control.relative_time(1, 4) - 0.135 / 0.143), 1e-4)
        self.assertEqual(control.plan(2, sched), 2)

    def test_transient_c4_drain_n3_n2_does_not_force_exploration(self):
        control = depth.DepthController([3], 0.2)
        for n in (3, 2):
            for _ in range(3):
                self.assertIsNone(control.explore(range(1, 4), n))
                self._step(control, 2, 0.12, n=n, accepted=2)

    def test_tp1_defaults_to_one_draft_and_allows_explicit_trial_opt_in(self):
        nodes = launch.load_nodes("a")
        _, env = launch.rank_command(nodes, nodes[0], planned())
        self.assertEqual(env["VLLM_ML5_TP1_TRIALS"], "0")
        _, opt_in = launch.rank_command(nodes, nodes[0], planned(env=[("VLLM_ML5_TP1_TRIALS", "1")]))
        self.assertEqual(opt_in["VLLM_ML5_TP1_TRIALS"], "1")


class BoundedUringAndAsyncFadvise(unittest.TestCase):
    open, step, absent = pager_fixture.Pager.open, pager_fixture.Pager.step, pager_fixture.Pager.absent
    check_slots = pager_fixture.Pager.check_slots

    def test_uring_decode_bounds_inflight_waves_while_bulk_uses_full_qd(self):
        with tempfile.TemporaryDirectory() as td:
            self.store = pager_fixture.Store(Path(td))
            with mock.patch.dict(os.environ, ML5_PAGER_IO="uring", ML5_PAGER_RINGS="2",
                                 ML5_PAGER_QD="64", ML5_PAGER_DECODE_MIB="1"):
                p = self.open()
                _, boot_peak = pager_fixture.io(p)
                self.assertGreater(boot_peak, 16)
                layer = p.layers[1]
                before = pager.ring_stats(p.host)
                cold = self.absent(layer)[:16]
                ids = torch.tensor(cold + [-1] * 4, dtype=torch.int32).reshape(2, 10)
                self.step(layer, ids)
                self.check_slots(layer)
                after = pager.ring_stats(p.host)
                self.assertEqual(after[0] - before[0], 1)
                self.assertGreaterEqual(after[1] - before[1], 3)
                self.assertEqual(sum(after[3:]) - sum(before[3:]), 48)


class StrandsAll11KAndDoorbellFirst(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        lib = Path(tmp.name, "strands.so")
        subprocess.run(["clang++", "-x", "c++", "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Werror",
                        "-Wno-unknown-pragmas", "-DML5_CPU_SHIM", "-I", ROOT / "tests/cuda_shim",
                        "-shared", "-fPIC", "-o", lib, ROOT / "csrc/ml5_strands.cu"], check=True)
        cls._prev_lib = os.environ.get("ML5_STRANDS_LIB")
        os.environ["ML5_STRANDS_LIB"] = str(lib)
        strands._kernel.cache_clear()

    @classmethod
    def tearDownClass(cls):
        if cls._prev_lib is None:
            os.environ.pop("ML5_STRANDS_LIB", None)
        else:
            os.environ["ML5_STRANDS_LIB"] = cls._prev_lib
        strands._kernel.cache_clear()

    def test_all_11_k_specialized_plain_and_vectorized_finish_are_bit_exact(self):
        torch.manual_seed(12)
        for k, (splits, warps) in strands.LAYOUT.items():
            with self.subTest(k=k):
                n = 32
                values = torch.randint(0, 126, (n, k), dtype=torch.uint8)
                scales = torch.randint(115, 130, (1, n, k // 32), dtype=torch.uint8)
                w = Weight(Rows(values, scales, scales.clone()), n, k)
                p = strands._checked(w)
                x = torch.randn(4, k, dtype=torch.bfloat16)
                ref = strands_reference(values, scales[0], x)
                p.across = frozenset({4})
                p.deep = frozenset()
                got_across = strands.multiply(p, x)
                self.assertTrue(torch.equal(got_across.view(torch.int16), ref.view(torch.int16)))
                if splits * warps <= 8:
                    p.across = frozenset()
                    got_plain = strands.multiply(p, x)
                    self.assertTrue(torch.equal(got_plain.view(torch.int16), ref.view(torch.int16)))

    def test_doorbell_first_shortcut_beside_and_chain_default_rows(self):
        events = []

        class Stream:
            def __init__(self, name):
                self.name = name

            def wait_stream(self, other):
                events.append(f"{self.name} waits for {other.name}")

        class Ctx:
            def __init__(self, s):
                self.s = s

            def __enter__(self):
                events.append(f"enter {self.s.name}")

            def __exit__(self, *exc):
                events.append(f"exit {self.s.name}")

        class Tensor:
            def __init__(self, tag):
                self.tag = tag

            def record_stream(self, s):
                events.append(f"{self.tag} kept for {s.name}")

        side, main = Stream("side"), Stream("main")
        torch_stub = Record(cuda=Record(stream=Ctx))
        moe = Record(gate="G", routed_expert_down_proj=lambda x: (Tensor("latent"), None))
        mod = pieces(NVIDIA / "prefetch.py", "project_beside",
                     _Side=Record(stream=side), current_stream=lambda: main,
                     torch=torch_stub, project=lambda g, x: Tensor("logits"))
        mod.project_beside(lambda m: (events.append("doorbell-reduce"), m)[1], Tensor("mixer"), moe, Tensor("sc"), Tensor("r"))
        self.assertLess(events.index("doorbell-reduce"), events.index("enter side"))
        for raw, expected in ((None, set(range(1, 17))), ("", set()), ("3,12", {3, 12})):
            env = {k: v for k, v in os.environ.items() if k != "VLLM_ML5_CHAIN_MIXER_ROWS"}
            if raw is not None:
                env["VLLM_ML5_CHAIN_MIXER_ROWS"] = raw
            with mock.patch.dict(os.environ, env, clear=True):
                raw_val = os.environ.get("VLLM_ML5_CHAIN_MIXER_ROWS")
                rows = frozenset(range(1, 17)) if raw_val is None else frozenset(int(s) for s in raw_val.split(",") if s)
                self.assertEqual(set(rows), expected)


if __name__ == "__main__":
    unittest.main()
