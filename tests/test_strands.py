"""Run the image's Strands kernels with host threads, including b12x's reduction order."""
import os
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import weakref

import torch
from patched import pieces, site_packages

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/sparknet")]
from ml5_spark import strands
from image_check import SHAPES


@dataclass(frozen=True)
class Rows:
    values: torch.Tensor
    scale_rows: torch.Tensor
    scale_mma: torch.Tensor


@dataclass(frozen=True)
class Weight:
    weight: Rows
    out_features: int
    in_features: int

    @property
    def padded_in_features(self):
        return self.in_features


def reference(values, scales, x):
    """The uncompressed K128 / K64 b12x thread layout with the shim's FP32 dot semantics."""
    n, k = values.shape
    splits, warps = strands.LAYOUT[k]
    columns = k // (warps * splits)
    w = values.view(torch.float8_e4m3fn).double() * (2.0 ** (scales.double() - 127)).repeat_interleave(32, 1)
    result = []
    for split in range(splits):
        work = []
        for warp in range(warps):
            start = (split * warps + warp) * columns
            acc = torch.zeros(len(x), n)
            for at in range(start, start + columns, 128):
                span = min(128, start + columns - at)
                for i in range(0, span // 4, 4):
                    idx = at + i + torch.arange(4)[:, None] * (span // 4) + torch.arange(4)
                    idx = idx.flatten()
                    acc = (acc + x[:, idx].double() @ w[:, idx].T).float()
            work.append(acc)
        if len(x) <= 8 and warps % 2 == 0:
            work = [a + b for a, b in zip(work[:warps // 2], work[warps // 2:])]
        result.append(sum(work))
    return sum(result).bfloat16()


class StrandsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        lib = Path(tmp.name, "strands.so")
        subprocess.run(["clang++", "-x", "c++", "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Werror",
                        "-Wno-unknown-pragmas", "-DML5_CPU_SHIM", "-I", ROOT / "tests/cuda_shim",
                        "-shared", "-fPIC", "-o", lib, ROOT / "csrc/ml5_strands.cu"], check=True)
        os.environ["ML5_STRANDS_LIB"] = str(lib)

    def test_strands_fp32_reference_and_halfway_rounding(self):
        from fused import check_strands_fp32
        check_strands_fp32(self, "cpu")

    def test_deep_winner_can_release_the_whole_matrix(self):
        n, k = 16, 5632
        w = torch.full((n, k), 64, dtype=torch.uint8)
        scales = torch.full((1, n, k // 32), 120, dtype=torch.uint8)
        layer = SimpleNamespace(b12x_mxfp8_packed_weight=Weight(Rows(w, scales, scales.clone()), n, k))
        self.assertEqual(strands._modes(k), ["CTA", "split", "deep"])
        self.assertEqual({size for size in strands.LAYOUT if "deep" in strands._modes(size)},
                         {640, 896, 1792, 2432, 2816, 3840, 5632, 7552})
        times = torch.tensor([[10., 9., 10., 8.], [10., 11., 9., 10.]] * 8)
        with mock.patch.object(strands, "_trial", return_value=times):
            count, saved = strands._calibrate([layer], n, k, SimpleNamespace(world_size=1), 0)
        self.assertEqual(count, 1)
        self.assertGreater(saved, 0)
        self.assertEqual(layer._ml5_strands.deep, set(range(1, 17, 2)))
        self.assertEqual(layer._ml5_strands.across, set(range(2, 17, 2)))
        self.assertFalse(layer.b12x_mxfp8_packed_weight.weight.values.numel())

    def test_zero_cap_releases_first_then_buys_the_faster_mixed_mask(self):
        k, layers = 384, []
        for n in (16, 32, 320):
            raw = torch.full((n, k), 64, dtype=torch.uint8)
            scales = torch.full((1, n, k // 32), 120, dtype=torch.uint8)
            layers.append(SimpleNamespace(b12x_mxfp8_packed_weight=Weight(Rows(raw, scales, scales.clone()), n, k)))

        def trial(weights, packed, modes):
            n = weights[0].out_features
            return torch.tensor([[10., 7. if n == 32 else 9.]] * 15 + [[10., 9. if n == 320 else 11.]])

        model = SimpleNamespace(modules=lambda: iter(layers))
        with mock.patch.object(strands, "_trial", trial), mock.patch.object(torch, "cuda") as cuda:
            cuda.memory_allocated.return_value = 0
            strands.prepare([model], SimpleNamespace(world_size=1))
        self.assertFalse(hasattr(layers[0], "_ml5_strands"))
        self.assertEqual(layers[1]._ml5_strands.rows, set(range(1, 16)))
        self.assertFalse(layers[2].b12x_mxfp8_packed_weight.weight.values.numel())
        self.assertLessEqual(sum(layer._ml5_strands.nbytes for layer in layers[1:]), 320 * k * 33 // 32)

    def test_tp3_preserves_first_200_mib_for_host_memory(self):
        raw = torch.full((16, 384), 64, dtype=torch.uint8)
        scales = torch.full((1, 16, 12), 120, dtype=torch.uint8)
        layer = SimpleNamespace(b12x_mxfp8_packed_weight=Weight(Rows(raw, scales, scales.clone()), 16, 384))
        model = SimpleNamespace(modules=lambda: iter([layer]))

        def mixed(layers, n, k, group, budget, pending):
            pending.append((0.2, n, k, None, [0] * 15 + [-1]))
            return 0, 205 << 20

        with (mock.patch.object(strands, "_calibrate", mixed),
              mock.patch.object(strands, "_commit", return_value=(0, 0)) as commit,
              mock.patch.object(torch.distributed, "all_reduce") as vote,
              mock.patch.object(torch, "cuda") as cuda):
            cuda.memory_allocated.return_value = 0
            strands.prepare([model], SimpleNamespace(world_size=3, cpu_group="host"))
            vote.assert_called_once_with(torch.tensor(5 << 20), op=torch.distributed.ReduceOp.MIN, group="host")
            self.assertEqual(commit.call_args.args[4], 5 << 20)

    def test_prefill_scratch_is_scoped_to_the_call(self):
        path = site_packages() / "flashinfer/experimental/b12x/gemm/blockscaled/_preparation.py"
        def allocate(m, k, *, num_groups, device, initialize_scales):
            self.assertEqual((num_groups, device, initialize_scales), (1, "cpu", False))
            return torch.empty(m, k), torch.empty(1, m, k // 32), torch.empty(1, (m+127)//128)
        provider = SimpleNamespace(MXFP8_SCALE_ROW_TILE=128, empty_mxfp8_rows_bases=allocate,
                                   mxfp8_rows_from_bases=lambda a, b, c, *args, **kw: (a, b, c))
        query = SimpleNamespace(num_tokens=2048, padded_in_features=128, workspace_form="owned")
        state = SimpleNamespace(mxfp8_bases=None, query=query, device="cpu")
        with mock.patch.dict(sys.modules, {"b12x.gemm._shared.wo_mxfp8": provider}):
            for enabled in (False, True):
                api = pieces(path, "_keep_bases", "_PackedExecutionState._mxfp8_rows", "_owned_bytes",
                             _PREFILL_SCRATCH=enabled, _MXFP8_PREFILL_MIN_ROWS=2048, _workspace_bytes=lambda *a: 42,
                             _mxfp8_bases_nbytes=lambda q: q.num_tokens * 136, functional_mxfp8_quantization=lambda *a: True)
                for size in (1024, 2048):
                    query.num_tokens = size
                    keep = not enabled or size == 1024
                    self.assertEqual(api._owned_bytes(query, None), 42 + (size * 136 if keep else 0))
                    state.mxfp8_bases = allocate(size, 128, num_groups=1, device="cpu", initialize_scales=False) if keep else None
                    first = api._mxfp8_rows(state, size - 1)
                    next_call = api._mxfp8_rows(state, size - 1)
                    self.assertEqual([tuple(t.shape) for t in first], [(size-1, 128), (1, size-1, 4), (1, size//128)])
                    for a, b in zip(first, next_call):
                        self.assertEqual(a.data_ptr() == b.data_ptr(), keep)

    def test_pinned_sm121_plan_for_every_shape_and_m(self):
        path = site_packages() / "flashinfer/experimental/b12x/gemm/blockscaled"
        core = pieces(path / "_mxfp8_tc_gemv.py", "mxfp8_tc_gemv_active_k", "effective_mxfp8_tc_gemv_warps")
        core.mxfp8_tc_gemv_workspace_bytes = None  # the production query has no workspace cap
        plan = pieces(path / "_tuning.py", "_tc_gemv_default_config", "_tc_gemv_activation_staging_bytes",
                      "mxfp8_a16_tc_gemv_splits", "_is_sm121_subwave_n32", BlockscaledConfig=SimpleNamespace, __package__="b12x.gemm.blockscaled",
                      _is_sm121_device=lambda dev: True)
        with mock.patch.dict(sys.modules, {"b12x.gemm.blockscaled._mxfp8_tc_gemv": core}):
            for n, k in SHAPES:
                for m in strands.ROWS:
                    q = SimpleNamespace(in_features=k, padded_in_features=k, out_features=n, num_tokens=m,
                                        source_activation="identity", workspace_nbytes=None)
                    dev = SimpleNamespace(sm_count=48, compute_capability=(12, 1))
                    cfg = plan._tc_gemv_default_config(q, dev)
                    self.assertEqual(cfg.tile_n, 16)
                    warps = core.effective_mxfp8_tc_gemv_warps(k, cfg.split_k, cfg.mma_warps)
                    self.assertEqual((cfg.split_k, warps), strands.LAYOUT[k], (n, k, m))

    def test_gathered_prefill_keeps_the_native_row_hint_and_sm121_plan(self):
        path = site_packages() / "flashinfer/experimental/b12x/gemm/blockscaled"
        tuning = pieces(path / "_tuning.py", "quantized_expected_m", MXFP8_PREFILL_MIN_ROWS=2048)
        lower = mock.Mock(return_value=object())

        def block_query(**kwargs):
            return SimpleNamespace(expected_m=None, **kwargs)

        planner = pieces(path / "_preparation.py", "_fixed_lowering", "_dense_lowering",
                         _lower_dense_with_hint=lower, quantized_expected_m=tuning.quantized_expected_m,
                         _MXFP8_PREFILL_MIN_ROWS=2048, BlockscaledConfig=SimpleNamespace, BlockscaledQuery=block_query)
        dev = SimpleNamespace(identity=SimpleNamespace(compute_capability=(12, 1)))
        for n in (1792, 2432, 2560, 3328, 5632, 7552, 7680, 10752):
            for m in (2048, 4096, 8192, 16384):
                q = SimpleNamespace(recipe="mxfp8", call_kind="packed", source_scale_form="compact",
                                    input_dtype="float8_e4m3fn", output_dtype="bfloat16", expected_m=None,
                                    in_features=5632, padded_in_features=5632, out_features=n, max_rows=m, codegen={})
                plan, use_block = planner._fixed_lowering(q, dev)
                self.assertFalse(use_block)
                self.assertIs(plan, lower.return_value)
                plain, config, device, hint = lower.call_args.args
                self.assertEqual((plain.num_tokens, plain.out_features, plain.padded_in_features, config.mode, device, hint),
                                 (m, n, 5632, "quantized", dev, m))

    def roundtrip(self, data):
        n, k = data.shape
        scales = torch.arange(n * k // 32).byte().reshape(n, -1)
        p = strands.pack(data.view(torch.float8_e4m3fn), scales)
        self.assertTrue(torch.equal(data, strands.unpack(p).view(torch.uint8)))
        self.assertTrue(torch.equal(scales, p.scales.permute(0, 4, 2, 1, 3).reshape_as(scales)))
        return p

    def test_all_bytes_and_mixed_escape_offsets(self):
        for k in strands.LAYOUT:
            data = torch.arange(64 * k).byte().reshape(64, k)
            self.roundtrip(data)
            data |= 64
            self.assertEqual(self.roundtrip(data).nbytes, data.nbytes * (904 + 32) // 1024)
            flip = torch.rand(data.shape, generator=torch.Generator().manual_seed(k)) < 0.015
            data[flip] ^= 64
            p = self.roundtrip(data)
            self.assertLess(p.nbytes, data.nbytes)
            self.assertGreater(p.planes.numel(), 32)

    def test_no_truncation_on_incompressible_data_or_bad_geometry(self):
        dense = torch.zeros(16, 128, dtype=torch.uint8)
        self.assertGreater(self.roundtrip(dense).nbytes, dense.nbytes)
        for t in (dense[:15], dense[:, :127], dense.float(), dense.T):
            with self.assertRaises(ValueError):
                strands.pack(t, dense[:, :4])

    def test_b12x_order_narrow_wide_odd_tail_and_parallel_split(self):
        for k in strands.LAYOUT:
            gen = torch.Generator().manual_seed(k)
            data = torch.randint(0, 256, (16, k), generator=gen, dtype=torch.uint8)
            data[data & 127 == 127] = 128
            scales = torch.randint(109, 123, (16, k // 32), generator=gen, dtype=torch.uint8)
            p = strands.pack(data, scales)
            for m in strands.ROWS:
                x = torch.randn(m, k, generator=gen, dtype=torch.bfloat16)
                expected = reference(data, scales, x)
                for mode in strands._modes(k):
                    p.across = frozenset([m]) if mode == "split" else frozenset()
                    p.deep = frozenset([m]) if mode == "deep" else frozenset()
                    got = strands.multiply(p, x)
                    self.assertTrue(torch.equal(got.view(torch.int16), expected.view(torch.int16)), (m, k, mode))

    def test_reclaim_and_restore_for_prefill_and_unaligned_calls(self):
        n, k = 16, 384
        values = torch.randint(64, 126, (n, k), dtype=torch.uint8).view(torch.float8_e4m3fn)
        original = values.view(torch.uint8).clone()
        scales = torch.full((1, n, k // 32), 120, dtype=torch.uint8)
        layer = SimpleNamespace(b12x_mxfp8_packed_weight=Weight(Rows(values, scales, scales.clone()), n, k))
        old = weakref.ref(values)
        del values
        group = SimpleNamespace(world_size=1)
        times = torch.tensor([[10., 9.]] * 16)
        with mock.patch.object(strands, "_trial", lambda *_: times):
            done, saved = strands._calibrate([layer], n, k, group, 0)
        self.assertEqual(done, 1)
        self.assertGreater(saved, 0)
        self.assertIsNone(old())
        packed = layer.b12x_mxfp8_packed_weight
        self.assertFalse(packed.weight.values.numel())
        self.assertIsNone(packed.weight.scale_rows)
        kernel = site_packages() / "vllm/model_executor/kernels/linear/mxfp8/b12x.py"
        def mm(x, weight, bias, expected_m):
            self.assertTrue(torch.equal(weight.weight.values.view(torch.uint8), original))
            self.assertIs(weight.weight.scale_mma, packed.weight.scale_mma)
            return x.new_zeros((expected_m, n))
        run = pieces(kernel, "_apply_b12x_mxfp8_packed_linear", torch=torch, QuantizedActivation=tuple,
                     _CUDNN_PREFILL_M=0, _import_b12x_mxfp8=lambda: SimpleNamespace(mm=mm))._apply_b12x_mxfp8_packed_linear
        for rows, off in ((33, 0), (4, 1)):
            x = torch.randn(rows * k + off, dtype=torch.bfloat16)[off:].view(rows, k)
            self.assertEqual(run(layer, x, None).shape, (rows, n))
            self.assertFalse(packed.weight.values.numel())
        x = torch.randn(4, k, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(run(layer, x, None), reference(original, scales[0], x)))

    def test_mixed_mask_under_pressure_restores_the_vetoed_row_exactly(self):
        n, k = 16, 384
        values = torch.randint(0, 256, (n, k), dtype=torch.uint8)
        values[0, :2] = torch.tensor([0, 128], dtype=torch.uint8)
        scales = torch.full((1, n, k // 32), 120, dtype=torch.uint8)
        w = Weight(Rows(values.view(torch.float8_e4m3fn), scales, scales.clone()), n, k)
        layer = SimpleNamespace(b12x_mxfp8_packed_weight=w, _ml5_keep_plain=False)
        times = torch.tensor([[10., 8.]] * 15 + [[10., 11.]])
        with mock.patch.object(strands, "_trial", return_value=times):
            done, _ = strands._calibrate([layer], n, k, SimpleNamespace(world_size=1), n * k // 128)
        self.assertEqual(done, 1)
        self.assertEqual(layer._ml5_strands.rows, set(range(1, 16)))
        packed = layer.b12x_mxfp8_packed_weight
        kernel = site_packages() / "vllm/model_executor/kernels/linear/mxfp8/b12x.py"

        def mm(x, weight, bias, expected_m):
            self.assertTrue(torch.equal(weight.weight.values.view(torch.uint8), values))
            self.assertIs(weight.weight.scale_mma, packed.weight.scale_mma)
            return x.new_ones((expected_m, n))

        run = pieces(kernel, "_apply_b12x_mxfp8_packed_linear", torch=torch, QuantizedActivation=tuple,
                     _CUDNN_PREFILL_M=0, _import_b12x_mxfp8=lambda: SimpleNamespace(mm=mm))._apply_b12x_mxfp8_packed_linear
        self.assertTrue(run(layer, torch.randn(16, k, dtype=torch.bfloat16), None).eq(1).all())
        self.assertFalse(packed.weight.values.numel())

    def test_overlap_restores_once_and_joins_even_on_failed_gather(self):
        n, k = 16, 896
        w = torch.full((n, k), 64, dtype=torch.uint8)
        scales = torch.full((1, n, k // 32), 120, dtype=torch.uint8)
        weight = Weight(Rows(w, scales, scales.clone()), n, k)
        p = strands._checked(weight)
        layer = SimpleNamespace(b12x_mxfp8_packed_weight=weight, _ml5_strands=p)
        with mock.patch.object(torch, "cuda") as cuda:
            main, side = cuda.current_stream.return_value, mock.Mock()
            cuda.is_current_stream_capturing.return_value = False
            with strands.unpacked_beside(layer, side):
                side.wait_stream.assert_not_called()
            strands._install(layer, p)
            with mock.patch.object(strands, "_launch", wraps=strands._launch) as kernel:
                with strands.unpacked_beside(layer, side):
                    side.wait_stream.assert_called_once_with(main)
                    kernel.assert_called_once()
                    main.wait_stream.assert_not_called()
                main.wait_stream.assert_called_once_with(side)
                ready = strands.restore(layer.b12x_mxfp8_packed_weight, p)
                self.assertTrue(torch.equal(ready.weight.values.view(torch.uint8), w))
                self.assertIsNone(p.prefetched)
                kernel.assert_called_once()
            with self.assertRaises(RuntimeError), strands.unpacked_beside(layer, side):
                raise RuntimeError("gather failed")
            self.assertEqual(main.wait_stream.call_count, 2)
            self.assertIsNone(p.prefetched)
            cuda.is_current_stream_capturing.return_value = True
            with strands.unpacked_beside(layer, side):
                self.assertEqual(side.wait_stream.call_count, 2)

    def test_reject_slow_corrupt_and_failed_peer(self):
        times = torch.tensor([[10., 8., 10.], [10., 11., 9.]], dtype=torch.float64)
        self.assertEqual(strands._choose(times), [0, 1])
        times[1, 2] = 9.8
        self.assertEqual(strands._choose(times), [0, 1])
        for bad in (0., -1., 9.81, 11., float("nan"), float("inf")):
            times[1, 2] = bad
            self.assertEqual(strands._choose(times), [0, -1])
        n, k = 16, 384
        values = torch.full((n, k), 64, dtype=torch.uint8)
        scales = torch.full((1, n, k // 32), 120, dtype=torch.uint8)
        w = Weight(Rows(values, scales, scales.clone()), n, k)
        layer = SimpleNamespace(b12x_mxfp8_packed_weight=w)
        with mock.patch.object(strands, "unpack", return_value=values ^ 1):
            with self.assertRaisesRegex(ValueError, "lost bits"):
                strands._checked(w)
        def slow_peer(t, op, group):
            if t.ndim == 0:
                self.assertEqual(op, torch.distributed.ReduceOp.MIN)
                t.clamp_max_(1)
                return
            self.assertEqual(op, torch.distributed.ReduceOp.MAX)
            self.assertAlmostEqual(t[0, 1].item(), .8)
            t[-1, 1] = 1.01  # One losing peer vetoes only M=16.

        with mock.patch.object(strands, "_trial", return_value=torch.tensor([[10., 8.]] * 16)), \
                mock.patch.object(torch.distributed, "all_reduce", slow_peer):
            group = SimpleNamespace(world_size=3, cpu_group=None)
            self.assertEqual(strands._calibrate([layer], n, k, group, 0), (0, 0))
            peer_full = SimpleNamespace(b12x_mxfp8_packed_weight=w)
            count, saved = strands._calibrate([layer, peer_full], n, k, group, 1 << 20)
            self.assertFalse(hasattr(peer_full, "_ml5_strands"))
        self.assertEqual((count, saved), (1, -layer._ml5_strands.nbytes))
        self.assertEqual(layer._ml5_strands.rows, set(range(1, 16)))
        self.assertIs(layer.b12x_mxfp8_packed_weight, w)


    def test_all_row_winner_pays_only_the_exact_escape_overhead(self):
        n, k = 16, 2432
        values = torch.zeros((n, k), dtype=torch.uint8)
        scales = torch.full((1, n, k // 32), 120, dtype=torch.uint8)
        w = Weight(Rows(values, scales, scales.clone()), n, k)
        cost = n * k // 1024 * 8  # Every lane escapes. Just the header is extra.
        layer = SimpleNamespace(b12x_mxfp8_packed_weight=w)
        group = SimpleNamespace(world_size=1)
        with mock.patch.object(strands, "_trial", return_value=torch.tensor([[10., 11., 11., 8.]] * 16)):
            self.assertEqual(strands._calibrate([layer], n, k, group, cost - 1), (0, 0))
            self.assertIs(layer.b12x_mxfp8_packed_weight, w)
            self.assertEqual(strands._calibrate([layer], n, k, group, cost), (1, -cost))
        installed = layer.b12x_mxfp8_packed_weight
        self.assertEqual(installed.weight.values.numel(), 0)
        self.assertIsNone(installed.weight.scale_rows)
        restored = strands.restore(installed, layer._ml5_strands)
        self.assertTrue(torch.equal(restored.weight.values.view(torch.uint8), values))
        self.assertIs(installed.weight.scale_mma, w.weight.scale_mma)

    def test_budget_is_shared_across_rotations(self):
        n, k = 16, 384
        values = torch.full((n, k), 64, dtype=torch.uint8)
        scales = torch.full((1, n, k // 32), 120, dtype=torch.uint8)
        w = Weight(Rows(values, scales, scales.clone()), n, k)
        size = strands._checked(w).nbytes
        layers = [SimpleNamespace(b12x_mxfp8_packed_weight=w) for _ in range(4)]
        times = torch.tensor([[10., 8.]] * 15 + [[10., 11.]])
        with (mock.patch.object(strands, "_trial", return_value=times),
              mock.patch.object(strands, "_sample_count", return_value=1)):
            self.assertEqual(strands._calibrate(layers, n, k, SimpleNamespace(world_size=1), 3 * size),
                             (3, -3 * size))
        self.assertEqual([hasattr(layer, "_ml5_strands") for layer in layers], [True] * 3 + [False])

    def test_partial_mask_uses_resident_native_values_and_prefetches_the_right_plane(self):
        n, k = 16, 2816
        values = torch.full((n, k), 64, dtype=torch.uint8)
        scales = torch.full((1, n, k // 32), 120, dtype=torch.uint8)
        w = Weight(Rows(values, scales, scales.clone()), n, k)
        layer = SimpleNamespace(b12x_mxfp8_packed_weight=w)
        times = torch.tensor([[10., 9., 10.], [10., 11., 9.]] * 4 + [[10., 10., 11.]] * 8)
        with mock.patch.object(strands, "_trial", return_value=times):
            strands._calibrate([layer], n, k, SimpleNamespace(world_size=1), 1 << 20)
        p = layer._ml5_strands
        self.assertEqual(p.rows, set(range(1, 9)))
        self.assertEqual(p.across, {2, 4, 6, 8})
        path = site_packages() / "vllm"
        prefetch = pieces(path / "models/mistral/mistral_large5/nvidia/prefetch.py", "_linear_weight")._linear_weight
        backend = mock.Mock()
        backend.mm.side_effect = lambda x, weight, **kw: x.new_zeros((len(x), n))
        run = pieces(path / "model_executor/kernels/linear/mxfp8/b12x.py", "_apply_b12x_mxfp8_packed_linear",
                     torch=torch, QuantizedActivation=tuple, _CUDNN_PREFILL_M=0,
                     _import_b12x_mxfp8=lambda: backend)._apply_b12x_mxfp8_packed_linear
        with mock.patch.object(strands, "unpack", side_effect=AssertionError("unexpected restore")):
            for rows in (3, 8, 9, 12, 16, 17):
                x = torch.ones(rows, k, dtype=torch.bfloat16)
                self.assertIs(prefetch(layer, rows), p.data if rows <= 8 else values)
                got = run(layer, x, None)
                if rows <= 8:
                    self.assertTrue(torch.equal(got, reference(values, scales[0], x)))
                    backend.mm.assert_not_called()
                else:
                    backend.mm.assert_called_once()
                    self.assertEqual(backend.mm.call_args.args[0].data_ptr(), x.data_ptr())
                    self.assertIs(backend.mm.call_args.args[1], w)
                    self.assertEqual(backend.mm.call_args.kwargs, dict(bias=None, expected_m=rows))
                    backend.reset_mock()

    def test_rotation_copies_both_paths_and_graph_results_are_from_replay(self):
        n, k = 16, 384
        values = torch.full((n, k), 64, dtype=torch.uint8)
        scales = torch.full((1, n, k // 32), 120, dtype=torch.uint8)
        w = Weight(Rows(values, scales, scales.clone()), n, k)
        p = strands._checked(w)
        with mock.patch.object(strands, "TRIAL_BYTES", n*k*2):
            native, coded = strands._rotation([w], [p])
            self.assertEqual(len({t.data.data_ptr() for t in coded}), 3)
            self.assertEqual(len({t.weight.values.data_ptr() for t in native}), 3)
            self.assertGreater(sum(t.data.nbytes for t in coded), strands.TRIAL_BYTES)

        dest = torch.zeros(1, dtype=torch.int16)
        graph, call = mock.Mock(), mock.Mock(return_value=[dest])
        graph.replay.side_effect = lambda: dest.add_(1)
        events = [mock.Mock() for _ in range(20)]
        for event, time in zip(events[::2], [0.2, 0.3, 1, 2, 0.1, 0.1, 4, 3, 0.22, 0.24]):
            event.elapsed_time.return_value = time
        with mock.patch.object(torch.cuda, "CUDAGraph", return_value=graph), mock.patch.object(torch.cuda, "Event", side_effect=events):
            first = strands._capture(call)
            other = mock.Mock()
            other.replay.side_effect = lambda: dest.mul_(2)
            elapsed = strands._time([first, None, (other, [dest])])
        self.assertEqual(elapsed, [220, float("inf"), 300])
        self.assertEqual((first[1][0].item(), call.call_count), (84, 2))
        graph.capture_begin.assert_called_once()
        graph.capture_end.assert_called_once()
        for event in events:
            event.record.assert_called_once()
        events[-1].synchronize.assert_called_once()

    def test_trial_reuses_only_retired_event_pairs_across_windows_and_row_counts(self):
        events = [mock.Mock() for _ in range(30)]
        for event in events:
            event.elapsed_time.return_value = .125
        pool = []
        graph = (mock.Mock(), [])
        with mock.patch.object(torch.cuda, "Event", side_effect=events) as new:
            self.assertEqual(strands._price([graph, None, graph], pool), [125., float("inf"), 125.])
            self.assertEqual(new.call_count, 20)
            self.assertEqual(events[19].synchronize.call_count, 3)
            self.assertEqual(strands._price([graph] * 3, pool), [125.] * 3)
            self.assertEqual(new.call_count, 30)
            self.assertEqual(events[29].synchronize.call_count, 3)
            self.assertEqual(events[0].record.call_count, 6)
            self.assertEqual(graph[0].replay.call_count, 75)

    def test_bad_product_rejects_one_mode_at_one_m(self):
        n, k = 16, 2816
        values = torch.full((n, k), 64, dtype=torch.uint8)
        scales = torch.full((1, n, k // 32), 120, dtype=torch.uint8)
        w = Weight(Rows(values, scales, scales.clone()), n, k)
        p = strands._checked(w)
        def multiply(coded, x):
            if len(x) == 14:
                raise RuntimeError("unsupported candidate")
            y = x.new_zeros(len(x), n)
            if len(x) == 12 and len(x) not in coded.across:
                y[-1, -1] = -0.0
            return y

        def replay(graphs, event_pool):
            return [10. if i == 0 else 9. if g else float("inf") for i, g in enumerate(graphs)]

        def native(x, weight, expected_m):
            if expected_m == 15:
                raise ValueError("unsupported reference")
            return x.new_zeros(expected_m, n)
        backend = SimpleNamespace(mm=native)
        with (mock.patch.dict(sys.modules, {"b12x.gemm": SimpleNamespace(mxfp8_linear=backend)}),
              mock.patch.object(strands, "TRIAL_BYTES", 1), mock.patch.object(strands, "_time", replay),
              mock.patch.object(strands, "_capture", lambda call: (None, call())),
              mock.patch.object(strands, "multiply", multiply), self.assertLogs(strands.logger, "WARNING")):
            times = strands._trial([w], [p], strands._modes(k))
        self.assertEqual(strands._choose(times), [0] * 11 + [1, 0, -1, -1, 0])

if __name__ == "__main__":
    unittest.main()
