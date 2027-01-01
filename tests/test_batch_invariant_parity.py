"""Flash decode versus serial AR, using the image's pinned planners and CPU kernel shims."""
import itertools
import math
import os
import runpy
import sys
import unittest
from contextlib import contextmanager
from dataclasses import dataclass, replace
from types import SimpleNamespace as NS
from unittest import mock

os.environ.update(VLLM_ML5_TRUNK="mxfp8", VLLM_ML5_GDP="mxfp8", VLLM_ML5_LATENT="mxfp8",
                  VLLM_ML5_GDP_FUSED_DECODE_PREP="1")

import runner  # Install the CUDA and Triton shims before vLLM imports.
import spark
import test_sm121
import test_strands
import torch
from ml5_spark import projections, strands
from patched import pieces, site_packages
from test_split import config_for
from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16
from vllm.model_executor.layers.fused_moe import b12x
from vllm.model_executor.layers.indexer_topk import SparseIndexerTopk
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.models.mistral.mistral_large5.nvidia import (
    gdp, gdp_decode_prep as prep, gdp_decode_triton as rec, moe, sparse_mqa_triton as sparse,
)
from vllm.v1.attention.backends.mla import indexer

B12X = site_packages() / "flashinfer/experimental/b12x"
GB10 = NS(compute_capability=(12, 1), sm_count=48)
BF16 = torch.bfloat16
ROWS = range(1, 9)


@contextmanager
def moe_policy():
    """Load the real default and heuristic without importing the CUDA compiler."""
    folder = B12X / "moe/fused_moe"
    clamp = "clamped_relu2"
    tiny = pieces(B12X / "moe/_shared/kernels/tiny_decode.py", "tiny_decode_max_tokens",
                  CLAMPED_RELU2=clamp, _TINY_DECODE_MAX_TOKENS=4,
                  _TINY_DECODE_SPARSE_CLAMPED_RELU2_MAX_TOKENS=8, _TINY_DECODE_SPARSE_MIN_EXPERTS=256)
    policy = pieces(
        folder / "_tuning.py", "MoeDecodeConfig", "_default_config", "_nvfp4_query",
        "_sm121_nvfp4_prefill_tile_m", "_sm121_w4a8_mx_default_config", "_sm121_clamped_relu2_default_config",
        "_sm121_w4a8_mx_packed_m32_default_config", "_csf_default_config", "_nvfp4_materialization_eligible",
        dataclass=dataclass, replace=replace, CLAMPED_RELU2=clamp,
        __name__=__name__, __package__="b12x.moe.fused_moe",
    )
    impl = pieces(
        folder / "_impl.py", "_heuristic_moe_decode_config", "_w4a8_mx_micro_preferred",
        "_w4a8_mx_micro_supported", "_tiny_decode_swiglu_supported", "_tiny_decode_supports",
        "_tiny_decode_enabled", "_select_dynamic_tile_mn", "_heuristic_dynamic_route_mode",
        "_dynamic_direct_routing_candidate", "_nvfp4_dynamic_direct_candidate", "_w4a8_dynamic_direct_candidate",
        "_dynamic_kernel_intermediate_size", "_nvfp4_uses_separate_w13_halves", "_is_w4a8_quant_mode",
        os=os, math=math, MoeDecodeConfig=policy.MoeDecodeConfig, CLAMPED_RELU2=clamp, SITU="situ",
        _MX_BYTE_CONTAINER_QUANT_MODES=(), _COMPACT_W4A8_MAX_TOKENS_SM121=64, _LEVEL_TILE_N=128,
        _W4A8_QUANT_MODES={"w4a8_mx"}, _normalize_quant_mode=str, _canonical_moe_policy_source_format=str,
        _dynamic_tile_mn_override=lambda: None, align_up=lambda x, n: (x + n - 1) // n * n,
    )
    impl._W4A8_PACKED_M32_MIN_TOKENS, impl._W4A8_PACKED_M32_MAX_TOKENS = 256, 2048
    with mock.patch.dict(sys.modules, {"b12x.moe.fused_moe._impl": impl, "b12x.moe._shared.kernels.tiny_decode": tiny}):
        yield policy._default_config


class Plans(unittest.TestCase):
    def test_routed_expert_plans(self):
        activation = b12x.MoEActivation.CLAMPED_RELU2_NO_MUL
        weights = NS(w1_fp4=torch.empty(0), num_experts=512, plan=object())
        layer = NS(_quant_mode="w4a8_mx", _plans={}, _swiglu_params=lambda _: (None, None, None),
                   moe_config=NS(activation_clamped_relu2_limit=16))

        def caps(m, act=activation, ordered=False):
            return b12x.B12xExperts._plan(layer, tokens=m, topk=10, activation=act, prepared=weights, fixed_order=ordered)

        with (moe_policy() as default, mock.patch.object(b12x, "_is_current_stream_capturing", return_value=False),
              mock.patch.object(b12x, "_require_b12x_fused_moe", return_value=NS(plan=lambda c: c, Caps=NS))):
            for m in (*ROWS, 12, 16):
                c = caps(m)
                self.assertIs(c.deterministic_output, True if m <= 8 else None)
                if m <= 8:
                    self.assertIs(caps(m, ordered=True), c)
                for intermediate, last_tiny in ((7168, 2), (3584, 2), (2432, 5), (1792, 8)):
                    q = NS(quant_mode=c.quant_mode, activation="clamped_relu2", io_dtype="bfloat16",
                           num_tokens=c.max_tokens, num_experts=512, hidden_size=1536, intermediate_size=intermediate,
                           top_k=c.num_topk, routed_rows=m * c.num_topk, source_format="fp4_e8m0_k32",
                           output_layout="token", deterministic_output=False, controls={}, shared_input_scales=False,
                           apply_router_weight_on_input=False, prequantized_input=False, split_fc1_scales=False,
                           collect_activation_amax=False, csf_inline_scales=False, swiglu_clamp_after_silu=False,
                           swiglu_alpha=None, swiglu_beta=None, relu2_clamp_scale=c.relu2_clamp_scale)
                    self.assertEqual(default(q, GB10).backend, "micro" if m <= last_tiny else "dynamic")
                    q.deterministic_output = c.deterministic_output
                    plan = default(q, GB10)
                    if m <= 8:
                        self.assertEqual((plan.backend, plan.route_planner),
                                         ("micro", "internal"), (m, intermediate))
                    else:
                        self.assertEqual((plan.backend, plan.dynamic_tile_m, plan.dynamic_route_mode, plan.route_planner),
                                         ("dynamic", 16, "grouped", "internal"), (m, intermediate))
            self.assertIsNone(caps(1, b12x.MoEActivation.SILU).deterministic_output)
            self.assertTrue(caps(512, ordered=True).deterministic_output)

    def test_warmup_and_workspace_use_same_order(self):
        activation = b12x.MoEActivation.CLAMPED_RELU2_NO_MUL
        weights = NS(w1_fp4=torch.empty(0), num_experts=512, hidden_size=1536, plan=object())
        cfg = NS(in_dtype=BF16, experts_per_token=10, activation_clamped_relu2_limit=16)
        layer = NS(_quant_mode="w4a8_mx", _plans={}, _swiglu_params=lambda _: (None, None, None), moe_config=cfg,
                   _apply_router_weight_on_input=False, _all_prepared=lambda m: (weights,))
        layer._plan = lambda **kw: b12x.B12xExperts._plan(layer, **kw)
        probes = {}

        def probe(**kw):
            probes[kw["num_tokens"]] = kw["deterministic_output"]
            return NS(implementation="dynamic", execution=kw["num_tokens"])

        def plan(caps):
            self.assertIs(caps.deterministic_output, probes[caps.max_tokens])
            size = caps.max_tokens * 1536 * (10 if caps.deterministic_output else 1)
            return NS(scratch_specs=lambda: [NS(shape=(2 * size,), dtype=torch.uint8)])

        api = NS(plan_execution=probe, plan=plan, Caps=NS)
        with (mock.patch.object(b12x, "_require_b12x_fused_moe", return_value=api),
              mock.patch.object(b12x, "_is_current_stream_capturing", return_value=False),
              mock.patch.object(b12x, "_run_b12x_moe_plan") as launch):
            module = NS(activation=activation, apply_router_weight_on_input=False)
            b12x.B12xExperts.warmup_launches(layer, module, token_counts=(*ROWS, 12), prepared=weights)
            self.assertEqual(probes, dict.fromkeys(ROWS, True) | {12: None})
            for call in launch.call_args_list:
                m = len(call.kwargs["hidden_states"])
                shapes = b12x.B12xExperts.workspace_shapes(layer, m, 1792, 1536, 10, 512, 512, None, activation)
                self.assertEqual(call.kwargs["scratch"].nbytes, shapes[1][0] * BF16.itemsize)

    def test_tiny_decode_reduction_fan_in(self):
        kernel = pieces(B12X / "moe/_shared/kernels/tiny_decode.py", "MoETinyDecodeKernelBackend.configure",
                        _FC1_KT_PER_TASK=4, _FC2_KT_PER_TASK=2)
        tiny_nd = NS(is_gated=False, compile_time_phase=1, deterministic_output=False, _max_tokens=lambda _: 8)
        tiny_det = NS(is_gated=False, compile_time_phase=1, deterministic_output=True, _max_tokens=lambda _: 8)
        for n, contributions in ((7168, 280), (3584, 140), (2432, 190), (1792, 70)):
            kernel.configure(tiny_nd, 1, 1536, n, 10, 512)
            self.assertEqual((tiny_nd._c["fc1_ktg"], 10 * tiny_nd._c["fc2_ktg"]), (3, contributions))
            kernel.configure(tiny_det, 1, 1536, n, 10, 512)
            self.assertEqual((tiny_det._c["fc1_ktg"], tiny_det._c["fc2_ktg"]), (1, 1))
        for dtype, high in ((torch.float32, 2**24), (BF16, 256)):
            a, b, c = torch.tensor([high, 1, -high], dtype=dtype)
            self.assertNotEqual(float((a + b) + c), float((a + c) + b))

    def test_mxfp8_target_and_mtp_shapes(self):
        folder = B12X / "gemm/blockscaled"
        core = pieces(folder / "_mxfp8_tc_gemv.py", "mxfp8_tc_gemv_active_k", "effective_mxfp8_tc_gemv_warps")
        core.mxfp8_tc_gemv_workspace_bytes = None  # No workspace cap.
        core.MXFP8_TC_GEMV_MAX_ROWS = 64
        planner = pieces(folder / "_tuning.py", "_default_config", "_tc_gemv_default_config",
                         "mxfp8_a16_tc_gemv_eligible", "_mxfp8_tc_gemv_large_k_excluded",
                         "_tc_gemv_activation_staging_bytes", "mxfp8_a16_tc_gemv_splits", "_is_sm121_subwave_n32",
                         _MXFP8_TC_GEMV_LARGE_K_MAX_M=20, BlockscaledConfig=NS, __package__="b12x.gemm.blockscaled",
                         _is_sm121_device=lambda dev: True)
        shapes = set()
        for tp in (1, 2, 3, 4):
            config, group = config_for(spark.PARAMS, tp), spark.Group(tp)
            for draft in (False, True):
                model = spark.build(config, group, 0, device="meta", draft=draft)
                shapes.update(tuple(w.shape) for w in model.parameters() if w.ndim == 2 and w.dtype == torch.float8_e4m3fn)
        self.assertLessEqual(set(test_strands.SHAPES) | {(11264, 5632), (22528, 5632), (5632, 4096)}, shapes)
        with mock.patch.dict(sys.modules, {"b12x.gemm.blockscaled._mxfp8_tc_gemv": core}):
            for n, k in sorted(shapes):
                for m in ROWS:
                    q = NS(in_features=k, padded_in_features=k, out_features=n, num_tokens=m, recipe="mxfp8",
                           source_contiguous=True, source_aligned=True, activation_mode="auto",
                           source_activation="identity", workspace_nbytes=None)
                    cfg = planner._default_config(q, GB10)
                    if m == 1:
                        single = cfg
                    self.assertEqual(cfg, single, (n, k, m))
                    self.assertEqual(cfg.tile_n, 16)
                    if (n, k) == (30720, 5632):
                        self.assertEqual(cfg.split_k, 1)
                    elif k in strands.LAYOUT:
                        warps = core.effective_mxfp8_tc_gemv_warps(k, cfg.split_k, cfg.mma_warps)
                        self.assertEqual((cfg.split_k, warps), strands.LAYOUT[k], (n, k, m))

    def test_tp1_gdp_keeps_native_single_split(self):
        w = NS(in_features=5632, padded_in_features=5632, out_features=30720)
        layer = NS(b12x_mxfp8_packed_weight=w)
        with mock.patch.object(strands, "_kernel", side_effect=AssertionError("incompatible split")):
            strands.prepare([NS(modules=lambda: [layer])], NS(world_size=1))

    def test_unpacked_router_and_decay_fallbacks(self):
        for n in (40, 56, 80, 160, 512):
            dtype = torch.float32 if n == 512 else BF16
            keys = ll_bf16.ll_bf16_gemm_kernel.get_warmup_keys(shapes=[(5632, n)], m_values=range(1, 10), output_dtype=dtype)
            self.assertEqual([(k.backend, k.M, k.bs, k.output_dtype) for k in keys[:-1]],
                             [("dotprod", m, 128, dtype) for m in ROWS])
            self.assertEqual(keys[-1].backend, "splitk")
        self.assertEqual(ll_bf16.ll_bf16_gemm_kernel.dispatch(M=6, K=4096, N=512).backend, "splitk")


def launch_cpu(kernel, grid):
    """Run each program like runner.Kernel, including Triton's two GDP heuristics."""
    def launch(*args, **kw):
        for key in ("num_warps", "num_stages", "launch_pdl"):
            kw.pop(key, None)
        if kernel is rec.fused_recurrent_gdp_decode_kernel:
            kw.update(IS_VARLEN=kw["cu_seqlens"] is not None, IS_SPEC_DECODING=kw["num_accepted_tokens"] is not None)
        args = list(map(runner.Pointer.of, args))
        kw = {name: runner.Pointer.of(x) for name, x in kw.items()}
        for p in args:
            if isinstance(p, runner.Pointer) and p.memory.dtype == torch.float8_e4m3fn:
                p.memory = p.memory.float()  # CPU indexed loads need a wider type.
        for ids in itertools.product(*map(range, grid)):
            runner.program.id = tuple(map(torch.tensor, ids))
            kernel(*args, **kw)
    return launch


@contextmanager
def cpu_kernels():
    def cast_pointer(p, dtype):
        return runner.Pointer(p.memory.view(dtype), p.at // dtype.itemsize)

    to = torch.Tensor.to

    def convert(x, *args, bitcast=False, **kw):
        return x.view(*args) if bitcast else to(x, *args, **kw)

    tl = dict(zeros=torch.zeros, static_range=range, cdiv=lambda a, b: (a + b - 1) // b,
              float32=torch.float32, bfloat16=BF16, uint16=torch.uint16, exp=torch.exp, exp2=torch.exp2,
              log=torch.log, log2=torch.log2, sqrt=torch.sqrt, sigmoid=torch.sigmoid, reshape=torch.reshape,
              split=lambda x: x.unbind(-1), max=lambda x, axis: x.amax(axis), topk=lambda x, k: x.topk(k).values,
              dot=lambda a, b: a.float() @ b.float())
    dtype = property(lambda p: NS(element_ty=p.memory.dtype))
    with (mock.patch.object(runner.Kernel, "__getitem__", launch_cpu),
          mock.patch.multiple(runner.Pointer, create=True, dtype=dtype, to=cast_pointer),
          mock.patch.multiple(prep.tl, create=True, **tl),
          mock.patch.object(torch.Tensor, "to", convert),
          mock.patch.object(prep.current_platform, "is_arch_support_pdl", return_value=False),
          mock.patch.object(rec, "_SM_COUNT_OVERRIDE", 48),
          mock.patch.object(sparse, "num_compute_units", return_value=48)):
        yield


def same_bits(a, b):
    return a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


class Attention(unittest.TestCase):
    def test_router_shared_experts_and_ties(self):
        logits = torch.randn(8, 512, generator=torch.Generator().manual_seed(7))
        logits[:, 30:42] = 9  # Ties across the last route and the same experts in every row.
        with cpu_kernels(), mock.patch.object(moe, "_INT64_MIN", -(1 << 63)):
            for m in ROWS:
                weights, ids = moe.sigmoid_bias_topk(logits[:m], torch.zeros(512), 10, 1., "logit")
                self.assertEqual(ids.tolist(), [list(range(30, 40))] * m)
                if m == 1:
                    ar = weights
                self.assertTrue(same_bits(weights, ar.expand(m, -1)))

    def test_sparse_fp8_split_and_merge(self):
        for heads in (8, 11, 16, 32):
            groups = math.ceil(heads / sparse._block_h_for(heads))
            self.assertEqual([sparse._choose_num_kv_splits(m, groups, 2048, 48) for m in ROWS], [16] * 8)
        self.assertEqual(sparse._choose_num_kv_splits(16, 1, 2048, 48), 8)
        self.assertEqual(sparse._choose_num_kv_splits(7, 1, 128, 48), 1)
        gen = torch.Generator().manual_seed(20)
        q = torch.randn(8, 8, 256, generator=gen, dtype=BF16).repeat(2, 1, 1)
        kv = torch.empty(2048, 1, 528, dtype=torch.uint8)
        kv[:, :, :512] = torch.randn(2048, 1, 512, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
        kv[:, :, 512:].view(torch.float32).copy_(torch.tensor([1., 0.5, 0.25, 1.]))
        indices = torch.stack([torch.randperm(2048, generator=gen, dtype=torch.int32) for _ in ROWS])[:, None].repeat(2, 1, 1)
        lengths = torch.tensor([2048, 1991, 65, 16, 7, 1234, 2017, 1024], dtype=torch.int32).repeat(2)

        def run(rows, splits=None):
            return sparse._run_sparse_mqa(q[rows], kv, indices[rows], 1/16, None, lengths[rows], None, splits, is_fp8=True)

        with cpu_kernels():
            single = [run(slice(i, i + 1)) for i in range(8)]
            reference = [torch.cat(items) for items in zip(*single)]
            # The old M=6 tree already changes BF16 output with identical indices.
            self.assertFalse(same_bits(run(slice(1), 8)[0], reference[0][:1]))
            for m in range(1, 17):
                # Beyond the decode band, test the uniform-tree alternative explicitly.
                for got, ar in zip(run(slice(m), None if m <= 8 else 16), reference):
                    self.assertTrue(same_bits(got, torch.cat([ar, ar])[:m]), m)

    def test_gdp_preparation_and_tiles(self):
        uses_prep = gdp.MistralGDPAttention._use_fused_decode_prep
        layer = NS(conv_kernel_size=4, cake_windows=set(), num_householder=3, w_decay_beta=object())
        with mock.patch.object(gdp, "get_forward_context", return_value=NS(cudagraph_runtime_mode=None)):
            for heads in (10, 14, 20, 40):
                layer.local_v_heads = heads
                for m in range(1, 8):
                    layer.num_spec = m - 1
                    meta = NS(num_prefills=0, num_decodes=int(m == 1), num_spec_decodes=int(m > 1))
                    self.assertEqual(uses_prep(layer, meta), heads != 40)
                    self.assertEqual(rec._select_gdp_decode_config(64, 1, heads, 48), (8 if heads == 10 else 16, 1, 2))
                    meta.num_prefills = 1
                    self.assertFalse(uses_prep(layer, meta))

    def test_gdp_speculative_states_match_ar_after_rollback(self):
        gen = torch.Generator().manual_seed(422)
        rand = lambda *shape: torch.randn(*shape, generator=gen, dtype=BF16)
        heads = 10
        dim = heads * (128 + 3 * (128 + 64))
        weight, filt = rand(4 * heads, 5632) / 64, rand(dim, 4)
        planes = projections.decay_planes(weight)
        conv, state = rand(2, dim, 9), torch.randn(8, heads, 64, 128, generator=gen)
        ar_conv, ar_state = conv[:, :, :3].clone(), state[:2].clone()
        slot = torch.tensor([1], dtype=torch.int32)
        slots = torch.arange(1, 8, dtype=torch.int32)[None, :]

        def run(x, hidden, history, ssm, prev=None):
            offsets = torch.tensor([0, len(x)], dtype=torch.int32)
            x = x.clone()
            decay, beta = prep.gdn_decode_prep(
                x, history, filt, slot, hidden, weight, heads, 3, 0,
                query_start_loc=offsets if prev is not None else None, num_accepted_tokens=prev,
                planes=planes if prev is not None else None,
            )
            q, k, v = x.split([heads * d for d in (128, 384, 192)], -1)
            y = rec.fused_recurrent_gdp_decode(
                q=q.view(-1, heads, 128), k=k.view(-1, heads, 3, 128), v=v.view(-1, heads, 3, 64),
                ssm_state=ssm, state_indices=slots if prev is not None else slot[:, None],
                query_start_loc=offsets, num_accepted_tokens=prev, decay=decay, beta_logits=beta,
                a_log=torch.full((heads,), 0.3), dt_bias=torch.full((heads,), -0.5), decay_lower_bound=-5.,
            )
            return x, decay, beta, y

        previous = 1
        with cpu_kernels():
            for width, keep in ((1, 1), (4, 3), (7, 6), (2, 1), (6, 4), (5, 2), (3, 3), (7, 7), (1, 1)):
                x, hidden = rand(width, dim), rand(width, 5632)
                window = run(x, hidden, conv, state, torch.tensor([previous], dtype=torch.int32))
                for i in range(width):
                    single = run(x[i:i+1], hidden[i:i+1], ar_conv, ar_state)
                    for batched, ar in zip(window, single):
                        self.assertTrue(same_bits(batched[i], ar[0]), (width, i, ar.shape))
                    self.assertTrue(same_bits(state[1 + i], ar_state[1]), (width, i))
                    self.assertTrue(same_bits(conv[1, :, i:i+3], ar_conv[1]), (width, i))
                    if i + 1 == keep:
                        accepted = ar_conv.clone(), ar_state.clone()
                ar_conv, ar_state = accepted
                previous = keep


class Projections(unittest.TestCase):
    def test_lossless_bf12_dispatch(self):
        bf12 = runpy.run_path(str(B12X / "gemm/bf12_csr_gemv/_weight.py"))
        weight = torch.randn(16, 5632, generator=torch.Generator().manual_seed(7), dtype=BF16)
        weight[0, :30] = torch.exp2(torch.arange(-30, 0).float())
        packed = bf12["pack_bf12_csr_weight"](weight)
        self.assertGreater(packed.nnz, 0)
        self.assertTrue(same_bits(weight, bf12["unpack_bf12_csr_weight"](packed)))

        def gemv(x, w, output_dtype, specialize_lut):
            self.assertIs(w, packed)
            self.assertEqual(bf12["select_schedule"](len(x)), (24, 1, 2))
            calls.append((len(x), output_dtype, specialize_lut))
            return x.new_zeros((len(x), 16), dtype=output_dtype)

        layer = torch.nn.Module()
        layer._bf12_csr_weight = packed
        layer._ml5_projection = packed, 15, torch.float32
        projections._layers[id(layer)] = layer
        calls = []
        with mock.patch.dict(sys.modules, {"b12x.gemm": NS(bf12_csr_gemv=NS(bf12_csr_gemv=gemv))}):
            for m in range(1, 17):
                x = weight[:m]
                self.assertEqual(projections.project(layer, x).shape, (m, 15))
                self.assertEqual(LogitsProcessor._try_bf12_head(None, layer, x, None, BF16).shape, (m, 16))
                self.assertEqual(calls[-2:], [(m, torch.float32, False), (m, BF16, True)])

    def test_decode_indexer(self):
        selector = SparseIndexerTopk("auto")
        for m in ROWS:
            cfg = NS(num_speculative_tokens=m - 1, speculative_config=NS(enable_adaptive_verification=False))
            self.assertEqual(indexer._use_flattening(cfg), m > 2)
            self.assertEqual(selector.resolve_backend(torch.empty(m, 4096), 2048, m), "persistent")
            ends = torch.arange(2046, 2046 + m, dtype=torch.int32)
            self.assertTrue(torch.equal(selector._row_ends(ends[-1:], m, m), ends))
            self.assertTrue(torch.equal(selector._row_ends(ends[:, None], 1, m), ends))

    def test_strands_all_modes_against_serial_b12x_order(self):
        test_strands.StrandsTest.setUpClass()
        self.addCleanup(test_strands.StrandsTest.doClassCleanups)
        for k in strands.LAYOUT:
            gen = torch.Generator().manual_seed(20 + k)
            values = torch.randint(0, 256, (16, k), generator=gen, dtype=torch.uint8)
            values[values & 127 == 127] = 128
            scales = torch.randint(111, 121, (16, k // 32), generator=gen, dtype=torch.uint8)
            x = torch.randn(8, k, generator=gen, dtype=BF16)
            packed = strands.pack(values, scales)
            serial = torch.cat([test_strands.reference(values, scales, row) for row in x.split(1)])
            for mode in strands._modes(k):
                packed.across = frozenset(ROWS) if mode == "split" else frozenset()
                packed.deep = frozenset(ROWS) if mode == "deep" else frozenset()
                for m in ROWS:
                    self.assertTrue(same_bits(strands.multiply(packed, x[:m]), serial[:m]), (mode, k, m))

    def test_wide_residual_and_peer_reduction(self):
        test_sm121.setUpModule()
        self.addCleanup(test_sm121.tearDownModule)
        rt = NS(stripe_count=2, _blocks=64, _slot_bytes=262144, _layout=NS(slots=2, flag_stride=128),
                _trace_base=0, should_allreduce=lambda x: x.nbytes <= 1 << 20)
        comm = NS(disabled=False, _runtime=rt)
        sm = test_sm121.sm121
        case = test_sm121.Case(7, extra=True)
        peers = torch.randn(4, 7, 5632, dtype=BF16, generator=torch.Generator().manual_seed(7))

        def fused(world, rows):
            local = case.update[rows]
            # The CPU shim runs CTAs serially and advances the epoch for each.
            # Put identical, already-arrived remote contributions in both slots.
            recv = peers[:world, None, rows].repeat(1, 2, 1, 1)
            send, counters = torch.empty_like(recv[0]), torch.zeros(5, dtype=torch.int32)
            roce = sm.RoceArgs(send.data_ptr(), recv.data_ptr(), None, None, counters.data_ptr(),
                               world, 0, local.nbytes, 1, 2, 3, 4, len(local), None)
            streams = torch.empty_like(case.streams[rows])
            reads = [(*r[:3], torch.empty_like(local)) for r in case.reads]
            sm.wide_write_read_rms_norm(0, case.streams[rows], local, case.extra[rows], case.write_logit,
                                        case.retention_logit, 0.1, streams, reads, roce=roce)
            return streams, reads[0][3], reads[1][3]

        for rt.topology, rt.world_size in (("direct", 2), ("direct", 3), ("chain3", 3), ("ring4", 4)):
            for rt.rank in range(rt.world_size):
                for m in range(1, 8):
                    self.assertTrue(sm.can_fuse(comm, case.update[:m]))
        for world in (2, 3, 4):
            batch = fused(world, slice(7))
            for rows in [slice(i, i + 1) for i in range(7)] + [slice(3, 7)]:
                for got, expected in zip(fused(world, rows), batch):
                    self.assertTrue(same_bits(got, expected[rows]), (world, rows))


if __name__ == "__main__":
    unittest.main()
