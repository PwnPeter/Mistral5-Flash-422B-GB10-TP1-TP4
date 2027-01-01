# SPDX-License-Identifier: Apache-2.0
"""Does the assembled image fit together? build_gb10.sh runs this in it, with the GPU, before it copies it anywhere.

    python3 image_check.py            everything
    python3 image_check.py Vllm       only what needs no arm64 image: vLLM, its patches, our plugin
"""

import importlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("ML5_PREFILL_SCRATCH", "1")

import torch
from ml5_spark import depth, launch

ROOT = Path(__file__).resolve().parent.parent
NVIDIA = "vllm.models.mistral.mistral_large5.nvidia"
SHAPES = {(n, 5632) for n in (7680, 10752, 1792, 2432, 1536, 1024, 2560, 3328, 5632, 7552)}
SHAPES.update((5632, k) for k in (384, 512, 640, 896, 1792, 2048, 2432, 2816, 3840, 7552))
EASY, HARD = 3, 0  # accepted drafts per step


def make_scheduler(config_dir: str, asynchronous: bool):
    """A real vLLM scheduler for a toy model, with the launcher's draft schedule."""
    from vllm.config import CacheConfig, ModelConfig, ParallelConfig, SchedulerConfig, SpeculativeConfig, VllmConfig
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
    from vllm.v1.structured_output import StructuredOutputManager

    Path(config_dir, "config.json").write_text(json.dumps({
        "architectures": ["OPTForCausalLM"], "model_type": "opt", "hidden_size": 16, "num_attention_heads": 1,
        "num_hidden_layers": 1, "ffn_dim": 16, "word_embed_proj_dim": 16, "vocab_size": 64,
        "max_position_embeddings": 4096, "torch_dtype": "float16",
    }))
    config = VllmConfig(
        model_config=ModelConfig(model=config_dir, skip_tokenizer_init=True, dtype="float16", max_model_len=4096),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        parallel_config=ParallelConfig(),
        scheduler_config=SchedulerConfig(
            max_num_seqs=16, max_num_batched_tokens=4096, max_model_len=4096,
            is_encoder_decoder=False, async_scheduling=asynchronous,
        ),
        speculative_config=SpeculativeConfig(
            model="ngram", num_speculative_tokens=launch.SPECULATION["num_speculative_tokens"], num_speculative_tokens_per_batch_size=launch.DRAFTS[4],
        ),
    )
    config.cache_config.num_gpu_blocks = 1000
    layer = FullAttentionManager.layer_config(AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32))
    group = KVCacheGroup({"layer": layer.spec}, layer.manager_config, 16)
    return (AsyncScheduler if asynchronous else Scheduler)(
        vllm_config=config,
        kv_cache_config=KVCacheConfig(num_blocks=1000, kv_cache_tensors=[], kv_cache_groups=[group]),
        block_size=16,
        structured_output_manager=StructuredOutputManager(config),
    )


def play(scheduler, requests: int, accepted_per_step: list[int | tuple[int, ...]], in_flight: int) -> list[int]:
    """Run the scheduler as the engine does, by a clock on which a step takes as long as four Sparks need for it, relative
    to one with two drafts. Returns the depth it asked for in each step."""
    from vllm import SamplingParams
    from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
    from vllm.v1.request import Request

    for i in range(requests):
        params = SamplingParams(max_tokens=4000, ignore_eos=True)
        scheduler.add_request(Request(request_id=str(i), prompt_token_ids=[1] * 8, sampling_params=params, pooling_params=None))
    depths, queue, now = [], [], 0.0
    for accepted in accepted_per_step:
        queue.append(scheduler.schedule())
        depths.append(queue[-1].num_spec_tokens_to_schedule)
        if len(queue) < in_flight:
            continue
        out = queue.pop(0)
        ids = list(out.num_scheduled_tokens)
        drafts = [len(out.scheduled_spec_decode_tokens.get(r, ())) for r in ids]
        rates = accepted if isinstance(accepted, tuple) else (accepted,) * requests
        now += 1 + launch.DEPTH_COST[4] * (max(drafts) - 2)
        if min(drafts) < max(drafts):
            now -= .10
        with mock.patch.object(depth, "perf_counter", lambda: now):
            scheduler.update_from_output(out, ModelRunnerOutput(
                req_ids=ids, sampled_token_ids=[[2] * (1 + min(rates[int(r)], k)) for r, k in zip(ids, drafts)],
                logprobs=None, prompt_logprobs_dict={}, pooler_output=[],
            ))
        if in_flight == 1:
            scheduler.update_draft_token_ids(DraftTokenIds(ids, [[2] * out.num_spec_tokens_to_schedule] * len(ids)))
    return depths


class Vllm(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def test_patched_modules_import(self):
        for name in (
            "vllm.v1.worker.gpu_worker", "vllm.distributed.device_communicators.sparknet_roce",
            f"{NVIDIA}.model", f"{NVIDIA}.mtp", f"{NVIDIA}.prefetch",
        ):
            importlib.import_module(name)

    def test_draft_depth_follows_the_text(self):
        """Check the W6 TP4 two-draft floor and price in the synchronous and asynchronous schedulers."""
        text = [EASY] * 100 + [HARD] * 100 + [EASY] * 100
        for asynchronous in (False, True):
            with (self.subTest(asynchronous=asynchronous),
                  mock.patch.multiple(depth, ENABLED=True, MIN_DEPTH=2)):
                for users in (1, 4):
                    scheduler = make_scheduler(self.tmp, asynchronous)
                    scheduler.depth_controller.cost = launch.DEPTH_COST[4]
                    chosen = play(scheduler, users, text, 1 + asynchronous)
                    self.assertEqual({*scheduler.depth_controller.seconds}, {(users, 2), (users, 3)})
                    self.assertEqual(set(chosen), {2, 3})
                    self.assertEqual({*chosen[60:100]}, {3})
                    self.assertEqual({*chosen[160:200]}, {2})
                    self.assertEqual({*chosen[260:300]}, {3})

    def test_resident_mixed_and_low_acceptance(self):
        for asynchronous in (False, True):
            for tp in (3, 4):
                with (self.subTest(tp=tp, asynchronous=asynchronous),
                      mock.patch.multiple(depth, ENABLED=True, MIN_DEPTH=2, LANES=tp == 4, PACKED=tp == 4)):
                    scheduler = make_scheduler(self.tmp, asynchronous)
                    controller = scheduler.depth_controller
                    controller.cost = launch.DEPTH_COST[tp]
                    text = [(HARD, EASY, HARD, EASY)] * 70 + [HARD] * 60 + [EASY] * 70
                    chosen = play(scheduler, 4, text, 1 + asynchronous)
                    self.assertEqual(set(chosen), {2, 3})
                    self.assertEqual(set(chosen[110:130]), {2})
                    self.assertEqual(set(chosen[180:]), {3})
                    self.assertEqual(set(controller.packed_seconds), {(4, 3, 2)} if tp == 4 else set())
            # A manual floor of one must still retain the original graph and accounting.
            with (self.subTest(asynchronous=asynchronous),
                  mock.patch.multiple(depth, ENABLED=True, MIN_DEPTH=1, LANES=True, PACKED=True)):
                scheduler = make_scheduler(self.tmp, asynchronous)
                controller = scheduler.depth_controller
                controller.cost = launch.DEPTH_COST[4]
                plans = []
                schedule = scheduler.schedule

                def record():
                    out = schedule()
                    plans.append(dict(out.num_scheduled_tokens))
                    return out

                text = [(HARD, EASY, HARD, EASY)] * 70 + [HARD] * 60 + [EASY] * 70
                with mock.patch.object(scheduler, "schedule", record):
                    chosen = play(scheduler, 4, text, 1 + asynchronous)
                self.assertIn({"0": 2, "1": 4, "2": 2, "3": 4}, plans[:70])
                self.assertEqual(set(chosen[110:130]), {1})
                self.assertEqual(set(chosen[180:]), {3})
                self.assertIn((4, 3, 4), controller.packed_seconds)
                self.assertAlmostEqual(controller.seconds[4, 3], 1 + launch.DEPTH_COST[4])
                self.assertAlmostEqual(controller.packed_seconds[4, 3, 4], .90 + launch.DEPTH_COST[4])
                for r in scheduler.running:
                    self.assertLessEqual(r.num_computed_tokens, r.num_tokens + r.num_output_placeholders)

    def test_draft_depth_respects_the_schedule(self):
        """At 16 requests vLLM's schedule allows two drafts, however well they do; off, it alone decides."""
        with mock.patch.multiple(depth, ENABLED=True, MIN_DEPTH=2):
            self.assertEqual({*play(make_scheduler(self.tmp, True), 16, [EASY] * 60, 2)}, {2})
        with mock.patch.object(depth, "ENABLED", False):
            self.assertEqual({*play(make_scheduler(self.tmp, True), 1, [HARD] * 60, 2)}, {3})

    def test_launcher_settings_make_an_engine_config(self):
        """vLLM's own parser and config take what launch.sh passes to each rank, for this model."""
        import mistral_common
        from vllm.engine.arg_utils import EngineArgs
        from vllm.entrypoints.common.cli_args import make_arg_parser
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        shutil.copy(ROOT / "tests/fixtures/params.json", self.tmp)
        shutil.copy(Path(mistral_common.__path__[0], "data/tekken_240911.json"), Path(self.tmp, "tekken.json"))
        for chosen in ("abdc", "abd", "ab", "a"):
            nodes, tp = launch.load_nodes(chosen, ROOT / "nodes-ring4.example.json"), len(chosen)
            for node in nodes:
                args = SimpleNamespace(command="start", model_dir="/m", packs=None, port=8000, kv_gib=None, reference=False, env=[], vllm=[])
                command, _ = launch.rank_command(nodes, node, args)
                parsed = make_arg_parser(FlexibleArgumentParser()).parse_args(command[command.index("/model"):])
                parsed.model = self.tmp
                config = EngineArgs.from_cli_args(parsed).create_engine_config(headless=parsed.headless)
                parallel, speculation = config.parallel_config, config.speculative_config
                self.assertEqual((parallel.node_rank, parallel.nnodes, parallel.tensor_parallel_size), (node["rank"], tp, tp))
                self.assertEqual((parallel.master_addr, parallel.master_port), (nodes[0]["management_ip"], launch.MASTER_PORT))
                self.assertEqual(parallel.dbo_schedule == "all-reduce-overlap", tp > 1)  # (vLLM's CPU platform itself is without DBO)
                self.assertFalse(parsed.enable_dbo)
                if tp >= 3:
                    self.assertCountEqual(config.compilation_config.compile_sizes, launch.WARM_TOKENS)
                self.assertEqual(speculation.num_speculative_tokens, 6 if tp == 4 else 3)  # MTP's own drafts are below
                self.assertEqual([[*row] for row in speculation.num_speculative_tokens_per_batch_size], launch.DRAFTS[tp])
                self.assertEqual(config.cache_config.kv_cache_memory_bytes, launch.KV_GIB[tp] * 2**30)
                self.assertTrue(config.cache_config.enable_prefix_caching)
                self.assertEqual(config.model_config.max_model_len, launch.CONTEXT[tp])
                self.assertEqual(config.scheduler_config.max_num_batched_tokens, launch.CHUNK[tp])
                self.assertTrue(config.model_config.supports_multimodal_inputs)

    def test_snapshot_replaces_the_checkpoint(self):
        """The first boot reads the checkpoint and writes the snapshot. The second never reads the
        checkpoint: it is overwritten with zeros in between, and the weights are still right."""
        import torch.distributed as dist
        from safetensors.torch import save_file
        from vllm import plugins
        from vllm.config import LoadConfig, VllmConfig, set_current_vllm_config
        from vllm.distributed import parallel_state
        from vllm.model_executor.model_loader import get_model_loader

        checkpoint = Path(self.tmp, "consolidated-00001-of-00001.safetensors")
        weight = torch.randn(64, 48)
        save_file({"w": weight}, checkpoint)

        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.halved = torch.nn.Parameter(torch.zeros(64, 48), requires_grad=False)

            def load_weights(self, weights):
                for _, w in weights:
                    self.halved.copy_(w / 2)  # the stored weights are not the checkpoint's
                return {"halved"}

        dist.init_process_group("gloo", init_method=f"file://{self.tmp}/rendezvous", rank=0, world_size=1)
        self.addCleanup(dist.destroy_process_group)
        tp = SimpleNamespace(world_size=1, rank_in_group=0, cpu_group=dist.group.WORLD)
        settings = {"ML5_SNAPSHOT_DIR": f"{self.tmp}/ranks", "ML5_SNAPSHOT_CREATE": "1"}
        model_config = SimpleNamespace(model=self.tmp, revision=None, quantization=None, multimodal_config=None, is_moe=False)
        new_process = mock.patch.object(plugins, "plugins_loaded", False)
        with mock.patch.dict(os.environ, settings), mock.patch.object(parallel_state, "_TP", tp), new_process:
            plugins.load_general_plugins()
            loader = get_model_loader(LoadConfig(load_format="mistral"))
            self.assertEqual(type(loader).__name__, "SnapshotLoader")
            with set_current_vllm_config(VllmConfig()):
                loader.load_weights(Toy(), model_config)
                header = 8 + int.from_bytes(checkpoint.read_bytes()[:8], "little")
                data = checkpoint.read_bytes()
                checkpoint.write_bytes(data[:header] + bytes(len(data) - header))
                second = Toy()
                loader.load_weights(second, model_config)
        self.assertTrue(torch.equal(second.halved, weight / 2))


class Image(unittest.TestCase):
    @torch.inference_mode()
    def test_pager_graph_alternates_hits_and_misses(self):
        """One captured graph must change its branch on replay with real mapped pages."""
        from ml5_spark import experts, pager

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pager, "PROFILE", Path(tmp, "uses.json")):
            path = Path(tmp, "tiny.bin")
            path.write_bytes(b"".join(bytes([e % 251 + 1]) * 4096 for e in range(512)))
            layout = {"layer": 0, "offset": 0, "bytes": 4096, "sections": [1024] * 4}
            path.with_suffix(".json").write_text(json.dumps({"layers": [layout]}))
            device = torch.device("cuda", torch.cuda.current_device())
            gib = 4096 / 2**30
            p = pager.Pager(path, (120 + 144 + 128) * gib, 144 * gib, device)
            try:
                planes = SimpleNamespace(**{key: torch.empty((120, 1024), dtype=torch.uint8, device=device) for key in experts.SECTIONS})
                layer = pager.Layer(p, 0, planes, ())
                ids = torch.zeros((1, 10), dtype=torch.int32, device=device)
                out = torch.empty((1, 10), dtype=torch.int32, device=device)
                calls = torch.zeros((), dtype=torch.int32, device=device)

                def run(prepared, slots, dest):
                    calls.add_(1)
                    dest.copy_(torch.where(slots >= 0, prepared.w1_fp4[slots.long(), 0].int(), 0))

                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    layer.apply(run, ids, out)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        layer.apply(run, ids, out)
                    conditional = pager.CONDITIONAL and hasattr(graph, "get_currently_capturing_graph")
                    for expert, hit in ((0, True), (500, False), (500, True), (400, False), (400, True)):
                        ids.fill_(expert)
                        calls.zero_()
                        graph.replay()
                        self.assertEqual(calls.item(), 1 if conditional and hit else 2)
                        self.assertEqual(out.tolist(), [[expert % 251 + 1] * 10])
            finally:
                p.close()

    @torch.inference_mode()
    def test_scoring_moe_repeats_in_router_order(self):
        from ml5_spark.experts import SECTIONS, pack, prepare_experts
        from vllm.model_executor.layers.fused_moe import b12x

        def matrix(n, k):
            codes = torch.randint(0, 256, (32, n, k // 2), dtype=torch.uint8, device="cuda")
            scales = torch.full((32, n, k // 32), 121, dtype=torch.uint8, device="cuda")
            return codes, scales

        moe = b12x._require_b12x_fused_moe()
        native = *matrix(1792, 1536), *matrix(1536, 1792)
        records, sizes = pack(*native)
        experts = prepare_experts(*native)
        for name, part in zip(SECTIONS, records[:, :sum(sizes)].split(sizes, dim=1), strict=True):
            self.assertTrue(torch.equal(part, getattr(experts, name).view(torch.uint8).reshape(len(records), -1)), name)
        rows, routes = 32, 10
        plan = moe.plan(moe.Caps(
            max_tokens=rows, num_topk=routes, device=experts.w1_fp4.device,
            weight_plan=experts.plan, core_token_counts=(rows,), route_num_experts=0,
            quant_mode="w4a8_mx", apply_router_weight_on_input=False, relu2_clamp_scale=16.0,
            deterministic_output=True, frozen=True,
        ))
        scratch = torch.empty(b12x._b12x_scratch_nbytes(plan), dtype=torch.uint8, device="cuda")
        x = torch.randn(rows, 1536, device="cuda", dtype=torch.bfloat16)
        ids = torch.arange(rows * routes, dtype=torch.int32, device="cuda").view(rows, routes) % 32
        weights = torch.randn(rows, routes, device="cuda").softmax(-1)

        def forward():
            out = torch.empty_like(x)
            b12x._run_b12x_moe_plan(plan=plan, scratch=scratch, hidden_states=x, prepared=experts,
                                    topk_weights=weights, topk_ids=ids, output=out, unit_scale_contract=False)
            return out

        first = forward()
        self.assertTrue(first.isfinite().all() and first.count_nonzero())
        self.assertTrue(torch.equal(first, forward()))

    def test_strands_fp32_reference_and_halfway_rounding(self):
        from fused import check_strands_fp32
        check_strands_fp32(self, "cuda")

    def test_strands_tensor_core_gemv(self):
        from b12x.gemm import mxfp8_linear
        from ml5_spark import strands
        from vllm.model_executor.kernels.linear.mxfp8.b12x import _apply_b12x_mxfp8_packed_linear as apply

        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            raw = torch.arange(16 * 5632, device="cuda").byte().reshape(16, 5632)
            scales = torch.arange(raw.numel() // 32, device="cuda").byte().reshape(16, -1)
            p = strands.pack(raw, scales)
            self.assertTrue(torch.equal(raw, strands.unpack(p).view(torch.uint8)))
            self.assertTrue(torch.equal(scales, p.scales.permute(0, 4, 2, 1, 3).reshape_as(scales)))
            for n, k in sorted(SHAPES):
                with self.subTest(n=n, k=k):
                    w = torch.randn(n, k, device="cuda").mul_(90).clamp_(-448, 448).to(torch.float8_e4m3fn)
                    scales = torch.randint(114, 122, (n, k // 32), dtype=torch.uint8, device="cuda")
                    weight = mxfp8_linear.pack_weight(w, scales.view(torch.float8_e8m0fnu))
                    packed = strands._checked(weight)
                    # Compare every output bit against real b12x and exercise both graph reductions.
                    times = strands._trial([weight], [packed], strands._modes(k))
                    self.assertTrue((torch.isfinite(times) & (times > 0)).all())
                    layer = SimpleNamespace(b12x_mxfp8_packed_weight=weight)
                    x = torch.randn(256, k, device="cuda", dtype=torch.bfloat16)
                    packed.rows = frozenset({3, 4, 8, 12})
                    strands._install(layer, packed)
                    self.assertIs(layer.b12x_mxfp8_packed_weight, weight)
                    with mock.patch.object(strands, "unpack", side_effect=AssertionError("unexpected restore")):
                        for rows in (3, 4, 8, 9, 12, 16):
                            got = apply(layer, x[:rows], None)
                            ref = mxfp8_linear.mm(x[:rows], weight, expected_m=rows)
                            self.assertTrue(torch.equal(got.view(torch.int16), ref.view(torch.int16)), rows)
                    packed.rows = frozenset(strands.ROWS)
                    strands._install(layer, packed)
                    self.assertFalse(layer.b12x_mxfp8_packed_weight.weight.values.numel())
                    for rows in (4, 16, 256):
                        got = apply(layer, x[:rows], None)
                        ref = mxfp8_linear.mm(x[:rows], weight, expected_m=rows)
                        self.assertTrue(torch.equal(got.view(torch.int16), ref.view(torch.int16)), rows)
            torch.cuda.current_stream().synchronize()

    def test_mxfp8_sublayer_gather(self):
        from b12x.gemm import mxfp8_linear
        from ml5_spark import spatial, strands
        from vllm.model_executor.kernels.linear.mxfp8.b12x import _apply_b12x_mxfp8_packed_linear as apply
        from vllm.models.mistral.mistral_large5.nvidia import sp_residual as sp

        with torch.inference_mode(), mock.patch.dict(os.environ, VLLM_ML5_SP_MXFP8_AG="1"):
            tokens, k = 2051, 5632
            x = torch.randn(tokens, k, dtype=torch.bfloat16, device="cuda")
            x[1].zero_()
            from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
            from b12x.gemm._shared.wo_mxfp8 import empty_mxfp8_rows_for_dense_gemm
            full = empty_mxfp8_rows_for_dense_gemm(tokens, k, device=x.device)
            quantize_mxfp8_rows_cute(x, full.values, full.scale_rows, full.scale_mma)
            for tp, n in ((4, 1792), (3, 2432)):
                blocks = torch.nn.functional.pad(x, (0, 0, 0, -tokens % tp)).chunk(tp)
                peers = [spatial.quantize_rows(b) for b in blocks[1:]]
                with mock.patch.object(sp, "tensor_model_parallel_all_gather", lambda buf, dim: torch.cat([buf, *peers], dim)):
                    q = sp.gather_mxfp8(blocks[0], tokens)
                self.assertTrue(torch.equal(q.data.view(torch.uint8), full.values.view(torch.uint8).view_as(x)))
                self.assertTrue(torch.equal(q.scale, full.scale_rows[0].view(torch.uint8)))

                def direct(buf, dim):
                    parts = [p.split((blocks[0].numel(), blocks[0].numel() // 32), dim=1) for p in peers]
                    return torch.cat([buf, *(a[int(buf.shape[1] != k)].view_as(buf) for a in parts)], dim)
                with mock.patch("vllm.distributed.tensor_model_parallel_all_gather", direct):
                    parallel = spatial.gather_ffn(blocks[0], tokens)
                self.assertTrue(torch.equal(parallel.data.view(torch.uint8), q.data.view(torch.uint8)))
                self.assertTrue(torch.equal(parallel.scale, q.scale))
                w = torch.randn(n, k, device="cuda").mul_(90).clamp_(-448, 448).to(torch.float8_e4m3fn)
                scale = torch.full((n, k // 32), 116, dtype=torch.uint8, device="cuda")
                weight = mxfp8_linear.pack_weight(w, scale)
                layer = SimpleNamespace(b12x_mxfp8_packed_weight=weight)
                ref = mxfp8_linear.mm(x, weight, expected_m=tokens)
                from b12x.gemm.blockscaled._linear import _fixed_plan

                for rows in (2048, 4096, 8192):
                    v, scales = spatial.prepare_gathered(weight, rows, x.dtype)
                    plan = _fixed_plan(0, v, weight.weight.values, "mxfp8", x.dtype, scales, expected_m=rows)
                    self.assertIsNotNone(plan.prepared)
                index = SimpleNamespace(n_heads=8, head_dim=128, project_rows=lambda z: (z[:, :1024], z[:, -136:]))
                side = torch.cuda.Stream()
                for coded in (False, True):
                    if coded:
                        packed = strands._checked(weight)
                        packed.rows = frozenset(strands.ROWS)
                        strands._install(layer, packed)
                    wire = torch.cat([spatial._qkv_packet(b, index) for b in blocks])

                    def gather(buf, dim):
                        start = 0 if buf.numel() == blocks[0].numel() else blocks[0].numel()
                        return torch.cat([buf, wire[1:, start:start + buf.numel()]], dim)
                    act, (query, kw) = spatial.gather_qkv(
                        blocks[0], tokens, index, SimpleNamespace(all_gather=gather), side, layer)
                    self.assertEqual(wire.shape, (tp, len(blocks[0]) * 8128))
                    self.assertTrue(spatial._same_bits(query, x[:, :1024]))
                    self.assertTrue(spatial._same_bits(kw, x[:, -136:]))
                    self.assertTrue(torch.equal(act.data.view(torch.uint8), q.data.view(torch.uint8)))
                    self.assertTrue(torch.equal(act.scale, q.scale))
                    if coded:
                        self.assertIsNotNone(packed.prefetched)
                    got = apply(layer, act, None)
                    if coded:
                        self.assertIsNone(packed.prefetched)
                    self.assertTrue(torch.equal(got.view(torch.int16), ref.view(torch.int16)), (tp, coded))

    def test_gdp_packet_and_both_readers(self):
        from b12x.gemm import mxfp8_linear
        from ml5_spark import spatial
        from vllm.model_executor.kernels.linear.mxfp8.b12x import _apply_b12x_mxfp8_packed_linear as apply

        matmul = torch.backends.cuda.matmul
        setting = "allow_bf16_reduced_precision_reduction"
        prev_blas = torch.backends.cuda.preferred_blas_library()
        self.addCleanup(torch.backends.cuda.preferred_blas_library, prev_blas)
        self.addCleanup(setattr, matmul, setting, (getattr(matmul, setting), getattr(matmul, setting + "_split_k")))
        torch.backends.cuda.preferred_blas_library("cublaslt")
        matmul.allow_bf16_reduced_precision_reduction = (False, False)
        with torch.inference_mode():
            k = 5632
            for tp, outputs, n in ((4, 40, 7680), (3, 56, 10752)):
                w = torch.randn(n, k, device="cuda").mul_(90).clamp_(-448, 448).to(torch.float8_e4m3fn)
                scale = torch.full((n, k // 32), 116, dtype=torch.uint8, device="cuda")
                gate = SimpleNamespace(b12x_mxfp8_packed_weight=mxfp8_linear.pack_weight(w, scale))
                weights = torch.randn(tp, outputs, k, device="cuda", dtype=torch.bfloat16)
                side = torch.cuda.Stream()
                for tokens in (2048, 2051, launch.CHUNK[tp]):
                    x = torch.randn(tokens, k, dtype=torch.bfloat16, device="cuda")
                    blocks = torch.nn.functional.pad(x, (0, 0, 0, -tokens % tp)).chunk(tp)
                    packets = torch.cat([spatial._gdp_packet(b, weights) for b in blocks])
                    for rank, (block, shard) in enumerate(zip(blocks, weights)):
                        group = SimpleNamespace(rank_in_group=rank, all_gather=mock.Mock(return_value=packets))
                        act, logits = spatial.gather_gdp(block, tokens, weights, group)
                        group.all_gather.assert_called_once()
                        self.assertTrue(torch.equal(group.all_gather.call_args.args[0], packets[rank:rank+1]))
                        def split_gather(buf, dim):
                            start = 0 if buf.numel() == block.numel() else block.numel()
                            plane = packets[:, start:start + buf.numel()]
                            return torch.cat([plane[:rank], buf, plane[rank+1:]], dim)

                        group.all_gather = split_gather
                        split, projected = spatial.gather_gdp(block, tokens, weights, group, side, gate)
                        self.assertTrue(torch.equal(split.data.view(torch.uint8), act.data.view(torch.uint8)))
                        self.assertTrue(torch.equal(split.scale, act.scale))
                        self.assertTrue(spatial._same_bits(projected, logits), (tp, rank, tokens))
                        ref = torch.cat([torch.nn.functional.linear(b, shard) for b in blocks])[:tokens]
                        self.assertTrue(spatial._same_bits(logits, ref), (tp, rank, tokens))
                        # Independent FP64 dots across all shard seams, including a partial final row.
                        rows = sorted({i for r in range(tp) for i in (r * len(block) - 1, r * len(block))})
                        a, w = x[rows].double(), shard.double().T
                        exact = a @ w
                        bound = exact.abs() * 2**-8 + (a.abs() @ w.abs()) * 2**-20
                        self.assertTrue(((logits[rows].double() - exact).abs() <= bound).all(), (tp, rank, tokens))
                    self.assertTrue(spatial._same_bits(apply(gate, act, None), apply(gate, x, None)), (tp, tokens))

    def test_sparknet_fused_slots(self):
        from fused import check_reduction

        for world in (3, 4):
            for rank in range(world):
                for rows in [1, 2, 3, 4, 10, 12, 14, 16]:
                    with self.subTest(world=world, rank=rank, rows=rows):
                        check_reduction(self, "cuda", world, rank, rows, 1 + rank % 2)
                        check_reduction(self, "cuda", world, rank, rows, 1 + rank % 2, pre_add=True)

    def test_fused_gdp_planes_and_paged_fp8(self):
        from ml5_spark.projections import decay_planes
        from vllm.models.mistral.mistral_large5.nvidia.gdp_decode_prep import gdn_decode_prep
        from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import triton_sparse_mqa_fp8_gather_bf16 as gather

        def normal(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

        with torch.inference_mode():
            for rows, heads in ((3, 10), (16, 14)):
                x, h, w = normal(rows, 2048), normal(rows, 5632), normal(heads * 4, 5632)
                w[0, :3] = w.new_tensor([0, 1e-12, -1e-20])
                conv, slots = normal(2048, 4), torch.arange(rows, device="cuda", dtype=torch.int32)
                state = normal(rows, 2048, 3)
                args = (conv, slots, h, w, heads, 3, -1)
                a = gdn_decode_prep(x.clone(), state.clone(), *args)
                b = gdn_decode_prep(x.clone(), state.clone(), *args, planes=decay_planes(w))
                for dense, packed in zip(a, b):
                    self.assertTrue(torch.equal(dense, packed))

            kv = torch.empty(4 * 72, 1, 528, dtype=torch.uint8, device="cuda")
            kv[:, :, :512] = normal(len(kv), 1, 512).to(torch.float8_e4m3fn).view(torch.uint8)
            kv[:, :, 512:] = normal(len(kv), 1, 4).float().view(torch.uint8)
            pages = torch.tensor([2, 0, 3, -1], dtype=torch.int32, device="cuda")
            pos = torch.arange(217, device="cuda", dtype=torch.int32)
            expected = gather(kv, pages[pos // 64] * 72 + pos % 64)
            actual = gather(kv, pages, torch.empty_like(expected), page_size=64, page_stride=72)
            self.assertTrue(torch.equal(expected, actual))
            self.assertEqual(actual[192:].count_nonzero().item(), 0)

            table = torch.stack([pages.roll(i) for i in range(4)])[:, :3]
            for n in (2, 3, 4):
                lengths = [82, 99, 139, 94][:n]
                starts = torch.tensor(lengths, device="cuda", dtype=torch.int32)
                starts = starts.cumsum(0, dtype=torch.int32) - starts
                rows = torch.cat([table[i, pos[:size] // 64] * 72 + pos[:size] % 64
                                  for i, size in enumerate(lengths)])
                expected = gather(kv, rows)
                actual = gather(kv, table[:n], torch.empty_like(expected), page_size=64,
                                page_stride=72, starts=starts)
                self.assertTrue(torch.equal(actual, expected))

    def test_flash_slot_mapping(self):
        from vllm.v1.attention.backends.mla.compressor_utils import get_compressed_slot_mapping

        slots = torch.tensor([2, 1, -1, 3], device="cuda", dtype=torch.int64)
        loc = torch.tensor([0, 3, 4], device="cuda", dtype=torch.int32)
        seq = torch.tensor([65, 1], device="cuda", dtype=torch.int32)
        pages = torch.tensor([[2, 7], [5, 6]], device="cuda", dtype=torch.int32)
        out = get_compressed_slot_mapping(4, slots, loc, seq, pages, 64, 1)
        self.assertEqual(out.tolist(), [190, 191, -1, 320])

    def test_bf12_runtime_tables_and_tile_caps(self):
        from b12x.gemm import bf12_csr_gemv as bf12
        from ml5_spark.projections import warm_bf12
        for n, dtype in ((512, torch.float32), (144, torch.bfloat16), (1024, torch.bfloat16)):
            x = torch.randn(16, 5632, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(n, 5632, device="cuda", dtype=torch.bfloat16)
            w[0, 0] = 1e-15
            packed = bf12.pack_bf12_csr_weight(w)
            self.assertTrue(torch.equal(bf12.unpack_bf12_csr_weight(packed).view(torch.int16), w.view(torch.int16)))
            model = torch.nn.Module()
            model.lm_head, model.logits_processor = torch.nn.Module(), SimpleNamespace(head_dtype=dtype)
            model.lm_head._bf12_csr_weight = packed
            model.lm_head._ml5_projection = (packed, n, dtype)
            warm_bf12(model)
            for rows in (3, 12):
                out = bf12.bf12_csr_gemv(x[:rows], packed, output_dtype=dtype, specialize_lut=False)
                torch.testing.assert_close(out.float(), x[:rows].float() @ w.float().T,
                                           atol=0.005, rtol=0.005 if dtype == torch.bfloat16 else 0.0001)

    def test_kernel_libraries_match_their_bindings(self):
        from ml5_spark import pager, sm121

        self.assertEqual(sm121.library().ml5_error_string(0), b"no error")
        self.assertGreater(pager.library().ml5_mailbox_bytes(), 0)

    def test_sparknet_adapter_and_proxy(self):
        from sparknet import oneshot
        from sparknet.integration import vllm as adapter
        from sparknet.oneshot._proxy import Layout, load

        self.assertTrue(callable(adapter.SparknetOneShotAllReduce))
        self.assertTrue(callable(oneshot.freeze_kernel_resolution) and callable(oneshot.wake_proxies))
        self.assertGreater(load().roce_abi_version(), 0)
        for world in (3, 4):
            layout = Layout(world, 262144)
            self.assertEqual((layout.slots, layout.flag_stride), (2, 128))

    def test_nccl_is_the_ring_build(self):
        import nvidia.nccl

        library = Path(nvidia.nccl.__path__[0], "lib/libnccl.so.2").read_bytes()
        self.assertIn(b"NCCL_SWITCHLESS_BIDIRECTIONAL", library)
        self.assertEqual(torch.cuda.nccl.version(), (2, 30, 7))  # PyTorch names the headers it was built with

    def test_tilelang_is_what_sparknet_needs(self):
        import tilelang

        self.assertEqual(tilelang.__version__.split("+")[0], "0.1.16")

    def test_b12x_has_the_kernels_we_enable(self):
        for name in (
            "moe.fused_moe", "gemm.mxfp8_linear", "gemm.blockscaled._mxfp8_tc_gemv", "gemm.bf12_csr_gemv", "sequence.gdp_prefill", "sequence.embedding",
            "attention.dsa_indexer.fp8_prefill_fused", "comm.roce", "preparation.session",
        ):
            importlib.import_module(f"b12x.{name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
