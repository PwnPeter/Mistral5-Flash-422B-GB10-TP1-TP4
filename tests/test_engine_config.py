"""vLLM's own parser and configuration, for a model with Flash's params on a DGX Spark, given what launch.sh passes to each rank."""

import argparse
import itertools
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/sparknet")]
import os  # noqa: E402

from ml5_spark import launch, pager  # noqa: E402

os.environ.update({name: value for name, value in launch.ENVIRONMENT.items() if name.startswith("VLLM_ML5_")})

import mistral_common  # noqa: E402
import spark  # noqa: E402
import torch  # noqa: E402
from ml5_spark import spatial  # noqa: E402
from vllm.config.compilation import decode_cudagraph_capture_max_tokens, decode_cudagraph_capture_shapes  # noqa: E402
from vllm.engine.arg_utils import EngineArgs  # noqa: E402
from vllm.entrypoints.common.cli_args import make_arg_parser  # noqa: E402
from vllm.model_executor.warmup import b12x_warmup  # noqa: E402
from vllm.utils.argparse_utils import FlexibleArgumentParser  # noqa: E402
from vllm.v1.worker import ubatch_utils  # noqa: E402


class Layer(torch.nn.Module):
    """One of b12x's layers. It has a kernel and a buffer for each power of two of tokens, made when they are first needed."""

    def __init__(self):
        super().__init__()
        self.b12x_warmup_provider, self.tokens = self, set()

    def get_b12x_warmup_unit(self, layer, token_counts, output_dtype):
        return spark.b12x.B12xWarmupUnit("MXFP8", id(self), lambda: self.tokens.update(token_counts))


class EngineConfigTest(unittest.TestCase):
    def configs(self, chosen: str, *options: str, reference: bool = False, mtp=None) -> list:
        """vLLM's configuration on each rank."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        shutil.copy(ROOT / "tests/fixtures/params.json", directory.name)
        shutil.copy(Path(mistral_common.__path__[0], "data/tekken_240911.json"), Path(directory.name, "tekken.json"))
        nodes, configs = launch.load_nodes(chosen), []
        args = argparse.Namespace(
            command="start", model_dir="/m", packs="/packs", port=launch.API_PORT, kv_gib=None, env=[], vllm=[*options], reference=reference, mtp=mtp
        )
        for node in nodes:
            command, env = launch.rank_command(nodes, node, args)
            self.assertEqual(int(env["ML5_MIN_FREE_GIB"]), {4: 16, 3: 10, 2: 12, 1: 12}[len(nodes)])
            self.assertEqual(env.get("VLLM_ML5_SHORT_PROFILE"), "1" if not reference else None)
            for key in ("TRUNK", "GDP", "LATENT"):
                self.assertEqual(env[f"VLLM_ML5_{key}"], "" if reference else "mxfp8")
            if len(nodes) > 2 and not reference:
                self.assertEqual(env["VLLM_ML5_STRANDS"], "1")
                self.assertEqual(env["VLLM_ML5_FUSE_MIXER"], "1")
                self.assertEqual(env["VLLM_ML5_OVERLAP_GATHER"], "2")
                self.assertEqual(env["VLLM_ML5_SP_MXFP8_QKV_AG"], "1")
                self.assertEqual(env["VLLM_ML5_SP_RESIDUAL"], "2048")
                self.assertEqual(env["VLLM_ML5_SP_MXFP8_AG"], "1")
                self.assertEqual(env["VLLM_ML5_SP_MXFP8_GDP_AG"], "1")
                self.assertEqual(env["VLLM_ML5_BATCH_SHORT"], "1")
                self.assertEqual(env["VLLM_ML5_ORDER_PREFILL"], "1")
                self.assertEqual(env["VLLM_ML5_MIN_DEPTH"], "2")
                self.assertEqual(env["VLLM_ML5_LANE_DEPTH"], "1" if len(nodes) == 4 else "0")
                self.assertEqual(env["VLLM_ML5_PACKED_VERIFY"], "1" if len(nodes) == 4 else "0")
                self.assertEqual(env["VLLM_ML5_DEPTH_COST"], {4: "0.12", 3: "0.14"}[len(nodes)])
                self.assertEqual(env["VLLM_ML5_ADAPTIVE_DEPTH"], "1" if mtp is None else "0")

                self.assertEqual((env["VLLM_ML5_FUSE_ROCE"], env["VLLM_ML5_BF12_PROJECTIONS"]), ("1", "1"))
            if len(nodes) == 2 and mtp is None:
                self.assertEqual((env["VLLM_ML5_LANE_DEPTH"], env["VLLM_ML5_PACKED_VERIFY"], env["VLLM_ML5_DEPTH_COST"]), ("1", "1", "0.2"))
                self.assertEqual(env["VLLM_ML5_DEPTH_EXPLORE"], "256")
            parsed = make_arg_parser(FlexibleArgumentParser()).parse_args(command[command.index("/model") :])
            self.assertEqual((parsed.headless, parsed.host), (node["rank"] > 0, None if node["rank"] else nodes[0]["management_ip"]))
            self.assertEqual(parsed.port, 8000 if node["rank"] else launch.API_PORT)
            parsed.model = directory.name
            configs.append(EngineArgs.from_cli_args(parsed).create_engine_config(headless=parsed.headless))
            parallel = configs[-1].parallel_config
            self.assertEqual((parallel.tensor_parallel_size, parallel.nnodes, parallel.node_rank), (len(nodes), len(nodes), node["rank"]))
            self.assertEqual((parallel.master_addr, parallel.master_port), (nodes[0]["management_ip"], launch.MASTER_PORT))
        return configs

    def check(self, chosen: str) -> None:
        few, tp = len(chosen) < 3, len(chosen)
        for config in self.configs(chosen):
            parallel, graphs, model = config.parallel_config, config.compilation_config, config.model_config
            self.assertFalse(parallel.enable_dbo)
            if tp > 1:
                self.assertEqual((parallel.dbo_schedule, parallel.dbo_prefill_token_threshold), ("all-reduce-overlap", {2: 2048, 3: 7744, 4: 12288}[tp]))
                self.assertGreater(parallel.dbo_decode_token_threshold, 16 * 4)
                if not few:
                    self.assertCountEqual(graphs.compile_sizes, [100, *(2**i for i in range(4, 14))])
                    self.assertFalse(ubatch_utils.check_ubatch_thresholds(parallel, launch.CHUNK[tp], False))
            self.assertEqual(config.cache_config.kv_cache_memory_bytes, launch.KV_GIB[tp] * 2**30)
            # vLLM wants this share of the memory free at its start. That is no more than what `check` asks for.
            least = launch.memory_plan(tp, argparse.Namespace(kv_gib=None, env=[], reference=False), available=0)
            self.assertLess(config.cache_config.gpu_memory_utilization * 121.6, sum(least.values()))
            self.assertEqual(model.max_model_len, launch.CONTEXT[tp])
            self.assertTrue(model.supports_multimodal_inputs)
            scheduler = config.scheduler_config
            self.assertEqual((scheduler.max_num_batched_tokens, scheduler.max_num_seqs), (launch.CHUNK[tp], launch.USERS[tp]))
            # Every batch of a decode step has its graph.
            lengths = config.get_decode_cudagraph_query_lens(config.uniform_decode_query_len)
            requests = graphs.decode_cudagraph_capture_request_sizes
            shapes = {(n, length) for n, length in decode_cudagraph_capture_shapes(requests, lengths, decode_cudagraph_capture_max_tokens(graphs))}
            for first, last, most in launch.DRAFTS[tp]:
                for n, drafts in itertools.product(range(first, last + 1), range(1, most + 1)):  # the depth controller has the choice
                    self.assertTrue(any(have >= n and length == drafts + 1 for have, length in shapes), (n, drafts, shapes))
            if few:  # and none is longer than the pager can serve
                sizes = {n * length for n, length in shapes} | {*graphs.prefill_cudagraph_capture_token_sizes}
                sizes |= {*config.get_draft_decode_cudagraph_request_sizes()}
                self.assertEqual(max(sizes), launch.STEP_TOKENS[tp])
                self.assertLessEqual(max(sizes), pager.STEP_TOKENS)

    def test_live_depth_buckets_for_both_transports(self):
        from ml5_spark import depth

        for chosen in ("abdc", "abd"):
            with mock.patch.multiple(depth, MIN_DEPTH=2, ENABLED=True, LANES=len(chosen) == 4):
                cfg = self.configs(chosen)[0]
                lengths = cfg.get_decode_cudagraph_query_lens(cfg.uniform_decode_query_len)
                self.assertEqual(
                    lengths,
                    {3: 16, 4: 15, 5: 1, 6: 1, 7: 2} if len(chosen) == 4 else {3: 8, 4: 8},
                )
                comp = cfg.compilation_config
                self.assertEqual(set(comp.prefill_cudagraph_capture_token_sizes), {1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 14, 16})
                sizes = comp.decode_cudagraph_capture_request_sizes
                self.assertEqual(set(sizes), {1, 2, 3, 4, 8, 16} if len(chosen) == 4 else {1, 2, 3, 4, 8})
                shapes = set(decode_cudagraph_capture_shapes(sizes, lengths, decode_cudagraph_capture_max_tokens(comp)))
                self.assertTrue({(n, q) for n in range(1, 5) for q in (3, 4)} <= shapes)
                self.assertFalse(any(q == 2 for _, q in shapes))

    def test_fixed_graph_ablations(self):
        for mtp in (0, 2, 3):
            config = self.configs("abd", mtp=mtp)[0]
            self.assertEqual(config.get_decode_cudagraph_query_lens(config.uniform_decode_query_len), {mtp + 1: 8})
            self.assertEqual(config.speculative_config is None, not mtp)

    def test_fixed_tp1_comparisons_fit_the_reduced_graph_grid(self):
        for mtp, users in ((2, 1), (2, 2), (3, 2)):
            cfg = self.configs("a", "--max-num-seqs", str(users), mtp=mtp)[0]
            self.assertEqual(cfg.get_decode_cudagraph_query_lens(cfg.uniform_decode_query_len), {mtp + 1: users})
            self.assertEqual(cfg.compilation_config.decode_cudagraph_capture_request_sizes, list(range(1, users + 1)))

    def test_first_request_invokes_the_pinned_vllm_wrappers_before_capture(self):
        from ml5_spark import warmup
        from vllm.model_executor.layers.mamba import checkpoint
        from vllm.v1.attention.backends.mla import indexer
        from vllm.v1.worker.gpu.sample import logprob

        work = (spark.SITE / "vllm/v1/worker/gpu_worker.py").read_text()
        self.assertLess(work.index("first_request(self.model_runner)"), work.index("warmup_kernels(self.model_runner"))
        for layout in ("a", "ca", "abd", "abdc"):
            cfg = self.configs(layout)[0]
            conv = torch.full((8, 6, 384 // len(layout)), 7., dtype=torch.bfloat16).transpose(1, 2)
            layer = SimpleNamespace(_conv_state_and_weight=lambda: (conv, conv),
                                    _checkpoint_exporter=checkpoint.MambaPrefillCheckpointExporter(state_len=3))
            runner = SimpleNamespace(device=torch.device("cpu"), vocab_size=cfg.model_config.get_vocab_size(),
                                     model=SimpleNamespace(modules=lambda: [layer]), vllm_config=cfg)
            with (mock.patch.object(type(indexer._BUILD_PREFILL_CHUNK_METADATA_KERNEL), "__call__", autospec=True) as meta,
                  mock.patch.object(logprob, "_fill_logprob_token_ids_kernel", mock.MagicMock()) as labels,
                  mock.patch.object(logprob, "_topk_log_softmax_kernel", mock.MagicMock()) as softmax,
                  mock.patch.object(logprob, "_ranks_kernel", mock.MagicMock()),
                  mock.patch.object(checkpoint, "store_cache_checkpoints_kernel", mock.MagicMock()) as store,
                  mock.patch.object(checkpoint.triton, "cdiv", lambda x, y: -(-x // y), create=True),
                  mock.patch.object(logprob.triton, "next_power_of_2", lambda n: 1 << (n - 1).bit_length(), create=True),
                  mock.patch.object(torch.cuda, "current_stream") as stream):
                warmup.first_request(runner)
                self.assertEqual(meta.call_count, 6)
                for kernel in (labels, softmax, store):
                    kernel.__getitem__.return_value.assert_called_once()
                self.assertEqual(labels.__getitem__.return_value.call_args.kwargs["PADDED_COLS"], 2)
                self.assertEqual(softmax.__getitem__.return_value.call_args.kwargs["TOPK_BLOCK_SIZE"], 4)
                target = store.__getitem__.return_value.call_args.args[1]
                self.assertNotEqual(target.data_ptr(), conv.data_ptr())
                stream.return_value.synchronize.assert_called_once()

    def test_fixed_single_draft_is_available_with_the_pager(self):
        for chosen in ("a", "ac"):
            cfg = self.configs(chosen, mtp=1)[0]
            self.assertEqual(cfg.speculative_config.num_speculative_tokens, 1)
            self.assertEqual(cfg.get_decode_cudagraph_query_lens(cfg.uniform_decode_query_len), {2: 4})

    def test_four(self):
        self.check("abdc")

    def test_three(self):
        self.check("bdc")

    def test_two(self):
        self.check("ca")

    def test_one(self):
        self.check("a")

    def test_no_prompt_waits_for_a_kernel_or_takes_more_memory(self):
        """vLLM has b12x prepare the longest step and those of its graphs. With what the launcher adds that is every power of
        two, for the layers of the target and of the drafter. And the experts that pass through the pager's waves have a kernel
        of their own for 77 to 127 tokens, by b12x's `plan_execution`."""
        for chosen in ("abdc", "bdc", "ca", "a"):
            config, target, drafter = self.configs(chosen)[0], Layer(), Layer()
            worker = SimpleNamespace(
                vllm_config=config, model_config=config.model_config, scheduler_config=config.scheduler_config,
                get_model=lambda: torch.nn.Sequential(target), get_draft_model=lambda: torch.nn.Sequential(drafter),  # noqa: B023
            )  # fmt: skip
            with mock.patch.object(torch.accelerator, "synchronize"):
                b12x_warmup.b12x_warmup(worker, config.compilation_config.cudagraph_capture_sizes)
            for layer in (target, drafter):
                with self.subTest(chosen, drafter=layer is drafter):
                    needed = {1 << (tokens - 1).bit_length() for tokens in range(1, launch.CHUNK[len(chosen)] + 1)}
                    self.assertEqual({1 << (tokens - 1).bit_length() for tokens in layer.tokens}, needed)
                    self.assertTrue(len(chosen) > 2 or any(77 <= tokens <= 127 for tokens in layer.tokens), sorted(layer.tokens))

    def test_compact_plans_cover_every_prompt_tail_before_serving(self):
        from vllm.model_executor.kernels.linear.mxfp8 import b12x

        for tp, outputs in ((3, (7552, 2432, 10752, 3328)), (4, (5632, 1792, 7680, 2560))):
            capacity = launch.CHUNK[tp]
            tails = [size % capacity for size in (6500, 25600, 51200, 96690)]
            wanted = {1 << i for i in range(11, capacity.bit_length())}
            for n in outputs:
                w = torch.empty((n, 5632), device="meta", dtype=torch.float8_e4m3fn)
                packed = SimpleNamespace(weight=SimpleNamespace(values=w, scale_mma=w),
                                         in_features=5632, padded_in_features=5632, out_features=n)
                layer = SimpleNamespace(_ml5_sp_gather=True, b12x_mxfp8_packed_weight=packed)
                prepared = set()
                launched = []

                def fixed(handle, values, weight, recipe, dtype, scales, *, expected_m):
                    self.assertIs(weight, w)
                    self.assertEqual((handle, recipe, dtype), (0, "mxfp8", torch.bfloat16))
                    self.assertEqual((values.shape, scales.shape), ((expected_m, 5632), (expected_m, 176)))
                    self.assertEqual((values.dtype, scales.dtype), (torch.float8_e4m3fn, torch.uint8))
                    return SimpleNamespace(handle=expected_m, prepared=None, request=lambda **kw: expected_m)

                def mm(source, weight, *, expected_m, **kwargs):
                    if isinstance(source, tuple):
                        self.assertIn(expected_m, prepared)
                        launched.append(expected_m)

                with (mock.patch.dict(sys.modules, {
                        "b12x.gemm.blockscaled._linear": SimpleNamespace(_fixed_plan=fixed),
                        "b12x.preparation": SimpleNamespace(PreparedCall=object, prepare_default=prepared.add)}),
                      mock.patch.object(b12x, "current_stream", return_value=SimpleNamespace(cuda_stream=1)),
                      mock.patch.object(b12x, "_import_b12x_mxfp8", return_value=SimpleNamespace(mm=mm))):
                    b12x.B12xMxfp8LinearKernel.get_b12x_warmup_unit(
                        object(), layer, (16, *wanted, *tails), torch.bfloat16
                    ).compile()
                self.assertEqual(launched, sorted(wanted))
                self.assertTrue(all(t < 2048 or (1 << (t - 1).bit_length()) in prepared for t in tails))

    def test_local_sum_is_before_the_collective_even_on_fallback(self):
        from vllm.models.mistral.mistral_large5.nvidia import wide_residual as wide, prefetch
        from ml5_spark import sm121

        streams = torch.zeros((3, 3 * 5632), dtype=torch.bfloat16)
        shared = torch.ones((3, 5632), dtype=torch.bfloat16)
        routed = torch.full_like(shared, 0.00390625)
        logit = torch.zeros(3)
        args = (streams, shared, routed, logit, logit, 0.1, logit, shared[0], 1e-6,
                True, False, None, None, 0., False, False)
        with (mock.patch.object(sm121, "WIDE", True), mock.patch.object(sm121, "FUSE_ROCE", True),
              mock.patch.object(wide, "current_stream"), mock.patch.object(sm121, "wide_write_read_rms_norm") as write,
              mock.patch.object(sm121, "can_fuse") as slot, mock.patch.object(sm121, "reduce_wide") as fused,
              mock.patch.object(prefetch, "begin_prefetch"), mock.patch.object(prefetch, "end_prefetch"),
              mock.patch.object(prefetch, "_prefetch_all_reduce", return_value=shared) as reduce):
            slot.return_value = True
            wide._fused_wide_write_read_rms_norm(*args, reduce_window=3, pre_add=True)
            self.assertTrue(fused.call_args.kwargs["pre_add"])
            self.assertIs(fused.call_args.args[3], routed)
            reduce.assert_not_called()
            slot.return_value = False
            wide._fused_wide_write_read_rms_norm(*args, reduce_window=3, pre_add=True)
            self.assertTrue(torch.equal(reduce.call_args.args[0], shared + routed))
            self.assertIsNone(write.call_args.args[3])
            wide._fused_wide_write_read_rms_norm(*args, reduce_window=3)
            self.assertIs(reduce.call_args.args[0], shared)
            self.assertIs(write.call_args.args[3], routed)

    def test_strands_runs_after_both_models_are_warm_and_obeys_the_switch(self):
        from ml5_spark import strands
        from vllm.distributed import parallel_state

        for chosen in ("abdc", "abd"):
            config = self.configs(chosen)[0]
            target, draft = Layer(), Layer()
            group = spark.Group(len(chosen))
            worker = SimpleNamespace(
                vllm_config=config, model_config=config.model_config, scheduler_config=config.scheduler_config,
                get_model=lambda: target, get_draft_model=lambda: draft,
            )
            def prepare(models, comm):
                self.assertEqual(models, [target, draft])
                self.assertIs(comm, group)
                self.assertTrue(target.tokens and target.tokens == draft.tokens)
                probe.assert_called_once_with(target, group)
                qkv.assert_called_once_with(target, group)
                select.assert_called_once_with("cublaslt")
                self.assertEqual(matmul.allow_bf16_reduced_precision_reduction, (False, False))

            with (mock.patch.object(torch.accelerator, "synchronize"),
                  mock.patch.object(torch.backends.cuda, "matmul") as matmul,
                  mock.patch.object(torch.backends.cuda, "preferred_blas_library") as select,
                  mock.patch.object(parallel_state, "_TP", group),
                  mock.patch.object(spatial, "prepare_gdp") as probe,
                  mock.patch.object(spatial, "prepare_qkv") as qkv,
                  mock.patch.object(strands, "prepare", side_effect=prepare) as calibrate):
                def check_order(library):
                    self.assertEqual(library, "cublaslt")
                    self.assertIsNone(matmul.allow_bf16_reduced_precision_reduction)

                select.side_effect = check_order
                matmul.allow_bf16_reduced_precision_reduction = None
                for flag in ("0", "1"):
                    with mock.patch.dict(os.environ, VLLM_ML5_STRANDS=flag, VLLM_ML5_ORDER_PREFILL="0",
                                         VLLM_ML5_SP_MXFP8_GDP_AG=flag, VLLM_ML5_SP_MXFP8_QKV_AG=flag):
                        b12x_warmup.b12x_warmup(worker, config.compilation_config.cudagraph_capture_sizes)
                    self.assertEqual(calibrate.call_count, int(flag))
                    self.assertEqual(probe.call_count, int(flag))
                    self.assertEqual(qkv.call_count, int(flag))

    def test_the_reference_neither_drafts_nor_cuts_prompts(self):
        for config in self.configs("abdc", reference=True) + self.configs("bdc", reference=True):
            self.assertEqual((config.speculative_config, config.parallel_config.enable_dbo), (None, False))

    def test_the_user_can_switch_the_overlap_off(self):
        self.assertEqual({config.parallel_config.enable_dbo for config in self.configs("ab", "--no-enable-dbo")}, {False})

    def test_resident_dbo_is_opt_in(self):
        for chosen in ("abdc", "cab"):
            for cfg in self.configs(chosen, "--enable-dbo"):
                self.assertTrue(cfg.parallel_config.enable_dbo)
                self.assertEqual(cfg.parallel_config.dbo_schedule, "all-reduce-overlap")
                parallel, tp = cfg.parallel_config, len(chosen)
                split = ubatch_utils.check_ubatch_thresholds
                self.assertFalse(split(parallel, 6500, False))
                self.assertFalse(split(parallel, parallel.dbo_prefill_token_threshold - 1, False))
                self.assertTrue(split(parallel, parallel.dbo_prefill_token_threshold, False))
                self.assertTrue(split(parallel, launch.CHUNK[tp], False))
                self.assertFalse(split(parallel, 64, True))

    def test_a_cut_prompt_computes_on_the_whole_gpu(self):
        """vLLM would take 20 of 48 SMs from DeepGEMM's kernels, for all-to-alls that there are none of here."""
        parallel = self.configs("ab", "--enable-dbo")[0].parallel_config
        with (
            mock.patch.dict(os.environ, launch.ENVIRONMENT), mock.patch.object(ubatch_utils, "has_deep_gemm", lambda: True),
            mock.patch.object(ubatch_utils, "deep_gemm_set_num_sms") as left, ubatch_utils.create_sm_control_context(parallel),
        ):  # fmt: skip
            left.assert_not_called()


if __name__ == "__main__":
    unittest.main()
