"""Steps of vLLM's own scheduler and model runner, as the engine sets them up on a Spark.

Wave 1's engine answered HTTP 500 to the first long prompt with `--enable-dbo`: its prefix-cache checkpoints were asserted
away. Here the real scheduler asks for them, and the real runner cuts the step."""

import dataclasses
import importlib
import os
import sys
import unittest
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest import mock

import runner
import spark
import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.models.mistral.mistral_large5.nvidia import gdp, sparse_mqa
from vllm.platforms import current_platform
from vllm.v1.executor.multiproc_executor import WorkerProc
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu import model_runner, ubatch_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CudaGraphManager
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import SpeculatorCudaGraphManager

from ml5_spark import depth


def prompt(length: int, seed: int = 7) -> list[int]:
    return [i * seed % 262000 for i in range(length)]


def copies(metadata, name: str = "") -> dict[str, torch.Tensor]:
    """All tensors in a layer's metadata, as they are now."""
    if isinstance(metadata, torch.Tensor):
        return {name: metadata.clone()}
    if not dataclasses.is_dataclass(metadata):
        return {}
    parts = [copies(getattr(metadata, field.name), f"{name}.{field.name}") for field in dataclasses.fields(metadata)]
    return {key: tensor for part in parts for key, tensor in part.items()}


class PrefillInHalves(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = runner.Engine()
        cls.mixers = runner.mixers(cls.engine)

    def setUp(self):
        self.engine.clear()

    def checkpoints(self, half) -> list[list[tuple[int, int]]]:
        """For each mixer the (offset, block) of every row that has a checkpoint in this half."""
        found = []
        for name in self.mixers:
            stored = half.attn_metadata[name].checkpoint
            rows = zip(stored.offsets, stored.state_indices.tolist()) if stored else ()
            found.append([(offset, block) for offset, block in rows if offset])
        return found

    def test_a_long_prompt_takes_one_step_of_two_halves_and_keeps_its_checkpoint(self):
        self.engine.add("long", prompt(5834))
        plan, halves = self.engine.step()
        self.assertEqual(plan.num_scheduled_tokens, {"long": 5834})  # all of it, not 5760 and then 74
        blocks = [plan.mamba_prefill_checkpoints[group]["long"] for group in sorted(plan.mamba_prefill_checkpoints)]
        self.assertEqual([offset for offset, _ in blocks], [5760] * len(self.mixers))
        first, second = (s.token_slice for s in halves.slices)
        self.assertEqual((first.start, first.stop, second.stop), (0, second.start, 5834))
        self.assertEqual(first.stop, 2880)  # the last chunk of 64 before the middle: what comes after is still on the grid
        self.assertEqual(self.checkpoints(halves.forward_contexts[0]), [[], []])
        self.assertEqual(self.checkpoints(halves.forward_contexts[1]), [[(5760 - 2880, block)] for _, block in blocks])

    def test_every_checkpoint_goes_to_the_half_that_has_its_token(self):
        self.engine.add("short", prompt(700, 11))
        self.engine.add("middle", prompt(3000, 13))
        self.engine.add("long", prompt(4500, 17))
        plan, halves = self.engine.step()
        self.assertEqual(plan.num_scheduled_tokens, {"short": 700, "middle": 3000, "long": 4500})
        cut = halves.slices[1].token_slice.start
        self.assertEqual((cut - 3700) % 64, 0)  # in the long one, on its grid
        self.assertLess(abs(cut - 8200 / 2), 64)
        self.assertEqual([s.request_slice for s in halves.slices], [slice(0, 3), slice(2, 3)])
        blocks = [plan.mamba_prefill_checkpoints[group] for group in sorted(plan.mamba_prefill_checkpoints)]
        first, second = (self.checkpoints(half) for half in halves.forward_contexts)
        self.assertEqual(first, [[(640, rows["short"][1]), (2560, rows["middle"][1])] for rows in blocks])
        self.assertEqual(second, [[(4480 - (cut - 3700), rows["long"][1])] for rows in blocks])

    def test_a_cut_never_falls_on_a_checkpoint(self):
        """It would be the state after the first half's last token, which only some kernels can export."""
        self.engine.add("a", prompt(1000, 19))
        self.engine.add("b", prompt(1290, 23))  # the middle of the step is its token 1285, and its checkpoint at 1280
        self.engine.add("c", prompt(2280, 29))
        plan, halves = self.engine.step()
        self.assertEqual([rows["b"][0] for rows in plan.mamba_prefill_checkpoints.values()], [1280, 1280])
        self.assertEqual(halves.slices[1].token_slice.start, 1000 + 1280 - 64)
        self.assertEqual([rows[0][0] for rows in self.checkpoints(halves.forward_contexts[1])], [64, 64])

    def test_a_step_that_cannot_be_cut_runs_whole(self):
        for error in (AssertionError("a case nobody thought of"), KeyError("layer"), NotImplementedError("not for this one")):
            self.engine.clear()
            self.engine.add("long", prompt(5834))
            broken = mock.patch.object(ubatch_utils, "_slice_input_batch", side_effect=error)
            with self.subTest(repr(error)), broken, self.assertLogs(model_runner.logger, "ERROR") as logs:
                plan, halves = self.engine.step()
            self.assertEqual((plan.num_scheduled_tokens, halves), ({"long": 5834}, None))
            self.assertIn("runs whole", logs.output[0])
            whole = self.engine.runner.execute_model_state
            self.assertEqual(whole.hidden_states.shape[0], 5834)
            self.assertIsNotNone(whole.attn_metadata[self.mixers[0]].checkpoint)

    def test_no_spark_runs_a_step_whole_alone(self):
        """The others would wait for its half of the all-reduces. Its process ends instead, see `AnErrorOnOneSpark`."""
        for error in (torch.OutOfMemoryError("full"), RuntimeError("CUDA error: an illegal instruction"), OSError("no space for a kernel")):
            self.engine.clear()
            self.engine.add("long", prompt(5834))
            with self.subTest(repr(error)), mock.patch.object(ubatch_utils, "_slice_input_batch", side_effect=error):
                self.assertRaises(type(error), self.engine.step)


class PagedGather(unittest.TestCase):
    def test_up_to_four_prompts_read_pages_then_fall_back_to_the_row_mapping(self):
        pages = torch.tensor([[2, 0, -1], [1, 3, -1], [3, 0, -1], [0, 2, -1], [1, 2, -1]], dtype=torch.int32)[:, :2]
        kv = torch.zeros(4, 1, 72, 528, dtype=torch.uint8)[:, :, :64]
        query = torch.zeros(2, 8, 256)
        work = torch.empty(200, 1, 512, dtype=torch.bfloat16)
        layer = SimpleNamespace(topk_indices_buffer=torch.zeros(2, 2048, dtype=torch.int32))
        converted = (layer.topk_indices_buffer, torch.ones(2, dtype=torch.int32))
        workspace = mock.Mock()
        workspace.get_simultaneous.return_value = (work,)
        for n in range(1, 6):
            lens = torch.tensor([70, 65, 21, 32, 1][:n], dtype=torch.int32)
            starts = lens.cumsum(0, dtype=torch.int32) - lens
            chunk = sparse_mqa.SparseMQAPrefillChunk(slice(2), slice(n), pages[:n],
                lens, starts, int(lens.sum()))
            prefill = sparse_mqa.SparseMQAPrefill(torch.zeros(2), chunk.workspace_starts, [chunk])
            metadata = sparse_mqa.SparseMQAMetadata(2, pages, torch.zeros(2), torch.zeros(2), prefill=prefill)
            gather = mock.Mock(side_effect=lambda cache, ids, out, **kw: out)
            impl = SimpleNamespace(dcp_world_size=1, workspace_spec=None, dequantize_rows=gather,
                                   prefill_kernel=mock.Mock(), scale=1.0)
            with mock.patch.multiple(sparse_mqa, current_workspace_manager=lambda: workspace,
                                     triton_sparse_mqa_fp8_gather_bf16=gather,
                                     triton_convert_req_index_to_global_index=lambda *a, **k: converted):
                sparse_mqa.SparseMQAImpl.forward(impl, layer, query, None, None, kv, metadata, query)
            _, ids, out = gather.call_args.args
            self.assertEqual(len(out), chunk.num_rows)
            expected = sparse_mqa._workspace_rows(chunk, 64, 72)
            if n <= 4:
                self.assertIsNone(chunk.rows)
                actual = gather.call_args.kwargs
                self.assertEqual((actual["page_size"], actual["page_stride"]), (64, 72))
                self.assertIs(actual["starts"], None if n == 1 else starts)
                pos = torch.arange(len(out))
                req = torch.searchsorted(starts, pos, right=True) - 1
                pos -= starts[req]
                ids = ids.view(n, -1)[req, pos // 64] * 72 + pos % 64
            else:
                self.assertIs(ids, chunk.rows)
                self.assertFalse(gather.call_args.kwargs)
            self.assertTrue(torch.equal(ids, expected))


class Drafting(unittest.TestCase):
    """Wave 1's log: "MISTRAL_SPARSE_MQA cannot update draft decode metadata in place", so that every draft began with
    vLLM building it anew, and none of the drafts could share a CUDA graph."""

    CONFIG = {"method": "mtp", "num_speculative_tokens": 3, "num_speculative_tokens_per_batch_size": [[1, 3, 3], [4, 4, 2]]}

    @classmethod
    def setUpClass(cls):
        cls.engine = runner.Engine(overlap=False, speculative_config=cls.CONFIG)
        cls.speculator = cls.engine.runner.speculator

    def test_the_metadata_is_built_once_for_all_drafts(self):
        self.engine.add("a", prompt(100))
        self.engine.add("b", prompt(200, 11))
        self.engine.step()
        # The first of the three drafts comes with the prompts.
        self.assertEqual(self.engine.draft(), {"_build_attn_metadata": 1, "_update_draft_decode_metadata": 2, "_decode": 2})

    def test_one_graph_has_all_drafts_of_a_step(self):
        captures = []
        capture = lambda decode, *args, **options: captures.append((decode.__name__, options["specialize_spec_tokens"]))  # noqa: E731
        with self.engine.here(), mock.patch.multiple(
            self.speculator, decode_cudagraph_manager=mock.Mock(capture=capture), prefill_cudagraph_manager=mock.MagicMock(use_breakable_cg=False)
        ):  # fmt: skip
            self.speculator.capture()
        self.assertEqual(captures, [("_fused_multi_step_decode", True)])  # one for each number of drafts, that is

    def test_the_drafts_of_every_depth_have_a_graph(self):
        """The depth controller may choose 2, which no number of users has in three Sparks' schedule."""
        captured, config = [], self.engine.config
        captures = lambda manager, *_: captured.extend(desc.num_speculative_tokens for descs in manager._capture_descs.values() for desc in descs)  # noqa: E731
        with (
            self.engine.here(), mock.patch.object(depth, "ENABLED", True), mock.patch.object(CudaGraphManager, "capture", captures),
            mock.patch.object(config.speculative_config, "num_speculative_tokens_per_batch_size", [[1, 4, 3]]),
        ):  # fmt: skip
            manager = SpeculatorCudaGraphManager(config, torch.device("cpu"), CUDAGraphMode.FULL_DECODE_ONLY, {1: 4}, decode_request_sizes=[1, 4])
            manager.capture(*[None] * 6, specialize_spec_tokens=True)
        self.assertEqual(sorted(captured), [2, 2, 3, 3])

    def test_two_drafts_run_only_one_incremental_pass(self):
        engine = runner.Engine(overlap=False, speculative_config=self.CONFIG)
        engine.add("depth-two", prompt(100, 5))
        engine.step()
        state = engine.runner.execute_model_state
        engine.runner.execute_model_state = state._replace(num_spec_tokens_to_schedule=2)
        self.assertEqual(engine.draft(), {"_build_attn_metadata": 1, "_update_draft_decode_metadata": 1, "_decode": 1})

    def test_a_single_draft_takes_no_pass_of_its_own(self):
        self.engine.add("c", prompt(100, 5))
        self.engine.step()
        self.engine.runner.execute_model_state = self.engine.runner.execute_model_state._replace(num_spec_tokens_to_schedule=1)
        self.assertEqual(self.engine.draft(), {})

    def test_variable_verification_keeps_gdp_and_logit_offsets_together(self):
        from itertools import accumulate
        from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput

        with mock.patch.multiple(depth, ENABLED=True, MIN_DEPTH=1, LANES=True, PACKED=True):
            config = dict(self.CONFIG, num_speculative_tokens_per_batch_size=[[1, 4, 3]])
            engine = runner.Engine(overlap=False, speculative_config=config)
            for i in range(4):
                engine.add(str(i), prompt(48 + i, 5 + i), max_tokens=200)
            plan, _ = engine.step()
            engine.draft()
            ids = list(plan.num_scheduled_tokens)
            scheduler = engine.scheduler
            scheduler.update_from_output(plan, ModelRunnerOutput(
                req_ids=ids, sampled_token_ids=[[7] for _ in ids], logprobs=None,
                prompt_logprobs_dict={}, pooler_output=[],
            ))
            scheduler.update_draft_token_ids(DraftTokenIds(ids, [[3, 4, 5] for _ in ids]))
            scheduler.depth_controller.trim = {"0", "2"}
            plan, _ = engine.step()
            state = engine.runner.execute_model_state
            batch = state.input_batch
            self.assertEqual(plan.num_scheduled_tokens, {"0": 2, "1": 4, "2": 2, "3": 4})
            self.assertEqual((batch.num_tokens, batch.num_draft_tokens), (12, 8))
            # The runner sorts requests. Every consumer must use that same permutation.
            offsets = list(accumulate((plan.num_scheduled_tokens[r] for r in batch.req_ids), initial=0))
            self.assertEqual(batch.query_start_loc_np[:5].tolist(), offsets)
            self.assertEqual(batch.cu_num_logits_np.tolist(), offsets)
            gdp = [m.spec_query_start_loc for m in state.attn_metadata.values() if getattr(m, "spec_query_start_loc", None) is not None]
            self.assertTrue(gdp)
            for starts in gdp:
                self.assertEqual(starts[:5].tolist(), offsets)

    def test_every_draft_finds_what_a_build_of_its_own_would_give_it(self):
        """A graph reads the buffers of its capture at every replay, and other steps have used them since. A draft that
        still has their numbers writes into blocks that are other requests' by now."""
        sizes = mock.patch.object(type(current_platform), "get_decode_cudagraph_capture_grid", lambda _, most: [1, most])
        with sizes:  # so that three requests take the graph for four
            engine = runner.Engine(speculative_config=self.CONFIG)
        decode, passes, stale = type(self.speculator)._decode, [], []

        def capture(manager, prepare, *_, **__):  # a graph is what was captured, run again with the same tensors
            manager.graphs = {desc: prepare(desc) for desc in manager._capture_descs[CUDAGraphMode.FULL]}
            manager._graphs_captured = True

        def compared(speculator, rows, tokens, metadata, *args):
            users = len(plan.num_scheduled_tokens)
            found = {layer: copies(x) for layer, x in metadata.items()}
            shape = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=rows, num_reqs=rows)
            own = speculator._build_uniform_attn_metadata(shape, users, 1, speculator.input_buffers.seq_lens, 0)
            for layer in own:
                for name, right in copies(own[layer]).items():
                    n = rows if name == ".slot_mapping" else users  # also for the graph's empty rows: they must write nowhere
                    if not torch.equal(found[layer][name][:n], right[:n]):
                        stale.append((len(passes), layer + name, found[layer][name][:n].tolist(), right[:n].tolist()))
            passes.append((users, rows, *(x[".slot_mapping"][:users].min().item() >= 0 for x in found.values())))
            return decode(speculator, rows, tokens, metadata, *args)

        graphs = mock.patch.multiple(CudaGraphManager, capture=capture, run_fullgraph=lambda manager, shape: manager.graphs[shape](CUDAGraphMode.FULL))
        with graphs, mock.patch.object(type(self.speculator), "_decode", compared):
            with engine.here():
                engine.runner.speculator.capture()
            for requests in ({"short": 100}, {"long": 5834}, {"a": 700, "b": 90, "c": 40}):  # the second is cut in two
                for i, (name, length) in enumerate(requests.items()):
                    engine.add(name, prompt(length, 11 + i))
                plan, _ = engine.step()
                engine.draft()
                engine.clear()  # their blocks are free for the next
        self.assertEqual(stale, [])
        self.assertEqual(passes, [(1, 1, True, True)] * 4 + [(3, 4, True, True)] * 2)

    def test_the_update_restores_what_a_prompt_left_in_the_buffers(self):
        """The graph reads the same buffers at every replay, and prompts use them in between."""
        (group,) = (g for groups in self.speculator.attn_groups for g in groups if g.backend.get_name() == "MISTRAL_SPARSE_MQA")
        builder = group.get_metadata_builder()
        rows = torch.arange(4, dtype=torch.int32)
        metadata = sparse_mqa.SparseMQAMetadata(4, rows.view(4, 1), rows.long(), builder.token_to_req_buffer[:4])
        builder.token_to_req_buffer.fill_(0)  # a prompt of the first request
        group.update_draft_decode_metadata({name: metadata for name in group.layer_names})
        self.assertEqual(builder.token_to_req_buffer[:5].tolist(), [0, 1, 2, 3, 0])


class OutputHead(unittest.TestCase):
    """Wave 1 kept the checkpoint's BF16 head beside its lossless BF12 copy, and packed that in the middle of the warm-up."""

    def setUp(self):
        b12x, gemm, package = (ModuleType(name) for name in ("b12x", "b12x.gemm", "b12x.gemm.bf12_csr_gemv"))
        gemm.bf12_csr_gemv = package
        for module in (b12x, gemm, package):  # `patch.dict` would also forget what vLLM imports meanwhile
            sys.modules[module.__name__] = module
            self.addCleanup(sys.modules.pop, module.__name__)
        exec((spark.SITE / "flashinfer/experimental/b12x/gemm/bf12_csr_gemv/_weight.py").read_text(), package.__dict__)
        self.compiled, self.launched = set(), []

        def product(x, weight, *, output_dtype, specialize_lut):  # what b12x's kernel is for, on a machine without it
            self.launched.append(len(x))
            return torch.nn.functional.linear(x, package.unpack_bf12_csr_weight(weight)).to(output_dtype)

        package.is_supported, package.bf12_csr_gemv = lambda device: True, product
        package.compile_bf12_csr_gemv = lambda n, k, rows, dtype, **_: self.compiled.add((n, k, rows, dtype))
        self.enterContext(mock.patch.dict(os.environ, VLLM_ML5_LM_HEAD_BF12="1"))

    def engine(self) -> runner.Engine:
        self.enterContext(mock.patch.dict(runner.SMALL, dim=128))
        build = runner._model

        def with_a_real_head(config, model_config):
            model = build(config, model_config)
            if hasattr(model, "get_language_model"):
                head = model.get_language_model().lm_head
                weight = torch.randn(head.weight.shape, generator=torch.Generator().manual_seed(1)) / 50
                head.weight = torch.nn.Parameter(weight.to(torch.bfloat16), requires_grad=False)
            return model

        self.enterContext(mock.patch.object(runner, "_model", with_a_real_head))
        return runner.Engine(overlap=False)

    def test_it_is_in_memory_once_and_every_use_finds_it(self):
        heads, packed_when_emptied = [], []
        load = model_runner.GPUModelRunner.load_model

        def watched_load(self, *args, model, **kwargs):
            heads.append(model.get_language_model().lm_head)
            empty = lambda: packed_when_emptied.append(heads[0].weight is None)  # noqa: E731
            with mock.patch.object(torch.accelerator, "empty_cache", empty):
                load(self, *args, model=model, **kwargs)

        self.enterContext(mock.patch.object(model_runner.GPUModelRunner, "load_model", watched_load))
        engine = self.engine()
        model = engine.runner.model.get_language_model()
        whole = engine.head_for_drafter  # which makes its own heads of it, and so comes first
        self.assertEqual((whole.dtype, whole.shape), (torch.bfloat16, (131072, 128)))  # one of two Sparks'
        self.assertIsNone(model.lm_head.weight)
        self.assertEqual(packed_when_emptied[-1:], [True], "what the packing took must be given back")
        self.assertEqual({rows for *_, rows, _ in self.compiled}, {8, 16, 32, 64, 128})  # before any CUDA graph is captured
        with engine.here():
            for rows in (1, 3, 128, 129, 700):  # a prompt's log probabilities need one for each of its tokens
                hidden = torch.randn(rows, 128, generator=torch.Generator().manual_seed(rows)).to(torch.bfloat16)
                self.assertTrue(torch.equal(model.compute_logits_local(hidden), torch.nn.functional.linear(hidden, whole).float()))
            self.assertEqual(model.compute_logits_local(hidden[:0]).shape, (0, 131072))
        self.assertEqual({(*size, dtype) for *size, _, dtype in self.compiled}, {(131072, 128, torch.float32)})
        self.assertEqual(self.launched, [1, 3, 128, 129, 700, 0])

    def test_serving_warmup_exercises_all_five_head_caps(self):
        from ml5_spark.projections import warm_bf12

        model = self.engine().runner.model
        warm_bf12(model)
        self.assertEqual(self.launched, [3, 12, 24, 48, 96])

    def test_only_short_batches_use_lossless_projection_payloads(self):
        from ml5_spark import projections
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod

        class Linear(torch.nn.Linear):
            quant_method = UnquantizedLinearMethod()
            def forward(self, x):
                y = super().forward(x)
                return (y.float() if self.out_features == 512 else y), None

        model = torch.nn.Module()
        model.mlp, model.indexer, model.self_attn = (torch.nn.Module() for _ in range(3))
        model.mlp.gate = Linear(128, 512, False, dtype=torch.bfloat16)
        model.indexer.wk_weights_proj = Linear(128, 136, False, dtype=torch.bfloat16)
        model.indexer.wq_b = Linear(128, 128, False, dtype=torch.float32)
        model.self_attn.w_decay_beta = Linear(128, 40, False, dtype=torch.bfloat16)
        model = torch.nn.Sequential(model)
        with mock.patch.dict(os.environ, VLLM_ML5_BF12_PROJECTIONS="1"):
            projections.prepare(model)
        self.assertFalse(hasattr(model[0].indexer.wq_b, "_ml5_projection"))
        self.assertTrue(hasattr(model[0].self_attn.w_decay_beta, "_ml5_planes"))
        self.assertEqual({(n, rows) for n, _, rows, _ in self.compiled}, {(n, m) for n in (144, 512) for m in (8, 16)})
        for layer in (model[0].mlp.gate, model[0].indexer.wk_weights_proj):
            for m in (3, 16, 17, 128):
                x = torch.randn(m, 128).bfloat16()
                actual = projections.project(layer, x)
                self.assertTrue(torch.equal(actual.float(), layer(x)[0].float()))
                self.assertEqual(actual.dtype, torch.float32 if layer is model[0].mlp.gate else torch.bfloat16)
        self.assertEqual(self.launched, [3, 16, 3, 16])
        self.launched.clear()
        projections.warm_bf12(model)
        self.assertEqual(self.launched, [3, 12, 3, 12])

    def test_the_reference_keeps_the_checkpoint_s(self):
        os.environ["VLLM_ML5_LM_HEAD_BF12"] = "0"
        engine = self.engine()
        self.assertIs(engine.runner.model.get_language_model().lm_head.weight, engine.head_for_drafter)


class B12xPrefill(unittest.TestCase):
    """The delta rule's kernel for prompts, as vLLM's mixer calls it: b12x's own reference stands in for it."""

    HEADS, UPDATES, NULL = 2, 3, 0

    def setUp(self):
        packages = {name: ModuleType(name) for name in ("b12x", "b12x.sequence", "b12x.preparation", "b12x.preparation.types")}
        for name, package in packages.items():
            package.__path__ = [str(spark.SITE / "flashinfer/experimental" / name.replace(".", "/"))]
        self.enterContext(mock.patch.dict(sys.modules, packages))
        self.reference = importlib.import_module("b12x.sequence.gdp_prefill.reference")
        packages["b12x.preparation.types"].PreparedCall = lambda run: run
        packages["b12x.preparation"].PreparationSession = lambda **_: SimpleNamespace(prepare=self.prepare, state="OPEN")
        packages["b12x.sequence"].gdp_prefill = SimpleNamespace(
            Caps=lambda **caps: SimpleNamespace(**caps), invocation_from_tensors=lambda **_: "types", run=self.run_reference,
            plan=lambda caps, invocation: SimpleNamespace(caps=caps, request=lambda name, prepare_call: (caps, prepare_call)),
            bind=lambda plan, **tensors: (plan.caps, tensors),
        )  # fmt: skip
        self.enterContext(mock.patch.dict(gdp._B12X_GDP_PREFILL_CACHE, clear=True))
        self.enterContext(mock.patch.dict(gdp._B12X_GDP_PREFILL_SESSIONS, clear=True))
        self.compiled = []

    def prepare(self, requests):
        """b12x compiles the kernel while it runs the call that it is prepared with."""
        for caps, prepare_call in requests:
            self.compiled.append(caps.checkpoint_export)
            layout = SimpleNamespace(scratch_specs=lambda: [SimpleNamespace(shape=(1,), dtype=torch.uint8, device="cpu")])
            prepare_call(SimpleNamespace(layout=layout, bind=lambda **tensors: (caps, tensors), run=lambda binding: None))

    def run_reference(self, binding, *, decay_lower_bound, max_live_tokens, max_live_seqs):
        caps, tensors = binding
        self.assertEqual("checkpoint_offsets" in tensors, caps.checkpoint_export)  # b12x refuses one without the other
        tensors = {name: tensor for name, tensor in tensors.items() if name != "scratch"}
        self.reference.prefill_gdp(**tensors, null_state_index=caps.null_state_index, decay_lower_bound=decay_lower_bound)

    def prefill(self, lengths, *, stop=None, checkpoints=None, exports=True):
        """The outputs and the pool of states after prompts of these lengths, the last of which stops at `stop` tokens.
        `checkpoints` are the (offset, slot) of the rows that vLLM's metadata has: a decode, then the prompts."""
        draw = torch.Generator().manual_seed(3)
        tokens, heads = sum(lengths), self.HEADS
        inputs = [torch.randn(tokens, heads, *shape, generator=draw).to(torch.bfloat16) for shape in ((128,), (3, 128), (3, 64), (), (3,))]
        rates = torch.randn(heads, generator=draw), torch.randn(heads, generator=draw)
        states = torch.randn(8, heads, 64, 128, generator=draw)
        if stop is not None:
            lengths = [*lengths[:-1], stop]
            inputs = [x[: sum(lengths)] for x in inputs]
        starts = torch.tensor([0, *lengths]).cumsum(0)
        out = torch.zeros(sum(lengths), heads, 64, dtype=torch.bfloat16)
        slots, resumed = torch.arange(1, len(lengths) + 1, dtype=torch.int32), torch.arange(len(lengths)) % 2 == 0
        checkpoint = checkpoints and MambaPrefillCheckpointMetadata(
            *(torch.tensor(column, dtype=torch.int32) for column in zip(*checkpoints)), [offset for offset, _ in checkpoints], [1, *lengths]
        )
        gdp._run_b12x_gdp_prefill(*inputs, *rates, -5.0, states, slots, resumed, starts, out, exports, checkpoint)
        return out, states

    def test_a_checkpoint_is_the_state_after_its_tokens(self):
        out, states = self.prefill([40, 100])
        kept, with_checkpoint = self.prefill([40, 100], checkpoints=[(0, self.NULL), (0, self.NULL), (64, 7)])
        _, stopped = self.prefill([40, 100], stop=64)
        self.assertTrue(torch.equal(with_checkpoint[7], stopped[2]))  # of the second prompt, which is in slot 2
        self.assertTrue(torch.equal(kept, out))
        self.assertTrue(torch.equal(with_checkpoint[:7], states[:7]))  # nothing else is written
        self.assertFalse(torch.equal(with_checkpoint[7], states[7]))

    def test_every_step_uses_one_kernel(self):
        """A second one would compile in the middle of a request, on every Spark."""
        self.prefill([40, 100])
        self.prefill([70], checkpoints=[(0, self.NULL), (64, 7)])
        self.assertEqual(self.compiled, [True])
        self.prefill([40, 100], exports=False)  # without a prefix cache there is nothing to export
        self.assertEqual(self.compiled, [True, False])


class AnErrorOnOneSpark(unittest.TestCase):
    """Where no answer is expected of it, vLLM only logs an error and takes the next step. The other Sparks are still in this
    one: from then on every sum would have the numbers of two steps in it, and all answers would be wrong without a word."""

    def test_its_process_ends_unless_the_engine_hears_of_it(self):
        worker = SimpleNamespace(execute_model=mock.Mock(side_effect=RuntimeError("CUDA error")))
        processes = [SimpleNamespace(worker=worker, rank=rank, handle_output=mock.Mock()) for rank in range(3)]
        step = 7, "execute_model", (), {}, 0  # rank 0 is to answer
        WorkerProc._execute_worker_rpc(processes[0], step)
        for process in processes[1:]:
            self.assertRaises(RuntimeError, WorkerProc._execute_worker_rpc, process, step)
        self.assertEqual([process.handle_output.call_count for process in processes], [1, 0, 0])


class HealthProbe(unittest.TestCase):
    """vLLM's `/health_generate`: with it cluster coordinator learns that a Spark has died while nobody used the engine."""

    def test_it_runs_a_whole_step_and_writes_to_nobody_s_state(self):
        engine, tokens, layers = runner.Engine(), [], {}
        engine.add("someone", prompt(700), 64)
        engine.step()
        engine.draft()

        def forward(model, *args, **inputs):
            tokens.append(len(inputs["positions"] if "positions" in inputs else args[0]))
            layers.update(get_forward_context().attn_metadata)
            return torch.zeros(tokens[-1], runner.SMALL["dim"])

        worker = SimpleNamespace(model_runner=engine.runner, synchronize_device=lambda: None)
        models = type(engine.runner.model), type(engine.runner.speculator.model)
        with engine.here(), mock.patch.object(models[0], "forward", forward), mock.patch.object(models[1], "forward", forward):
            self.assertIsNone(gpu_worker.Worker.probe_forward(worker))  # it returns what went wrong
        self.assertEqual(tokens, [4, 4, 1, 1])  # the model, and three drafts
        for name in runner.mixers(engine):
            self.assertEqual(layers[name].spec_state_indices_tensor.unique().tolist(), [0], name)  # the block that is nobody's
        written = [layer.slot_mapping.unique().tolist() for layer in layers.values() if hasattr(layer, "slot_mapping")]
        self.assertEqual(written, [[-1]] * len(written))
        self.assertGreater(len(written), 2)


if __name__ == "__main__":
    unittest.main()
