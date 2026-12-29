"""The index of long prompts by b12x's kernel: vLLM's scheduler, metadata and operator and b12x's checks of what it gets,
with b12x's own reference and torch in place of the GPU."""

import importlib.abc
import sys
import unittest
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace
from unittest import mock

import runner  # first
import torch
from ml5_spark import launch
from vllm.forward_context import get_forward_context
from vllm.model_executor.kernels.attention.dsa import b12x_index
from vllm.model_executor.layers import sparse_attn_indexer as index
from vllm.v1.attention.backends.mla import indexer as metadata
from vllm.v1.worker.gpu import model_runner

LONG, KEYS, TOPK, HEADS = 2560, 128, 2048, 8  # a request of LONG tokens is long here
FP8 = torch.float8_e4m3fn


class GpuOnly(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """cutlass and cuda, which b12x writes its kernels with: only the image has them, and only a GPU runs them. And where
    FlashInfer is, of which b12x is a part."""

    def find_spec(self, name, path=None, target=None):
        if name == "flashinfer":
            return ModuleSpec(name, self, origin=str(runner.patched.site_packages() / "flashinfer/__init__.py"))
        if name.split(".")[0] in ("cutlass", "cuda"):
            return ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        class Name(type):  # what kernels are written with: classes to inherit from and to call, types, operators
            def __getattr__(cls, name):
                if name.startswith("__") and "mlir" not in name:
                    raise AttributeError(name)
                return lambda *_, **__: None

            __getitem__ = __or__ = __ror__ = lambda cls, _: cls

        class Module(ModuleType):
            Int32 = Int64 = int  # of the arguments of a launch

            def __getattr__(self, name):
                if name.startswith("__"):
                    raise AttributeError(name)
                return Name(name, (), {"__init__": lambda *_, **__: None}) if name[0].isupper() else mock.MagicMock()

        return Module(spec.name)

    def exec_module(self, module):
        pass


def setUpModule():
    global kernel, reference
    for name in [name for name in sys.modules if name.split(".")[0] in ("flashinfer", "b12x")]:
        del sys.modules[name]
    sys.meta_path.insert(0, GpuOnly())
    from b12x.attention.dsa_indexer import fp8_prefill_fused as kernel
    from b12x.attention.dsa_indexer import reference

    kernel._to_kernel_tensor = lambda tensor, *_, **__: tensor
    kernel.current_cuda_stream = lambda: None
    kernel.fp8_prefill_fused_num_ctas = lambda max_q_rows, **_: min(48, -(-max_q_rows // 16))
    kernel.b12x_launch = b12x_on_the_gpu
    model_runner.prepare_pos_seq_lens = lengths_of_requests
    metadata._BUILD_PREFILL_CHUNK_METADATA_KERNEL = rows_of_a_chunk
    index.ops.cp_gather_indexer_k_quant_cache = gather
    index.fp8_fp4_mqa_logits = b12x_index.fp8_fp4_mqa_logits = deep_gemm_on_the_gpu
    index.get_indexer_topk = b12x_index.get_indexer_topk = lambda _: SimpleNamespace(
        prefill_takes_bf16_logits=lambda *_: False, forward_prefill=select
    )


calls: list[tuple[str, int]] = []


def b12x_on_the_gpu(kernel, *, runtime_args, **_):
    q, weights, page, pages, lengths, _, carry, output, _, rows, width, num_pages, stride, _, ctas, _ = runtime_args
    calls.append(("b12x", rows))
    assert carry.numel() >= ctas * kernel.q_tile * kernel.carry_cap
    logits = reference.paged_decode_logits_reference(
        q_fp8=q.view(FP8).view(rows, kernel.num_heads, KEYS),
        weights=weights.view(rows, kernel.num_heads),
        index_k_cache=page.as_strided((num_pages, 64 * 132), (stride, 1)),
        real_page_table=pages[None, : -(-int(lengths.max()) // 64)],
        query_row_to_batch=torch.zeros(rows, dtype=torch.int32),
        seqlens_per_query=lengths,
    )
    select(logits, None, lengths, output.view(rows, kernel.topk), kernel.topk)


def deep_gemm_on_the_gpu(q, kv, weights, starts, ends, longest, logits_dtype=torch.float32):
    calls.append(("DeepGEMM", len(starts)))
    assert q[0].shape[1:] == (32, KEYS) and q[1] is None
    scores = scores_of(q[0], weights, kv[0], kv[1])
    out = torch.full((len(starts), longest), torch.nan)
    for row, start, end in zip(range(len(starts)), starts.tolist(), ends.tolist()):
        out[row, : end - start] = scores[row, start:end]
    return out


def scores_of(q, weights, keys, scales):
    dots = torch.einsum("rhd,kd->rhk", q.float(), keys.float())
    return torch.einsum("rhk,rh->rk", dots.relu(), weights.float()) * scales


def select(logits, starts, ends, output, topk):
    output.fill_(-1)
    for row, end in enumerate(ends.tolist()):
        best = logits[row, :end].topk(min(topk, end)).indices
        output[row, : len(best)] = best.int()


def gather(cache, keys, scales, pages, ends):
    pages_of = cache.flatten(1)
    for row, start, end in zip(pages, ends.tolist(), ends[1:].tolist()):
        whole = pages_of[row[: -(-(end - start) // 64)].long()]
        keys[start:end] = whole[:, : 64 * KEYS].reshape(-1, KEYS)[: end - start].view(FP8)
        scales[start:end] = whole[:, 64 * KEYS :].reshape(-1, 4)[: end - start].view(torch.float32)


def lengths_of_requests(slots, starts, _, __, lengths):
    """What vLLM's Triton kernel writes: how long each request is after this step."""
    before = torch.from_numpy(Prompts.engine.runner.req_states.num_computed_tokens_np)
    lengths[: len(slots)] = before[slots.long()] + starts[: len(slots) + 1].diff()


def rows_of_a_chunk(starts, lengths, sums, row_starts, _, first, last, begin, stop, *__, num_reqs, **___):
    """The same of where the keys of each query begin and end."""
    rows = [
        (int(row_starts[r]), int(row_starts[r]) + int(lengths[r]) - int(starts[r + 1]) + token + 1)
        for r in range(num_reqs)
        for token in range(int(starts[r]), int(starts[r + 1]))
    ][begin:stop]
    first[:], last[:] = torch.tensor(rows, dtype=torch.int32).T


class Prompts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with mock.patch.object(b12x_index, "from_keys", lambda heads, topk: LONG if (heads, topk) == (HEADS, TOPK) else None):
            cls.engine = runner.Engine(4, overlap=False, max_num_batched_tokens=2048)
        layers = cls.engine.config.compilation_config.static_forward_context
        cls.names = [name for name in layers if name.endswith("k_cache")]

    def steps(self, prompts: dict[str, int]):
        """Runs the prompts and yields, inside each step, the metadata of its index."""
        self.engine.clear()
        for number, (name, length) in enumerate(sorted(prompts.items(), key=lambda prompt: -prompt[1])):
            self.engine.add(name, [number * 1000 + i % 1000 for i in range(length)])
        left = sum(prompts.values())
        while left:
            seen = []

            def forward(_, *args, **inputs):
                context = get_forward_context()
                seen.append((context, context.attn_metadata[self.names[0]]))
                return torch.zeros(len(inputs["positions"]), runner.SMALL["dim"])

            plan = self.engine.scheduler.schedule()
            with self.engine.here(), mock.patch.object(type(self.engine.runner.model), "forward", forward):
                self.engine.runner.execute_model(plan)
            yield plan, *seen[0]
            self.engine.runner.execute_model_state = None
            left -= plan.total_num_scheduled_tokens

    def test_a_long_prompt_gets_its_best_keys_from_b12x(self):
        """In the second step: all of the short prompt, then 932 tokens of the long one behind the 1920 of six whole blocks."""
        lengths = {"short": 300, "long": 2852}
        *_, (plan, context, rows) = self.steps(lengths)
        self.assertEqual(plan.num_scheduled_tokens, {"short": 300, "long": 932})
        g = torch.Generator().manual_seed(0)
        normal = lambda *shape: torch.randn(shape, generator=g)  # noqa: E731
        cache = self.engine.config.compilation_config.static_forward_context[self.names[0]].kv_cache
        cache.fill_(0x7F)  # NaN
        keys, scales, pages = {}, {}, cache.flatten(1)
        rows.block_table[:, :45] = torch.randperm(len(pages), generator=g)[:90].view(2, 45)  # by a Triton kernel, too
        for name, length, table in zip(lengths, lengths.values(), rows.block_table):
            keys[name], scales[name] = (60 * normal(length, KEYS)).to(FP8), torch.exp2(torch.randint(-9, -5, (length,), generator=g))
            for at in range(0, length, 64):
                page, k, s = pages[int(table[at // 64])], keys[name][at : at + 64], scales[name][at : at + 64].clone()
                page[: k.numel()] = k.contiguous().view(torch.uint8).flatten()
                page[64 * KEYS :][: 4 * len(s)] = s.view(torch.uint8)
        tokens = 932 + 300
        queries, weights = torch.zeros(tokens, 32, KEYS, dtype=FP8), torch.zeros(tokens, 32)
        queries[:, :HEADS], weights[:, :HEADS] = (60 * normal(tokens, HEADS, KEYS)).to(FP8), normal(tokens, HEADS)
        output = torch.full((tokens, TOPK), -1, dtype=torch.int32)
        calls.clear()
        with self.engine.here(), mock.patch.object(index, "get_forward_context", lambda: context):
            index.sparse_attn_indexer(
                torch.zeros(tokens, 1), self.names[0], cache, queries, None, None, weights, KEYS, "ue8m0", TOPK, KEYS,
                16384, 16384, output, True, False, False, "", skip_topk_buffer_clear=True,
            )  # fmt: skip
        self.assertEqual(sorted(calls), [("DeepGEMM", 300), ("b12x", 932)])
        for name, first, count in (("short", 0, 300), ("long", 300, 932)):
            scores = scores_of(queries[first : first + count], weights[first : first + count], keys[name], scales[name])
            for row in range(count):
                seen = lengths[name] - count + row + 1
                chosen, best = output[first + row], scores[row, :seen].topk(min(TOPK, seen)).values
                chosen = chosen[chosen >= 0].long()
                self.assertEqual(len(chosen.unique()), len(best))
                self.assertGreaterEqual(float(scores[row, :seen][chosen].min()), float(best[-1]) - 1e-3)

    def test_only_long_requests_with_many_tokens_get_a_chunk_of_their_own(self):
        """The others share one, as before: b12x's kernel reads one request's pages, 16 queries at a time on each SM."""
        split = metadata.DeepseekV32IndexerMetadataBuilder._split_indexer_prefill_chunks
        lengths, queries = torch.tensor([300, 100000, 90000, 200, 70000]), torch.tensor([300, 8000, 100, 200, 7000])
        got = split(lengths, queries, 1 << 24, 512 << 20, b12x_from=LONG)
        alone = [(slice(1, 2), slice(0, 8000)), (slice(4, 5), slice(0, 7000))]
        self.assertEqual([chunk for chunk in got if chunk in alone], alone)
        others = [(requests.start, requests.stop, queries.stop - queries.start) for requests, queries in got if (requests, queries) not in alone]
        self.assertEqual(others, [(0, 1, 300), (2, 4, 300)])
        self.assertEqual(split(lengths, queries, 1 << 24, 512 << 20), split(lengths, queries, 1 << 24, 512 << 20, b12x_from=None))
        self.assertNotIn(alone[0], split(lengths, queries, 1 << 24, 512 << 20))


class Trial(unittest.TestCase):
    """At start-up: b12x's kernel is used where it picks the same keys as DeepGEMM's, sooner."""

    def answer(self, b12x=1, deep_gemm=1, on_the_gpu=b12x_on_the_gpu, settings=launch.ENVIRONMENT):
        """What the trial decides when a launch of each kernel takes so many seconds."""
        clock = [0]

        def taking(seconds, function):
            def run(*args, **kwargs):
                clock[0] += seconds
                return function(*args, **kwargs)

            return run

        b12x_index.from_keys.cache_clear()
        with (
            runner.OnHost("cpu"),
            mock.patch.dict("os.environ", VLLM_ML5_B12X_INDEX=settings["VLLM_ML5_B12X_INDEX"]),
            mock.patch("torch.cuda.synchronize"),
            mock.patch.multiple(b12x_index, ROWS=64, LONG=(2304, 2560), perf_counter=lambda: clock[0]),
            mock.patch.object(kernel, "b12x_launch", taking(b12x, on_the_gpu)),
            mock.patch.object(b12x_index, "fp8_fp4_mqa_logits", taking(deep_gemm, deep_gemm_on_the_gpu)),
        ):
            return b12x_index.from_keys(HEADS, TOPK)

    def test_the_faster_kernel_is_used(self):
        self.assertEqual(self.answer(deep_gemm=2), 2304)
        self.assertIsNone(self.answer(b12x=2))

    def test_short_trial_cannot_discard_the_verified_long_path(self):
        trials = []
        def trial(heads, topk, keys):
            trials.append(keys)
            if keys == 8192:
                raise RuntimeError("unsupported short geometry")
            return 0.001, 0.002
        b12x_index.from_keys.cache_clear()
        with (mock.patch.dict(launch.os.environ, launch.ENVIRONMENT),
              mock.patch.object(b12x_index, "_trial", trial),
              self.assertLogs(b12x_index.logger, "WARNING")):
            self.assertEqual(b12x_index.from_keys(8, 2048), 16384)
        self.assertEqual(trials, [102400, 65536, 49152, 24576, 16384, 8192])

    def test_not_if_it_picks_other_keys_or_fails(self):
        def wrong(*args, runtime_args, **_):
            b12x_on_the_gpu(*args, runtime_args=runtime_args)
            runtime_args[7][5] = runtime_args[7][6]  # one key twice, and one is missing

        def broken(*_, **__):
            raise RuntimeError("cannot compile")

        with self.assertLogs(b12x_index.logger, "WARNING") as log:
            self.assertIsNone(self.answer(deep_gemm=2, on_the_gpu=wrong))
            self.assertIsNone(self.answer(deep_gemm=2, on_the_gpu=broken))
        self.assertIn("other keys than DeepGEMM for 1 of 64 queries", log.output[0])
        self.assertIn("cannot compile", log.output[1])

    def test_the_reference_engine_does_without(self):
        self.assertIsNone(self.answer(deep_gemm=2, settings=launch.REFERENCE))


if __name__ == "__main__":
    unittest.main()
