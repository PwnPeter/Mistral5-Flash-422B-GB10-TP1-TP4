# SPDX-License-Identifier: Apache-2.0
"""Copied drafts are checked up to six deep where that is free, and greedy drafts depend on nothing but the logits."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import runner  # before anything of vLLM
import spark
import torch
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
from vllm.v1.worker.gpu.sample import gumbel
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import SpeculatorCudaGraphManager

from ml5_spark import copy_verify as cv
from ml5_spark import depth, draft, launch
from test_launch import option, planned

PASSAGE = [*range(101, 121)]
REPEATS = PASSAGE + [0, *range(201, 211)] + PASSAGE  # the model of this harness says 0 to everything
LAYOUTS = {4: "abdc", 3: "abd", 2: "ab", 1: "a"}


def speculation(tp: int, **options) -> dict | None:
    nodes = launch.load_nodes(LAYOUTS[tp])
    command, _ = launch.rank_command(nodes, nodes[0], planned(**options))
    return json.loads(option(command, "--speculative-config")) if "--speculative-config" in command else None


class Launch(unittest.TestCase):
    def test_only_four_sparks_check_more_than_mtp_drafts(self):
        for tp in LAYOUTS:
            asked = speculation(tp)
            self.assertEqual(asked["num_speculative_tokens"], 6 if tp == 4 else 3)
            self.assertEqual(asked["num_speculative_tokens_per_batch_size"], launch.DRAFTS[tp])
            self.assertLessEqual(max(most for _, _, most in launch.DRAFTS[tp]), 3)
            self.assertIsNone(speculation(tp, reference=True))
            self.assertEqual(speculation(tp, mtp=2)["num_speculative_tokens"], 2)
        self.assertEqual(launch.SPECULATION["num_speculative_tokens"], 3)

    def test_the_cache_holds_as_many_prompts_with_what_is_really_asked(self):
        """tests/test_memory.py plans for three drafts everywhere. A user's recurrent state grows with each."""
        for tp in LAYOUTS:
            settings = {"max_model_len": launch.CONTEXT[tp], "max_num_seqs": launch.USERS[tp], "max_num_batched_tokens": launch.CHUNK[tp]}
            settings |= {"kv_cache_memory_bytes": launch.KV_GIB[tp] << 30, "attention_config": json.loads(launch.SERVE[launch.SERVE.index("--attention-config") + 1])}
            asked = {key: value for key, value in speculation(tp).items() if key.startswith("num_")} | {"method": "mtp"}
            with tempfile.TemporaryDirectory() as directory:
                config = spark.engine_config(
                    spark.PARAMS, tp, Path(directory), enable_prefix_caching=True, speculative_config=asked, **settings
                )
            with self.subTest(tp), set_current_vllm_config(config):
                models = [spark.build(config, spark.Group(tp), 0, device="meta", draft=drafter) for drafter in (False, True)]
                config.compilation_config.static_forward_context = {**models[0].layers_by_name, **models[1].layers_by_name}
                cache, _ = runner.plan_cache(config)

                def prompts(length):
                    config.model_config.max_model_len = length + 512  # noqa: B023
                    return int(get_kv_cache_capacity(config, cache)[1])  # noqa: B023

                self.assertGreaterEqual(prompts(96_700), {4: launch.USERS[4], 3: 4, 2: 4, 1: 1}[tp])
                self.assertGreaterEqual(prompts(100_000), {4: launch.USERS[4], 3: 4, 2: 3, 1: 1}[tp])
                self.assertGreaterEqual(prompts(6_500), launch.USERS[tp])
                if tp >= 3:
                    block = config.cache_config.block_size
                    self.assertGreaterEqual(launch.CHUNK[tp] // block * block, launch.DBO_THRESHOLD[tp])


class CopyVerify(unittest.TestCase):
    CONFIG = {"method": "mtp", "num_speculative_tokens": 6, "num_speculative_tokens_per_batch_size": [[1, 4, 3]],
              "draft_sample_method": "probabilistic"}  # fmt: skip

    def engine(self, *prompts: list[int]) -> tuple[runner.Engine, object]:
        """After the prompts, their first token and the drafts after it."""
        self.enterContext(mock.patch.multiple(depth, ENABLED=True, LANES=True, MIN_DEPTH=2))
        self.enterContext(mock.patch.object(cv, "COPY_SUFFIX", 16))
        zero = lambda logits, *args, **kwargs: torch.zeros(len(logits), dtype=torch.int64)  # noqa: E731
        self.enterContext(mock.patch("vllm.v1.worker.gpu.spec_decode.speculator.gumbel_sample", zero))
        self.enterContext(mock.patch.object(runner.sampler, "gumbel_sample", zero))  # its logits are whatever was in memory
        engine = runner.Engine(2, overlap=False, speculative_config=self.CONFIG)
        for i, prompt in enumerate(prompts):
            engine.add(str(i), prompt, 100)
        plan, _ = engine.step()
        engine.draft()
        self.answer(engine, plan, [0])
        return engine, plan

    def answer(self, engine, plan, tokens: list[int]) -> None:
        names = list(plan.num_scheduled_tokens)
        engine.scheduler.update_from_output(plan, ModelRunnerOutput(
            req_ids=names, sampled_token_ids=[tokens for _ in names], logprobs=None, prompt_logprobs_dict={}, pooler_output=[],
        ))  # fmt: skip
        for request in engine.scheduler.running:
            request.spec_token_ids = [-1] * plan.num_spec_tokens_to_schedule

    def test_a_single_user_checks_six_and_drafts_no_more_than_before(self):
        engine, first = self.engine(REPEATS)
        self.assertLessEqual(first.num_spec_tokens_to_schedule, 3)
        plan, _ = engine.step()
        self.assertEqual(plan.ml5_copy_windows, {"0": (6, 31, False)})
        self.assertEqual(plan.num_scheduled_tokens, {"0": 7})
        self.assertLessEqual(plan.num_spec_tokens_to_schedule, 3)
        states = engine.runner.req_states
        drafts = states.draft_tokens[states.req_id_to_index["0"]]
        self.assertEqual(drafts.tolist(), [*range(201, 207)])
        # The verifier's kernels are beyond this harness: three copies are right, and one token of its own follows.
        verdict = lambda self, logits, *_: (logits, torch.tensor([[201, 202, 203, 9, 0, 0, 0]]), torch.tensor([4], dtype=torch.int32))  # noqa: E731
        with mock.patch.object(type(engine.runner.rejection_sampler), "_verify", verdict):
            passes = engine.draft()["_decode"]
        self.assertEqual(states.total_len.gpu[states.req_id_to_index["0"]], len(REPEATS) + 1 + 4)
        self.assertEqual(passes, plan.num_spec_tokens_to_schedule - 1)
        self.assertEqual(drafts[plan.num_spec_tokens_to_schedule:].tolist(), [-1] * (6 - plan.num_spec_tokens_to_schedule))
        # What the copy got right does not raise the odds of MTP's drafts, but the text is followed all the same.
        controller = engine.scheduler.depth_controller
        controller.boundaries = {203: True}
        with mock.patch.object(controller, "observe") as observe, mock.patch.object(controller, "on_regime_shift") as shift:
            self.answer(engine, plan, [201, 202, 203, 9])
        observe.assert_not_called()
        shift.assert_called_once_with("0", in_reasoning=True)

    def test_without_a_repetition_nothing_changes(self):
        engine, first = self.engine([*range(300, 351)])
        plan, _ = engine.step()
        self.assertIsNone(plan.ml5_copy_windows)
        self.assertEqual(plan.num_scheduled_tokens, {"0": 1 + first.num_spec_tokens_to_schedule})
        with mock.patch.object(engine.scheduler.depth_controller, "observe") as observe:
            self.answer(engine, plan, [0])
        observe.assert_called_once()

    def test_no_step_outgrows_the_captured_graphs(self):
        for largest, windows in ((16, {"0": (6, 31, False)}), (6, None)):
            with self.subTest(largest):
                engine, _ = self.engine(REPEATS)
                engine.config.compilation_config.max_prefill_cudagraph_capture_tokens = largest
                self.assertEqual(engine.step()[0].ml5_copy_windows, windows)

    def test_six_checked_tokens_need_no_graph_of_six_drafts(self):
        engine, _ = self.engine(REPEATS)
        captured = []
        captures = lambda manager, *_: captured.extend(shape.num_speculative_tokens for shapes in manager._capture_descs.values() for shape in shapes)  # noqa: E731
        with engine.here(), mock.patch.object(CudaGraphManager, "capture", captures):
            manager = SpeculatorCudaGraphManager(engine.config, torch.device("cpu"), CUDAGraphMode.FULL_DECODE_ONLY, {1: 4}, decode_request_sizes=[1, 4])
            manager.capture(*[None] * 6, specialize_spec_tokens=True)
        self.assertEqual(sorted(captured), [2, 2, 3, 3])

    def test_the_answer_itself_is_searched(self):
        request = Request("a", [*range(300, 340)], SamplingParams(max_tokens=100, temperature=0.0), None, arrival_time=0)
        request.append_output_token_ids([*range(50), *range(20)])
        request.num_computed_tokens = request.num_tokens - 1
        request.spec_token_ids = [-1] * 3
        with mock.patch.object(cv, "COPY_SUFFIX", 16):
            self.assertEqual(cv.copy_windows([request], 6, 4096, 32, ()), {"a": (6, 50, False)})
            self.assertEqual(cv.copy_windows([request], 6, 4096, 6, ()), {})  # seven rows, or none
            request.num_output_placeholders = 4  # a step in flight may accept three and samples one more
            request.num_computed_tokens += 4
            self.assertEqual(cv.copy_windows([request], 6, 4096, 32, ()), {"a": (6, 50, False)})

    def test_a_repetition_that_ended_in_flight_leaves_mtp_s_drafts(self):
        phrase = [*range(1, 9)]
        for sharded, more in itertools.product((False, True), ([], [1, 2], [1, 30])):
            history = torch.tensor([[0] * 40, (phrase * 2 + more + [0] * 40)[:40]], dtype=torch.int32)
            end = 16 + len(more)
            states = SimpleNamespace(
                req_id_to_index={"a": 1}, draft_tokens=torch.tensor([[0] * 6, [21, 22, 23, -1, -1, -1]]),
                total_len=SimpleNamespace(gpu=torch.tensor([0, end], dtype=torch.int32)), all_token_ids=SimpleNamespace(gpu=history),
            )
            cache = SimpleNamespace(values=torch.ones(1 if sharded else 2, 6, 64, dtype=torch.bfloat16), row_mapping=None)
            if sharded:
                cache.row_mapping, cache.inverse_row_mapping = torch.tensor([-1, 0]), torch.tensor([1])
                cache.shard_mapping_np, cache._shard_idx = [1, 0], 0
            cv.install_copies({"a": (6, 8, True)}, {"a": [-1] * 6}, states, cache)
            copy = history[1, [end - 8 + i for i in range(6)]].tolist()
            broken = more == [1, 30]
            expected = [21, 22, 23, *copy[3:]] if broken else copy
            with self.subTest(sharded=sharded, more=more):
                self.assertEqual(states.draft_tokens[1].tolist(), expected)
                row = cache.values[0 if sharded else 1]
                kept = 3 if broken else 0
                self.assertTrue(row[:kept].eq(1).all())  # as MTP left them for the verifier
                self.assertEqual(row[kept:].float().softmax(-1).nonzero()[:, 1].tolist(), copy[kept:])


class Shortlist(unittest.TestCase):
    """The kernels from their own source against the path over the whole vocabulary."""

    VOCAB, IDS = 2000, 96  # of three Sparks: not a power of two

    def setUp(self):
        noise = lambda seed, pos, ids: ((seed * 7919 + pos * 104729 + ids.long() * 1299709) % 1000003 + 0.5).float() / 1000003  # noqa: E731
        best = lambda x, axis, return_indices=False: (x.max(), x.argmax()) if return_indices else x.max()  # noqa: E731
        self.enterContext(mock.patch.multiple(
            gumbel.tl, create=True, max=best, min=lambda x, axis: x.min(), log=torch.log, float32=torch.float32, float64=torch.float64,
            program_id=lambda axis: torch.tensor(runner.program.id[axis]), cast=lambda x, dtype: torch.as_tensor(x).to(dtype),
        ))  # fmt: skip
        self.enterContext(mock.patch.object(gumbel, "murmur3_uniform32", noise))
        for kernel in (gumbel._gumbel_sample_kernel, gumbel._gumbel_combine_kernel):  # the harness skips what is called gumbel
            self.addCleanup(setattr, kernel.func, "__name__", kernel.func.__name__)
            kernel.func.__name__ = "whole_vocabulary"

    def packet(self, rows: int) -> torch.Tensor:
        ids = torch.stack([torch.randperm(self.VOCAB)[: self.IDS] for _ in range(rows)])
        return torch.stack((ids.float(), torch.randn(rows, self.IDS) * 4), 1)

    def both(self, packet, temperature, rows=None, dtype=torch.bfloat16, scale=0.5):
        n = len(packet)
        slots = torch.arange(n - 1, -1, -1, dtype=torch.int32)
        seeds, pos, col = torch.arange(n) * 13 + 5, torch.arange(n) * 3 + 40, torch.tensor(1)
        caches = [torch.full((n, 3, self.VOCAB), 7.0, dtype=dtype) for _ in range(2)]
        whole = gumbel.gumbel_sample(
            draft.shortlist(packet, self.VOCAB, dtype=dtype, scale=scale), slots, temperature, seeds, pos, apply_temperature=True,
            is_drafting=True, logits_cache=caches[0], logits_cache_col=col, logits_cache_row_mapping=rows,
        )  # fmt: skip
        short = gumbel.sample_shortlist(*draft.scaled(packet, dtype, scale), slots, temperature, seeds, pos, caches[1], col, rows)
        return whole, short, caches

    def test_every_mix_of_temperatures_draws_and_stores_the_same(self):
        torch.manual_seed(20)
        temperatures = torch.tensor([0.0, 0.7, 0.0, 1.0, 1.9, 0.0])
        for given, dtype, sharded in itertools.product(
            (temperatures, torch.zeros(6), torch.full((6,), 0.7)), (torch.bfloat16, torch.float32), (False, True)
        ):
            rows = torch.tensor([0, -1, 1, 2, -1, 3], dtype=torch.int32) if sharded else None
            whole, short, (before, after) = self.both(self.packet(6), given, rows, dtype)
            with self.subTest(given=given.tolist(), dtype=dtype, sharded=sharded):
                self.assertEqual(short.tolist(), whole.tolist())
                for slot, temperature in enumerate(given.tolist()):
                    row = slot if rows is None else int(rows[slot])
                    if row >= 0 and temperature:
                        self.assertTrue(torch.equal(after[row], before[row]))
                    elif row >= 0:
                        self.assertTrue(after[row].eq(7).all())  # nothing was written for a greedy one

    def test_noise_decides_sampled_drafts_only(self):
        torch.manual_seed(21)
        packet = self.packet(12)
        best = packet[torch.arange(12), 0, packet[:, 1].argmax(-1)].long().tolist()
        self.assertEqual(self.both(packet, torch.zeros(12), dtype=torch.float32)[1].tolist(), best)
        self.assertNotEqual(self.both(packet, torch.full((12,), 1.9), dtype=torch.float32)[1].tolist(), best)

    def test_the_lowest_id_wins_a_tie_whatever_rank_or_rounding_it_comes_from(self):
        torch.manual_seed(22)
        packet = self.packet(4)
        packet[0, 1] = 1.0
        packet[1, 1, [90, 3, 40]] = 50.0
        packet[2, 1, [5, 70]] = torch.tensor([60.0, 60.01])  # the same in BF16
        packet[3, 1, 8], packet[3, 1, [11, 60]] = torch.nan, 50.0
        for order in (torch.arange(self.IDS), torch.randperm(self.IDS)):
            mixed = packet[:, :, order]
            short = gumbel.sample_shortlist(
                *draft.scaled(mixed, torch.bfloat16, 1.0), torch.arange(4), torch.zeros(4), torch.arange(4), torch.arange(4),
                torch.zeros(4, 3, self.VOCAB, dtype=torch.bfloat16), torch.tensor(0),
            )  # fmt: skip
            self.assertEqual(short.tolist(), [int(packet[row, 0, columns].min()) for row, columns in enumerate(
                (slice(None), [90, 3, 40], [5, 70], [11, 60]))])  # fmt: skip
            exact = draft.shortlist(mixed[:3], self.VOCAB)
            self.assertEqual(short[:3].tolist(), exact.argmax(-1).tolist())

    def test_the_drafter_takes_this_path_unless_something_reads_all_logits(self):
        from vllm.v1.worker.gpu.spec_decode import speculator as module

        cache = SimpleNamespace(values=torch.zeros(1, 3, 8, dtype=torch.bfloat16), row_mapping=None)
        pair = (torch.zeros(1, 4, dtype=torch.int32), torch.zeros(1, 4, dtype=torch.bfloat16))
        for change, short in (({}, True), ({"use_fp64_gumbel": True}, False), ({"acceptance_estimator": mock.Mock()}, False),
                              ({"draft_watermarker": mock.Mock()}, False), ({"found": None}, False)):  # fmt: skip
            found = change.pop("found", pair)
            drafter = mock.Mock(**{"draft_watermarker": None, "acceptance_estimator": None, "use_fp64_gumbel": False} | change)
            drafter.model.compute_draft_shortlist.return_value = found
            with mock.patch.object(module, "sample_shortlist", return_value="short") as sample, mock.patch.object(module, "gumbel_sample"):
                got = module.DraftModelSpeculator.sample_draft(drafter, "hidden", "pos", "rows", "t", "seeds", "col", cache)
            self.assertEqual((got == "short", sample.called, drafter.compute_draft_logits.called), (short, short, not short))
            if short:
                sample.assert_called_once_with(*pair, "rows", "t", "seeds", "pos", cache.values, "col", None)

    def test_the_head_hands_out_what_it_would_have_scattered(self):
        from vllm.models.mistral.mistral_large5.nvidia.mtp import MistralLarge5MTP

        packet = self.packet(2)
        native = SimpleNamespace(_bf12_csr_weight=None)
        model = SimpleNamespace(lm_head=SimpleNamespace(_ml5_native=lambda: native, bias=None),
                                logits_processor=SimpleNamespace(soft_cap=None, scale=0.5, org_vocab_size=self.VOCAB, head_dtype=torch.bfloat16))  # fmt: skip
        hidden = torch.zeros(2, 4, dtype=torch.bfloat16)
        with (mock.patch.dict("os.environ", VLLM_ML5_MTP_DRAFT_LMHEAD_BITS="2"), mock.patch.multiple(draft, RESCORE_TOPK=32, MAX_ROWS=0),
              mock.patch.object(draft, "draft_packet", return_value=packet)):  # fmt: skip
            ids, logits = MistralLarge5MTP.compute_draft_shortlist(model, hidden, torch.bfloat16)
            whole = MistralLarge5MTP.compute_logits(model, hidden)
            self.assertTrue(torch.equal(whole.gather(1, ids.long()), logits))
            self.assertEqual((whole != draft._NEVER).sum(1).tolist(), [self.IDS] * 2)
            model.logits_processor.soft_cap = 30.0
            self.assertIsNone(MistralLarge5MTP.compute_draft_shortlist(model, hidden, torch.bfloat16))


class Depth(unittest.TestCase):
    def test_request_ids_do_not_matter(self):
        """They are random, and so is the order of a set of them. Lanes that tie are taken as they are scheduled."""
        with mock.patch.multiple(depth, LANES=True, PACKED=True, MIN_DEPTH=2, EXPLORE=0, TP1_TRIALS=None):
            seen = set()
            for names in itertools.permutations(("chatcmpl-9", "a", "zz", "0")):
                c = depth.DepthController([3], .12)
                c.seconds[4, 3] = .070
                c.plan(3, dict.fromkeys(names, 4))
                for lane, history in enumerate(c.lanes.values()):
                    history.first, history.again, history.third = (.6, .5, .36) if lane else (1, 1, 1)
                chosen = c.plan(3, dict.fromkeys(names, 4))
                seen.add((chosen, tuple(names.index(name) for name in names if name in c.trim)))
            self.assertEqual(seen, {(3, (1, 2))})


if __name__ == "__main__":
    unittest.main()
