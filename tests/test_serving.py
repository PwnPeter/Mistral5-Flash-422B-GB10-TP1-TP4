"""Wave 4 admission and scoring through vLLM's scheduler, with the Flash KV planner."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import runner
import spark
from ml5_spark import launch
from vllm.model_executor.layers.fused_moe.b12x import score_in_order
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.outputs import ModelRunnerOutput


def scheduler(tp):
    with tempfile.TemporaryDirectory() as d:
        cfg = spark.engine_config(
            spark.PARAMS, tp, Path(d), enable_prefix_caching=True,
            max_model_len=launch.CONTEXT[tp], max_num_seqs=launch.USERS[tp],
            max_num_batched_tokens=launch.CHUNK[tp], kv_cache_memory_bytes=launch.KV_GIB[tp] << 30,
        )
    with runner.set_current_vllm_config(cfg):
        models = [spark.build(cfg, spark.Group(tp), 0, device="meta", draft=draft) for draft in (False, True)]
        cfg.compilation_config.static_forward_context = {**models[0].layers_by_name, **models[1].layers_by_name}
        cache, _ = runner.plan_cache(cfg)
        cfg.cache_config.block_size = min(g.block_size for g in cache.kv_cache_groups if g.prefix_cacheable)
        block, hashed = runner.kv_cache_utils.resolve_kv_cache_block_sizes(cache, cfg)
        cache.hash_block_size = cfg.cache_config.hash_block_size = hashed
        cache.cache_hit_alignment_tokens = cfg.cache_config.cache_hit_alignment_tokens = (
            runner.kv_cache_utils.resolve_cache_hit_alignment_tokens(cache, cfg, block, hashed)
        )
    runner.kv_cache_utils.init_none_hash(runner.sha256)
    with mock.patch.object(cfg.model_config, "multimodal_config", None), mock.patch.dict(os.environ, VLLM_ML5_BATCH_LONG="1"):
        return AsyncScheduler(cfg, cache, runner.StructuredOutputManager(cfg), block_size=block, hash_block_size=hashed)


def add(sched, i, length, **options):
    params = runner.SamplingParams(temperature=0, **({"max_tokens": 512} | options))
    hasher = runner.kv_cache_utils.get_request_block_hasher(sched.hash_block_size, runner.sha256)
    sched.add_request(runner.Request(str(i), [i + 11] * length, params, None, block_hasher=hasher))


class ShortPrefill(unittest.TestCase):
    def test_idle_only_bounded_arrivals_abort_and_off_switch(self):
        import contextlib
        import queue
        from types import SimpleNamespace
        from vllm.v1.engine import EngineCoreRequestType as Kind

        clock = mock.Mock()
        run = spark.patched.pieces(
            spark.SITE / "vllm/v1/engine/core.py", "EngineCoreProc._process_input_queue",
            EngineCoreRequestType=Kind, time=clock, os=os, queue=queue,
            get_watch_dog=lambda: SimpleNamespace(disable=contextlib.nullcontext),
        )._process_input_queue
        request = SimpleNamespace(num_prompt_tokens=100, max_tokens=256)
        one = (Kind.ADD, (request, 0))
        abort = (Kind.ABORT, ["id"])
        for arrivals, busy, on, expected in (
            ([one] * 4, False, "1", 4), ([one, queue.Empty], False, "1", 1),
            ([one, abort], False, "1", 2), ([one], False, "0", 1),
            ([], True, "1", 0), ([(Kind.ADD, (SimpleNamespace(num_prompt_tokens=4000), 0))], False, "1", 1),
        ):
            core = mock.Mock(_deferred_inputs=[], process_input_queue_block=True, _reported_idle=True)
            core.has_work.side_effect = lambda: busy or core._handle_client_request.called
            core.input_queue.empty.side_effect = lambda: busy or core._handle_client_request.called
            core.input_queue.get.side_effect = arrivals
            clock.monotonic.side_effect = [0., .0001, .001, .002]
            with mock.patch.dict(os.environ, VLLM_ML5_BATCH_SHORT=on):
                run(core)
            self.assertEqual(core._handle_client_request.call_count, expected)
            self.assertEqual(core.input_queue.get.call_count, len(arrivals))
            for i, call in enumerate(core.input_queue.get.call_args_list[1:]):
                self.assertAlmostEqual(call.kwargs["timeout"], [.0029, .002, .001][i])


class LongPrefill(unittest.TestCase):
    def test_long_c4_never_prices_unemittable_drafts(self):
        from ml5_spark import depth

        scheduled = dict.fromkeys("abcd", 4)
        for price in (.10, .105):
            with mock.patch.multiple(depth, MIN_DEPTH=2, LONG_COST=price):
                c = depth.DepthController([3], .12)
                self.assertEqual(c.plan(3, scheduled, dict.fromkeys(scheduled, 1024)), 3)
                for left in (1, 2, 3):
                    self.assertEqual(c.plan(3, scheduled, dict.fromkeys(scheduled, left)), 2)
                self.assertEqual(c.plan(3, scheduled, dict.fromkeys(scheduled, 4)), 3)
                self.assertFalse(c.trim)

    def test_long_burst_first_token_and_decode_together(self):
        for tp, arrival in ((4, 1), (3, 1), (4, 5)):
            with self.subTest(tp=tp, arrival=arrival):
                s = scheduler(tp)
                lengths = [96_700, 96_701, 98_304, 100_000]
                add(s, 0, lengths[0])
                for step in range(65):
                    if step == arrival:
                        for i in range(1, 4):
                            add(s, i, lengths[i])
                    out = s.schedule()
                    self.assertGreater(out.total_num_scheduled_tokens, 0)
                    self.assertLessEqual(out.total_num_scheduled_tokens, launch.CHUNK[tp])
                    if not step:
                        self.assertEqual(out.total_num_scheduled_tokens, launch.CHUNK[tp] // s.block_size * s.block_size)
                    self.assertFalse(out.preempted_req_ids)
                    ids = list(out.num_scheduled_tokens)
                    emitted = [i for i in ids if not s.requests[i].is_prefill_chunk]
                    s.update_from_output(out, ModelRunnerOutput(
                        req_ids=ids, sampled_token_ids=[[1] if i in emitted else [] for i in ids],
                        logprobs=None, prompt_logprobs_dict={}, pooler_output=[],
                    ))
                    if emitted:
                        self.assertEqual(set(emitted), set("0123"))
                        self.assertEqual([s.requests[i].num_computed_tokens for i in "0123"], lengths)
                        decode = s.schedule()
                        self.assertEqual(set(decode.num_scheduled_tokens), set("0123"))
                        self.assertEqual(len(set(decode.num_scheduled_tokens.values())), 1)
                        break
                else:
                    self.fail("long prompts stalled")

    def test_short_request_and_capacity_pressure_bypass(self):
        s = scheduler(3)
        for i in range(4):
            add(s, i, 160_000)
        self.assertFalse(s._long_prefill_limits(8192))
        s.finish_requests(["1", "2", "3"], runner.RequestStatus.FINISHED_ABORTED)
        add(s, 4, 1000)
        self.assertFalse(s._long_prefill_limits(8192))


class Scoring(unittest.TestCase):
    def test_ordered_short_prefills_preserve_decode_and_large_prompt_plans(self):
        from vllm.model_executor.layers.fused_moe import b12x
        sizes = (1, 12, 16, 64, 65, 512, 513, 2030, 2047, 2048, 8192)
        with mock.patch.object(b12x, "_ORDER_PREFILL", True):
            self.assertEqual([m for m in sizes if b12x._ordered(m)], [65, 512, 513, 2030, 2047])
        with mock.patch.object(b12x, "_ORDER_PREFILL", False):
            self.assertFalse(any(map(b12x._ordered, sizes)))
            token = score_in_order.set(True)
            try:
                self.assertTrue(all(map(b12x._ordered, sizes)))
            finally:
                score_in_order.reset(token)

    def test_only_tagged_labels_run_eager_and_alone(self):
        engine = runner.Engine(overlap=False)
        score = dict(max_tokens=1, logprob_token_ids=[11, 12], extra_args={"ml5_scoring": True})
        add(engine.scheduler, 0, 40, **score)
        add(engine.scheduler, 1, 30, prompt_logprobs=1, **score)
        add(engine.scheduler, 2, 20, logprob_token_ids=[11, 12])
        calls = []
        handle = engine.runner.model.register_forward_pre_hook(lambda *_: calls.append(score_in_order.get()))
        self.addCleanup(handle.remove)
        plan, _ = engine.step()
        self.assertEqual(plan.num_scheduled_tokens, {"0": 40})
        self.assertTrue(plan.ml5_scoring)
        self.assertFalse(score_in_order.get())
        engine.runner.execute_model_state = None
        engine.scheduler.finish_requests(["0"], runner.RequestStatus.FINISHED_STOPPED)
        plan, _ = engine.step()
        self.assertEqual(plan.num_scheduled_tokens, {"1": 30, "2": 20})
        self.assertFalse(plan.ml5_scoring)
        self.assertEqual(calls, [True, False])


if __name__ == "__main__":
    unittest.main()
