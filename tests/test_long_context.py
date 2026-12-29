import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

from long_context import insert, retrieval, summarize
from probe import CORE, GAUGES


class LongBench(unittest.TestCase):
    def test_short_batch_spreads_leave_the_aggregate_denominator_intact(self):
        import gb10_mistral5_tg_bench as tg
        from unittest.mock import patch
        replies = [dict(ok=True, t_first_tok=5 + i, t_end=15 + i, completion_tokens=101,
                        ttft_s=5 + i, decode_tps=10, content_chars=120) for i in range(4)]
        with patch.object(tg, "stream_request", side_effect=replies):
            batch = tg.run_batch("local", "/", {}, 4)
        self.assertEqual((batch["first_spread_s"], batch["last_spread_s"], batch["overlap_s"]), (3, 3, 7))
        self.assertEqual(batch["agg_decode_tps"], round(400 / 13, 2))
        replies[0]["t_end"] = replies[-1]["t_first_tok"]
        with patch.object(tg, "stream_request", side_effect=replies):
            self.assertFalse(tg.run_batch("local", "/", {}, 4)["ok"])

    def test_exact_answer_and_prompt_length_both_required(self):
        key = "a025fe6a52de28c4"
        for text, length, ok in ((" " + key, 100000, True), (key, 99999, False),
                                 ("probably " + key, 100000, False), (key[:-1], 100000, False)):
            reply = dict(choices=[dict(text=text, finish_reason="stop")], usage=dict(prompt_tokens=length, completion_tokens=8))
            self.assertEqual(retrieval(reply, key, 100000)["exact"], ok)
            reply["choices"][0]["finish_reason"] = "length"
            self.assertFalse(retrieval(reply, key, 100000)["exact"])

    def test_exact_length_and_needle_survives_truncation(self):
        ids = list(range(100000))
        prompt = insert(ids, [-1, -2, -3], [-4])
        self.assertEqual(len(prompt), len(ids))
        self.assertEqual(prompt[:2], [0, 1])
        self.assertEqual(prompt[49997:50002], [49997, -1, -2, -3, 49998])
        self.assertEqual(prompt[-1], -4)
        self.assertEqual(insert(ids, [], [-4]), ids[:-1] + [-4])
        with self.assertRaises(ValueError):
            insert(ids[:3], [1], [1])

    def test_four_distinct_needles_with_independent_cache_salts(self):
        import io
        import json
        import re
        import long_context
        from unittest.mock import patch

        salts = set()
        def answer(url, path, payload):
            self.assertEqual(path, "/v1/completions")
            salts.add(payload["cache_salt"])
            prompt = "".join(map(chr, payload["prompt"]))
            key = re.search("key for Zephyr Observatory is ([0-9a-f]{16})", prompt)[1]
            return io.StringIO(json.dumps(dict(choices=[dict(text=key, finish_reason="stop")],
                usage=dict(prompt_tokens=len(prompt), completion_tokens=8))))
        with patch.object(long_context, "request", answer):
            checks = long_context.needles("local", "m", [32]*100000, lambda s: list(map(ord, s)))
        self.assertEqual([r["percent"] for r in checks if r["exact"]], [10, 35, 65, 90])
        self.assertEqual((len({r["expected"] for r in checks}), len(salts)), (4, 4))
        self.assertTrue(long_context.recalled(checks))
        for bad in ([], checks[:-1], checks + checks[:1]):
            self.assertFalse(long_context.recalled(bad))
        for override in (dict(exact=False), dict(percent=10), dict(expected=checks[0]["expected"])):
            self.assertFalse(long_context.recalled([*checks[:3], checks[3] | override]))

    def inputs(self, n, output):
        before = dict.fromkeys(CORE | GAUGES, 0)
        after = dict(before, request_prefill_time_seconds_count=n,
                     request_prompt_tokens_sum=n * 100000,
                     request_generation_tokens_sum=n * output,
                     request_prefill_kv_computed_tokens_sum=n * (100000 if output == 1 else 64))
        rows = [dict(ok=True, t_start=10, t_first_tok=50+i, t_end=60+i,
                     prompt_tokens=100000, completion_tokens=output, finish_reason="length")
                for i in range(n)]
        return rows, before, after

    def test_cold_and_filled_use_different_intervals(self):
        for n in (1, 4):
            cold = summarize(*self.inputs(n, 1), 100000, 1)
            warm = summarize(*self.inputs(n, 512), 100000, 512)
            self.assertEqual(cold["pp_tps"], n * 100000 / (40+n-1))
            self.assertEqual(warm["agg_decode_tps"], n * 511 / (10+n-1))
            self.assertEqual(warm["overlap_s"], 10-n+1)

    def test_cold_burst_includes_staggered_first_tokens_in_decode_cost(self):
        rows, before, after = self.inputs(4, 512)
        with self.assertRaisesRegex(ValueError, "reused KV"):
            summarize(rows, before, after, 100000, 512, cold_decode=True)
        after["request_prefill_kv_computed_tokens_sum"] = 400000
        burst = summarize(rows, before, after, 100000, 512, cold_decode=True)
        self.assertEqual(burst["first_spread_s"], 3)
        self.assertEqual(burst["pp_tps"], 400000 / 43)
        self.assertEqual(burst["agg_decode_tps"], 2044 / 13)

    def test_reject_cross_traffic_cache_mistakes_and_nonoverlapping_streams(self):
        for output, key, value in ((1, "request_prefill_kv_computed_tokens_sum", 399999),
                                   (512, "request_prefill_kv_computed_tokens_sum", 100000),
                                   (512, "request_num_preemptions_sum", 1),
                                   (512, "request_prefill_time_seconds_count", 5)):
            rows, before, after = self.inputs(4, output)
            after[key] = value
            with self.assertRaises(ValueError):
                summarize(rows, before, after, 100000, output)
        rows, before, after = self.inputs(4, 512)
        rows[0]["t_end"] = 52
        with self.assertRaises(ValueError):
            summarize(rows, before, after, 100000, 512)


if __name__ == "__main__":
    unittest.main()
