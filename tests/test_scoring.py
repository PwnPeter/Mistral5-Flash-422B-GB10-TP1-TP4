"""/generative_scoring by vLLM's own handler, with an engine that knows how likely each token is."""

import asyncio
import math
import unittest
from types import SimpleNamespace
from unittest import mock

import spark  # noqa: F401  # first
from vllm.entrypoints.generate.generative_scoring.serving import GenerativeScoringRequest, ServingGenerativeScoring

LOGPROBS = {"1 2 3": {1024: -1.3, 1025: -0.9, 7: -4.0}, "A B C": {1024: -11.0, 1025: -2.5, 7: -30.0}}


class Scoring(unittest.TestCase):
    def ask(self, labels: list[int], softmax: bool) -> list[dict]:
        async def generate(prompt, params, name, **_):
            logprobs = {token: SimpleNamespace(logprob=LOGPROBS[prompt][token]) for token in params.logprob_token_ids}
            yield SimpleNamespace(outputs=[SimpleNamespace(finish_reason="length", logprobs=[logprobs], token_ids=[1])])

        engine = mock.MagicMock(errored=False, generate=generate)
        engine.model_config.get_vocab_size.return_value = 262144
        engine.model_config.max_model_len = 4096
        handler = ServingGenerativeScoring(engine, mock.MagicMock(), request_logger=None)
        handler.models.model_name.return_value = "mistral-5-flash"
        handler._check_model = mock.AsyncMock(return_value=None)
        handler._maybe_get_adapters = handler._get_data_parallel_rank = lambda _: None
        handler._build_prompts = mock.AsyncMock(return_value=([*LOGPROBS], [3, 3]))
        request = GenerativeScoringRequest(query="", items=[*LOGPROBS], label_token_ids=labels, apply_softmax=softmax)
        return asyncio.run(handler.create_generative_scoring(request)).model_dump()["data"]

    def test_swaps_share_one_read_under_contention_and_isolate_salts(self):
        calls = []

        async def generate(prompt, params, name, **_):
            calls.append((prompt, params.logprob_token_ids))
            self.assertTrue(params.skip_reading_prefix_cache)
            self.assertEqual(params.extra_args, {"ml5_scoring": True})
            await asyncio.sleep(0)
            logits = {i: SimpleNamespace(logprob=-float(i == 7) * len(calls)) for i in params.logprob_token_ids}
            yield SimpleNamespace(outputs=[SimpleNamespace(finish_reason="length", logprobs=[logits], token_ids=[1])])

        engine = mock.MagicMock(errored=False, generate=generate)
        engine.model_config.get_vocab_size.return_value = 262144
        engine.model_config.max_model_len = 4096
        handler = ServingGenerativeScoring(engine, mock.MagicMock(), request_logger=None)
        handler.models.model_name.return_value = "mistral-5-flash"
        handler._check_model = mock.AsyncMock(return_value=None)
        handler._maybe_get_adapters = handler._get_data_parallel_rank = lambda _: None

        async def score(labels, salt="one", query=1, normalize=True):
            req = GenerativeScoringRequest(query=[query], items=[[2], [3]], label_token_ids=labels,
                                            cache_salt=salt, apply_softmax=normalize)
            return await handler.create_generative_scoring(req)

        async def check():
            a, b = await asyncio.gather(score([7, 9]), score([9, 7]))
            c = await score([9, 7])
            self.assertEqual(len(calls), 2)
            self.assertEqual([labels for _, labels in calls], [[7, 9]] * 2)
            self.assertEqual(len({a.id, b.id, c.id}), 3)
            for x, y, z in zip(a.data, b.data, c.data, strict=True):
                self.assertEqual(x.score + y.score, 1)
                self.assertEqual(x.scores[::-1], y.scores)
                self.assertEqual(y, z)
            self.assertEqual(a.usage, c.usage)
            self.assertEqual((await score([9, 7], normalize=False)).data[0].score, 1.0)
            await score([9, 7], salt="two")
            await score([9, 7], query=11)
            await score([9, 6])
            self.assertEqual(len(calls), 8)
        asyncio.run(check())

    def test_the_scores_of_all_labels_add_up_to_one(self):
        """A client that asks twice, for one label and then for the other, compares two runs, whose last bits may differ."""
        for labels in ([1024, 1025], [1025, 1024], [7, 1025, 1024]):
            for item, known in zip(self.ask(labels, softmax=True), LOGPROBS.values()):
                self.assertAlmostEqual(sum(item["scores"]), 1, delta=1e-12)
                self.assertEqual(item["score"], item["scores"][0])
                for label, score in zip(labels, item["scores"], strict=True):
                    self.assertAlmostEqual(score, math.exp(known[label]) / sum(math.exp(known[x]) for x in labels), delta=1e-12)

    def test_without_softmax_they_are_the_model_s_probabilities(self):
        for item, known in zip(self.ask([1025, 7], softmax=False), LOGPROBS.values()):
            self.assertEqual(item["scores"], [math.exp(known[1025]), math.exp(known[7])])


if __name__ == "__main__":
    unittest.main()
