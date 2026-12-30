# SPDX-License-Identifier: Apache-2.0
"""A request that repeats itself drafts from its own text: vLLM's own scheduler, sampler and MTP loop, and our kernel, on
the CPU. tests/test_sm121.py has the kernel alone, against a search written out in Python."""

import unittest
from unittest import mock

import runner  # before anything of vLLM
import test_sm121
import torch

from ml5_spark import launch, sm121
from test_launch import planned

setUpModule, tearDownModule = test_sm121.setUpModule, test_sm121.tearDownModule

# The model of this harness says 0 to everything, so that is the token after the prompt.
PASSAGE = [*range(101, 121), 0, *range(121, 131)]
REPEATS = PASSAGE + [*range(201, 211)] + PASSAGE[:20]


class CopySuffix(unittest.TestCase):
    CONFIG = {"method": "mtp", "num_speculative_tokens": 3, "draft_sample_method": "probabilistic"}

    def engine(self, minimum: int, *prompts: list[int], temperature: float = 0.0) -> runner.Engine:
        """After the prompts and their first tokens."""
        self.enterContext(mock.patch.object(sm121, "COPY_SUFFIX", minimum))
        self.enterContext(mock.patch.object(runner.Quiet, "cuda_stream", 0, create=True))
        engine = runner.Engine(overlap=False, speculative_config=self.CONFIG)
        # The MTP layer has no weights here. Let it always draft 0.
        zero = lambda logits, *args, **kwargs: torch.zeros(len(logits), dtype=torch.int64)  # noqa: E731
        self.enterContext(mock.patch("vllm.v1.worker.gpu.spec_decode.speculator.gumbel_sample", zero))
        for i, prompt in enumerate(prompts):
            engine.add(str(i), prompt)
        engine.step()
        engine.runner.sampler.sampling_states.temperature.gpu.fill_(temperature)
        return engine

    def drafts(self, engine: runner.Engine) -> list[list[int]]:
        engine.draft()
        states = engine.runner.req_states
        return [states.draft_tokens[states.req_id_to_index[name]].tolist() for name in sorted(states.req_id_to_index)]

    def test_what_followed_last_time_is_drafted(self):
        self.assertEqual(self.drafts(self.engine(16, REPEATS, [*range(300, 340)])), [[121, 122, 123], [0, 0, 0]])

    def test_a_match_shorter_than_the_minimum_leaves_the_mtp_drafts(self):
        self.assertEqual(self.drafts(self.engine(22, REPEATS)), [[0, 0, 0]])  # 21 tokens match

    def test_off_means_off(self):
        engine = self.engine(0, REPEATS)
        with mock.patch.object(sm121, "copy_suffix") as copy:
            self.assertEqual(self.drafts(engine), [[0, 0, 0]])
        copy.assert_not_called()

    def test_the_scheduler_still_decides_how_many(self):
        engine = self.engine(16, REPEATS)
        engine.runner.execute_model_state = engine.runner.execute_model_state._replace(num_spec_tokens_to_schedule=2)
        self.assertEqual(self.drafts(engine), [[121, 122, -1]])

    def test_the_verifier_of_a_sampled_request_reads_that_the_draft_was_certain(self):
        from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

        for sharded in (False, True):  # with each of the two Sparks verifying half of the requests
            with self.subTest(sharded=sharded):
                engine = self.engine(16, REPEATS, [*range(300, 340)], [*range(400, 440)], temperature=0.7)
                cache = DraftLogitsCache(4, 3, 512, dtype=torch.bfloat16, fill=0.0, device="cpu", sharded=sharded)
                engine.runner.speculator.draft_logits = cache
                self.assertEqual(self.drafts(engine), [[121, 122, 123], [0, 0, 0], [0, 0, 0]])
                slot = engine.runner.req_states.req_id_to_index["0"]
                row = int(cache.row_mapping[slot]) if sharded else slot
                self.assertEqual(row == slot, not sharded)
                chance = torch.softmax(cache.values.float() / 0.7, -1)
                self.assertEqual([p.nonzero().flatten().tolist() for p in chance[row]], [[121], [122], [123]])
                chance[row] = 1 / 512
                self.assertTrue(torch.equal(chance, torch.full_like(chance, 1 / 512)), "another request's logits changed")

    def test_the_history_is_where_a_scan_of_it_is_fast(self):
        """vLLM keeps it in the host's memory unless its drafter asks for it on the GPU."""
        from vllm.v1.worker.gpu import model_runner

        for minimum, dense in ((16, True), (0, False)):
            with self.subTest(minimum=minimum), mock.patch.object(model_runner, "RequestState", wraps=model_runner.RequestState) as states:
                self.engine(minimum)
                self.assertEqual(states.call_args.kwargs["use_dense_all_token_ids"], dense)

    def test_every_layout_copies_by_default_but_the_reference(self):
        for layout in ("abdc", "bdc", "ab", "a"):
            nodes = launch.load_nodes(layout)
            _, env = launch.rank_command(nodes, nodes[0], planned())
            self.assertEqual(env["VLLM_ML5_COPY_SUFFIX"], "16")
        self.assertEqual(launch.REFERENCE["VLLM_ML5_COPY_SUFFIX"], "0")


if __name__ == "__main__":
    unittest.main()
