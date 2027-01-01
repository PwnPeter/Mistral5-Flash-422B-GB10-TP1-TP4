# SPDX-License-Identifier: Apache-2.0
"""CopySuffix vs MTP telemetry isolation, bounded graph cardinality, and empty-residual resampling."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/sparknet"), str(ROOT / "tests")]

import runner  # noqa: E402
import spark  # noqa: E402
import torch  # noqa: E402

from ml5_spark import copy_verify as cv  # noqa: E402
from ml5_spark import depth, launch  # noqa: E402
from test_launch import option, planned  # noqa: E402
from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu  # noqa: E402


class CopyVerifyTelemetryTest(unittest.TestCase):
    def test_copy_observations_never_perturb_mtp_acceptance_ema(self):
        with mock.patch.object(depth, "LANES", True):
            c = depth.DepthController([3], cost=0.12)
            c.plan(3, {"r0": 4})
            before_global = (c.first, c.again, c.third)
            before_lane = (c.lanes["r0"].first, c.lanes["r0"].again, c.lanes["r0"].third)

            for _ in range(10):
                c.observe_copy(6, 6)
            self.assertEqual((c.first, c.again, c.third), before_global)
            self.assertEqual((c.lanes["r0"].first, c.lanes["r0"].again, c.lanes["r0"].third), before_lane)
            snap = c.telemetry_snapshot()
            self.assertEqual(snap["copy_proposed_steps"], 10)
            self.assertEqual(snap["copy_proposed_tokens"], 60)
            self.assertEqual(snap["copy_accepted_tokens"], 60)
            self.assertAlmostEqual(snap["copy_acceptance_rate"], 1.0)
            self.assertEqual(snap["mtp_verified_steps"], 0)
            self.assertEqual(snap["mtp_verified_tokens"], 0)

            c.observe(3, 1, "r0")
            snap2 = c.telemetry_snapshot()
            self.assertEqual(snap2["mtp_verified_steps"], 1)
            self.assertEqual(snap2["mtp_verified_tokens"], 3)
            self.assertEqual(snap2["mtp_accepted_tokens"], 1)
            self.assertAlmostEqual(snap2["mtp_acceptance_rate"], 1 / 3)
            # Copy counters unchanged by MTP observation.
            self.assertEqual(snap2["copy_proposed_steps"], 10)
            self.assertEqual(snap2["copy_accepted_tokens"], 60)

    def test_scheduler_routes_copy_and_mtp_steps_to_disjoint_telemetry(self):
        """Real vLLM scheduler update_from_output records copy windows in observe_copy, not observe."""
        import test_copy_verify_and_det as _cv_det

        helper = _cv_det.CopyVerify()
        helper._cleanups = []
        engine, _ = helper.engine(_cv_det.REPEATS)
        try:
            controller = engine.scheduler.depth_controller
            plan, _ = engine.step()
            self.assertEqual(plan.ml5_copy_windows, {"0": (6, 31, False)})
            before = (controller.first, controller.again, controller.third)
            helper.answer(engine, plan, [201, 202, 203, 9])
            self.assertEqual((controller.first, controller.again, controller.third), before)
            snap = controller.telemetry_snapshot()
            self.assertEqual(snap["copy_proposed_steps"], 1)
            self.assertEqual(snap["copy_proposed_tokens"], 6)
            self.assertEqual(snap["copy_accepted_tokens"], 3)
            self.assertEqual(snap["mtp_verified_steps"], 0)
        finally:
            helper.doCleanups()


class GraphCardinalityHygieneTest(unittest.TestCase):
    def test_startup_cudagraph_grids_are_strictly_bounded_across_all_tp(self):
        """Every TP layout captures a small finite startup graph grid with zero unbounded growth."""
        for tp, chosen in ((4, "abdc"), (3, "abd"), (2, "ab"), (1, "a")):
            nodes = launch.load_nodes(chosen)
            cmd, _ = launch.rank_command(nodes, nodes[0], planned())
            comp = json.loads(option(cmd, "--compilation-config"))
            spec = json.loads(option(cmd, "--speculative-config"))
            decode_reqs = comp["decode_cudagraph_capture_request_sizes"]
            self.assertLessEqual(len(decode_reqs), 6, tp)
            if tp >= 3:
                prefill_toks = comp["prefill_cudagraph_capture_token_sizes"]
                self.assertLessEqual(len(prefill_toks), 16, tp)
                self.assertLessEqual(max(prefill_toks), 16, tp)
            if tp == 4:
                self.assertEqual(spec["num_speculative_tokens"], 6)
                # q = 5, 6, 7 FULL graphs are strictly capped at batch size <= 2.
                self.assertEqual(cv.DRAFT_MAX_K, 6)
            else:
                self.assertEqual(spec["num_speculative_tokens"], 3)


class EmptyResidualResamplingTest(unittest.TestCase):
    """Run the actual patched Triton rejection resampling kernels on CPU (vLLM PR #74688)."""

    def setUp(self):
        best = lambda x, axis, return_indices=False: (x.max(), x.argmax()) if return_indices else x.max()  # noqa: E731
        self.enterContext(
            mock.patch.multiple(
                rsu.tl,
                create=True,
                max=best,
                argmax=lambda x, axis: x.argmax(),
                exp=torch.exp,
                log=torch.log,
                float32=torch.float32,
                float64=torch.float64,
                int1=torch.bool,
                int32=torch.int32,
                int64=torch.int64,
                uint32=torch.int32,
                program_id=lambda axis: torch.tensor(runner.program.id[axis]),
                num_programs=lambda axis: torch.tensor(runner.program.grid[axis]),
                cast=lambda x, dtype: torch.as_tensor(x).to(dtype),
            )
        )
        self.enterContext(
            mock.patch.object(rsu, "tldevice", mock.Mock(log1p=lambda x: torch.log1p(x)))
        )
        # Deterministic Gumbel helper returning (max_val, argmax_idx) in the block.
        def fake_seeded(logits, block, mask, *args, **kwargs):
            vals = torch.where(mask, logits, torch.tensor(float("-inf")))
            idx = vals.argmax()
            return vals[idx], idx

        self.enterContext(mock.patch.object(rsu, "_seeded_resample_argmax", side_effect=fake_seeded))

    def _run_resample(self, target_logits: torch.Tensor, draft_logits: torch.Tensor, temp: float = 1.0) -> int:
        vocab = target_logits.shape[1]
        block_size = 1024
        num_blocks = (vocab + block_size - 1) // block_size
        padded_blocks = 1 << (num_blocks - 1).bit_length()
        local_argmax = torch.full((1, num_blocks), -1, dtype=torch.int32)
        local_max = torch.full((1, 2 * num_blocks), float("-inf"), dtype=torch.float32)

        target_lse = torch.logsumexp(target_logits.float(), dim=-1)
        draft_lse = torch.logsumexp(draft_logits.float(), dim=-1)
        sampled = torch.full((1, 2), -1, dtype=torch.int64)
        num_sampled = torch.tensor([0], dtype=torch.int32)
        cu_num_logits = torch.tensor([0, 2], dtype=torch.int32)
        expanded_idx = torch.tensor([0, 0], dtype=torch.int32)
        draft_sampled = torch.tensor([0, 1500], dtype=torch.int64)
        temp_t = torch.tensor([temp], dtype=torch.float32)
        seed_t = torch.tensor([42], dtype=torch.int64)
        pos_t = torch.tensor([0, 1], dtype=torch.int64)
        cum_log_p = torch.zeros(2, dtype=torch.float32)
        dummy = torch.zeros(1, dtype=torch.int32)

        rsu._resample_kernel[(1, num_blocks)](
            local_argmax,
            local_argmax.stride(0),
            local_max,
            local_max.stride(0),
            target_logits,
            target_logits.stride(0),
            target_lse,
            draft_logits.unsqueeze(1),
            draft_logits.numel(),
            vocab,
            vocab,
            None,
            draft_lse,
            num_sampled,
            cu_num_logits,
            expanded_idx,
            draft_sampled,
            temp_t,
            seed_t,
            pos_t,
            cum_log_p,
            dummy,
            0,
            dummy,
            dummy,
            0,
            0,
            vocab,
            BLOCK_SIZE=block_size,
            HAS_DRAFT_LOGITS=True,
            USE_FP64=False,
            USE_BLOCK_VERIFICATION=False,
            CONTEXT_WIDTH=0,
            WATERMARK=False,
            DEDUPLICATE_CONTEXTS=False,
            SKIP_MASKED_BLOCKS=True,
            draft_temp_ptr=temp_t,
        )
        rsu._insert_resampled_kernel[(1,)](
            sampled,
            sampled.stride(0),
            num_sampled,
            local_argmax,
            local_argmax.stride(0),
            local_max,
            local_max.stride(0),
            num_blocks,
            cu_num_logits,
            expanded_idx,
            temp_t,
            PADDED_RESAMPLE_NUM_BLOCKS=padded_blocks,
        )
        return int(sampled[0, 0].item())

    def test_empty_residual_falls_back_to_target_support_never_token_zero(self):
        """When q == p to FP32 precision, max(p - q, 0) is -inf everywhere; draw MUST stay in target support."""
        vocab = 2048
        target = torch.full((2, vocab), float("-inf"), dtype=torch.float32)
        target[0, 1500] = 3.0
        target[0, 1501] = 2.0
        draft = target[:1].clone()  # exact cover -> residual == -inf in every block!
        drawn = self._run_resample(target, draft, temp=1.0)
        self.assertIn(drawn, (1500, 1501))

    def test_nonempty_residual_prefers_residual_over_target_only_blocks(self):
        """When block 1 has positive residual mass, block 0's target-only fallback MUST NOT override it."""
        vocab = 2048
        target = torch.full((2, vocab), float("-inf"), dtype=torch.float32)
        target[0, 10] = 4.0  # block 0: fully covered by draft -> residual empty
        target[0, 1700] = 1.0  # block 1: under-covered by draft -> positive residual!
        draft = torch.full((1, vocab), float("-inf"), dtype=torch.float32)
        draft[0, 10] = 5.0
        draft[0, 1700] = -4.0
        drawn = self._run_resample(target, draft, temp=1.0)
        self.assertEqual(drawn, 1700)

    def test_greedy_non_bonus_keeps_existing_target_argmax_untouched(self):
        vocab = 2048
        target = torch.zeros((2, vocab), dtype=torch.float32)
        draft = torch.zeros((1, vocab), dtype=torch.float32)
        drawn = self._run_resample(target, draft, temp=0.0)
        self.assertEqual(drawn, -1)  # greedy non-bonus returns immediately without overwriting sampled


if __name__ == "__main__":
    unittest.main()
