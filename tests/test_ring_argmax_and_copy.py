# SPDX-License-Identifier: Apache-2.0
"""Pruned Wave 19 kernels on the CUDA shim (8*T argmax, K<=6 copy-verify, GDP ring, ctx depth)."""

import ctypes
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml5_spark import argmax, copy_verify as cv, depth, ring_kernels  # noqa: E402


def setUpModule():
    tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(tmp.cleanup)
    lib = Path(tmp.name) / "libml5_ring_kernels.so"
    subprocess.run([
        "clang++", "-x", "c++", "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Werror",
        "-Wno-unknown-pragmas", "-DML5_CPU_SHIM", "-I", ROOT / "tests/cuda_shim", "-shared", "-fPIC",
        "-o", lib, ROOT / "csrc/ml5_ring_kernels.cu",
    ], check=True)
    unittest.enterModuleContext(mock.patch.dict(os.environ, ML5_RING_LIB=str(lib)))
    ring_kernels.library.cache_clear()
    unittest.addModuleCleanup(ring_kernels.library.cache_clear)
    assert ring_kernels.library().cpu


class Copies(unittest.TestCase):
    def test_policy_limits_ties_and_tool_reservation(self):
        self.assertEqual([cv.multi_r_cap(b) for b in range(9)], [0, 7, 14, 21, 20, 25, 30, 32, 32])
        for batch in range(1, 8):
            for match in (5, 6, 32):
                for room in range(9):
                    for k in range(8):
                        expect = min(k, room, 6) if 1 <= batch <= 6 and match >= 6 and min(room, k) >= 4 else 0
                        self.assertEqual(cv.deep_copy_promotion_target(batch, match, k, room), expect)
        lane = cv.DeepCopyPromoLane
        lanes = [lane(2, 6, n, 6) for n in (6, 9, 9)] + [lane(3, 0, 0, 0, True)]
        self.assertEqual(cv.plan_deep_copy_promotions(lanes, 10, 17), 14)
        self.assertEqual([l.used_k for l in lanes[:3]], [2, 6, 2])
        self.assertEqual(cv.plan_deep_copy_promotions(lanes, 10, 18), 18)
        lanes.append(lane(2, 0, 0, 6))
        self.assertEqual(cv.plan_deep_copy_promotions(lanes, 24, 32), 21)
        self.assertEqual(cv.plan_deep_copy_promotions(lanes, 25, 32), 25)
        self.assertEqual(cv._suffix([0] * 40, 6), (32, 1))
        self.assertEqual(cv._suffix([1, 2, 3, 4] * 3, 6), (8, 4))
        self.assertEqual(cv._suffix(list(range(64)), 6), (0, 0))

    def test_six_token_match_with_mixed_batches(self):
        phrase = [1, 2, 3, 4, 5, 6]
        for batch in range(2, 7):
            running = [SimpleNamespace(
                request_id=str(i), prefill_token_ids=phrase + [7] + phrase if not i else list(range(13)),
                spec_token_ids=[-1] * 2, is_prefill_chunk=False, num_tokens=13,
                num_output_placeholders=0, num_computed_tokens=12, max_tokens=50, num_output_tokens=1,
                use_structured_output=False, mm_features=[], prompt_embeds=None,
                sampling_params=SimpleNamespace(temperature=0.5),
            ) for i in range(batch)]
            with mock.patch.object(cv, "COPY_SUFFIX", 6):
                self.assertEqual(cv.copy_windows(running, 6, 20, 32, ()), {"0": (6, 7, True)})
                self.assertEqual(cv.copy_windows(running, 6, 18, 32, ()), {"0": (4, 7, True)})
                self.assertFalse(cv.copy_windows(running, 6, 20, 32, {"0"}))
                self.assertFalse(cv.copy_windows(running, 6, 20, 3 * batch + 3, ()))
            with mock.patch.object(cv, "COPY_SUFFIX", 16):
                self.assertFalse(cv.copy_windows(running, 6, 20, 32, ()))

    def test_ring_every_rejection_wrap_and_zero_copy(self):
        self.assertEqual((cv.DRAFT_MAX_K, cv.GDP_RING_SLOTS), (6, 8))
        ref = torch.randn(7, 69, 3).bfloat16()
        ring = cv.GdpConvRing(ref)
        storage = ring.states.data_ptr()
        for k in range(7):
            x = torch.randn(7, k + 1, 69).bfloat16()
            heads = ring.heads.clone()
            ring.step(x)
            histories = torch.cat((ref, x.transpose(1, 2)), dim=-1)
            for i in range(k + 2):
                self.assertTrue(torch.equal(ring.states[range(7), (heads + i) % 8], histories[..., i:i + 3]))
            accepted = torch.arange(7, dtype=torch.int32) % (k + 1)
            snapshot = ring.states.clone()
            ring.rollback(accepted)
            self.assertEqual(storage, ring.states.data_ptr())
            # Unwritten slots can contain NaNs. Compare every bit, including those slots.
            self.assertTrue(torch.equal(snapshot.view(torch.int16), ring.states.view(torch.int16)))
            self.assertTrue(torch.equal(ring.heads, (heads + 1 + accepted) % 8))
            ref = torch.stack([h[:, 1 + a:4 + a] for h, a in zip(histories, accepted.tolist())])
            self.assertTrue(torch.equal(ref, ring.states[range(7), ring.heads]))
        with self.assertRaises(ValueError):
            ring.step(torch.zeros(7, 8, 69, dtype=torch.bfloat16))
        ring.step(x)
        for bad in (-1, 7):
            with self.assertRaisesRegex(RuntimeError, "accepted"):
                ring.rollback(bad)
        ring.rollback(6)

    def test_sampled_copy_sharded_logits_and_stale_owner(self):
        state = SimpleNamespace(
            req_id_to_index={"x": 1}, draft_tokens=torch.zeros(2, 6, dtype=torch.int64),
            total_len=SimpleNamespace(gpu=torch.tensor([0, 9], dtype=torch.int32)),
            all_token_ids=SimpleNamespace(gpu=torch.tensor([[0] * 9, [15, 16, 17] * 3], dtype=torch.int32)),
        )
        cache = SimpleNamespace(values=torch.ones(1, 6, 32, dtype=torch.bfloat16),
                                row_mapping=torch.tensor([-1, 0]), inverse_row_mapping=torch.tensor([0]),
                                shard_mapping_np=[1, 0], _shard_idx=0)
        for live in (False, True):
            cache.inverse_row_mapping.fill_(int(live))
            cv.install_copies({"x": (6, 3, True)}, {"x": [-1] * 5}, state, cache)
            self.assertEqual(state.draft_tokens[1].tolist(), [15, 16, 17, 15, 16, -1])
            if live:
                self.assertEqual(cache.values[0, :5].float().softmax(-1).nonzero()[:, 1].tolist(), [15, 16, 17, 15, 16])
                self.assertTrue(cache.values[0, 5].eq(1).all())
            else:
                self.assertTrue(cache.values.eq(1).all())


class Depth(unittest.TestCase):
    def test_scan_cost_is_continuous_and_reaches_choose_and_plan(self):
        with mock.patch.multiple(depth, LANES=True, MIN_DEPTH=2, EXPLORE=0, TP1_TRIALS=None, LONG_COST=.10):
            for batch in (1, 4):
                c = depth.DepthController([3], .12)
                c._resident_tries = 6
                times = [c.relative_time(3, batch, context_tokens=n) for n in (0, 2048, 2049, 32768, 102400, 200000)]
                self.assertEqual(times[0], times[1])
                self.assertLess(times[2] - times[1], 1e-6)
                self.assertTrue(all(x < y for x, y in zip(times[1:], times[2:])))
                self.assertEqual(c.relative_time(2, batch, context_tokens=102400), 1)
                c.first, c.again, c.third = .8, .7, .53
                self.assertEqual(c.choose(3, batch), 3)
                self.assertEqual(c.choose(3, batch, context_tokens=102400), 2)
                sched = dict.fromkeys("abcd"[:batch], 3)
                c.plan(3, sched)
                for lane in c.lanes.values():
                    lane.first, lane.again, lane.third = c.first, c.again, c.third
                self.assertEqual(c.plan(3, sched), 3)
                self.assertEqual(c.plan(3, sched, context_tokens=102400), 2)
                if batch == 4:
                    self.assertGreater(c.relative_time(3, 4, long_context=True, context_tokens=102400), 1.10)


class Argmax(unittest.TestCase):
    def test_local_packets_global_ties_masks_and_alignment(self):
        lib = ring_kernels.library()
        self.assertEqual(lib.ml5_ring_abi(), (20 << 16) | 8)
        g = torch.Generator().manual_seed(7)
        for dtype in (torch.float32, torch.bfloat16):
            for tp, topology in ((1, None), (2, "direct"), (3, "chain3"), (3, "direct"), (4, "ring4")):
                rows, cols = (32 if tp == 4 else 5), 259
                x = torch.randn(rows, tp * cols, generator=g).to(dtype)
                x[0, [0, 33, -1]] = 100
                x[1] = -torch.inf
                x[2, -3:] = 20
                x[3, [67, -2]] = torch.nan
                x[4] = 0
                x[4, 0] = -0.
                shards = [s.contiguous() for s in x.chunk(tp, -1)]
                packets = torch.full((tp, rows + rows % 2), -1, dtype=torch.int64)
                base = 2**24 + 7
                for rank, shard in enumerate(shards):
                    start = base + rank * cols
                    self.assertEqual(lib.ml5_local_argmax_pack(None, shard.data_ptr(), packets[rank].data_ptr(),
                                                             rows, cols, start, x.element_size()), 0)
                    pair = packets[rank, :rows].view(torch.int32).reshape(rows, 2)
                    vals, ids = shard.max(-1)
                    self.assertTrue(torch.equal(pair[:, 1], ids + start))
                    torch.testing.assert_close(pair[:, 0].view(torch.float32), vals.float(), rtol=0, atol=0, equal_nan=True)
                    if rows % 2:
                        self.assertEqual(int(packets[rank, -1]), 0)
                self.assertEqual(packets[0].nbytes, 16 * ((rows + 1) // 2))
                self.assertLessEqual(packets[0].nbytes, 256)
                out = torch.empty(rows, dtype=torch.int64)
                reversed_packets = packets.flip(0)
                self.assertEqual(lib.ml5_reduce_argmax_packets(None, reversed_packets.data_ptr(), out.data_ptr(), rows, tp), 0)
                self.assertTrue(torch.equal(out, x.argmax(-1) + base))

                def gather(local, dim):
                    self.assertEqual(dim, 0)
                    self.assertTrue(torch.equal(local, packets[:1]))
                    return packets

                comm = SimpleNamespace(disabled=False, world_size=tp, topology=topology,
                                       should_all_gather=lambda x, dim: True, all_gather=mock.Mock(side_effect=gather))
                actual = argmax.sharded_argmax(shards[0], base, tp, comm)
                self.assertTrue(torch.equal(actual, out))
                self.assertEqual(comm.all_gather.call_count, int(tp > 1))

    def test_fallback_is_before_post_and_uses_same_packet(self):
        def gather(packet, dim):
            self.assertEqual((dim, packet.nbytes), (0, 16))
            return packet.repeat(2, 1)

        x = torch.tensor([[2., 4., 1.]])
        dist = SimpleNamespace(tensor_model_parallel_all_gather=gather)
        with mock.patch.dict(sys.modules, {"vllm.distributed": dist}):
            self.assertEqual(argmax.sharded_argmax(x, 10, 2, None).tolist(), [11])
        self.assertIsNone(argmax.sharded_argmax(x.repeat(33, 1), 0, 2, None))
        self.assertIsNone(argmax.sharded_argmax(x.half(), 0, 2, None))
        with mock.patch.object(argmax, "ENABLED", False):
            self.assertIsNone(argmax.sharded_argmax(x, 0, 2, None))
        comm = mock.Mock(disabled=False, world_size=2)
        comm.all_gather.side_effect = RuntimeError("after posting")
        with self.assertRaisesRegex(RuntimeError, "after posting"):
            argmax.sharded_argmax(x, 0, 2, comm)


class Scheduler(unittest.TestCase):
    def test_ring_matches_vllm_packed_gdp_across_partial_rejections(self):
        import runner
        from vllm.models.mistral.mistral_large5.nvidia import gdp_decode_prep as prep

        # vLLM checkpoints overlap the seven candidate histories in nine columns.
        packed = torch.randn(1, 8, 9, dtype=torch.bfloat16)
        ring = cv.GdpConvRing(packed[:, :, :3])
        weights = torch.randn(8, 4)
        previous = 1
        with mock.patch.multiple(prep.tl, create=True, float32=torch.float32, exp=torch.exp,
                                 zeros=torch.zeros, reshape=torch.reshape, split=lambda x: x.unbind(-1)):
            for accepted in (0, 6, 2, 5, 1, 4, 3, 0):
                x = torch.randn(7, 8, dtype=torch.bfloat16)
                ring.step(x[None])
                args = (x, x.stride(0), packed, *packed.stride(), weights, torch.tensor([0]), 1,
                        torch.tensor([0, 7]), torch.tensor([previous]), -1, 0, 0, 8, 8, True, False)
                prep._conv(*map(runner.Pointer.of, args))
                ring.rollback(accepted)
                self.assertTrue(torch.equal(ring.states[0, ring.heads[0]], packed[0, :, accepted:accepted + 3]))
                previous = accepted + 1

    def test_patched_processor_packs_after_mask_cap_and_scale(self):
        import runner
        from vllm.model_executor.layers.logits_processor import LogitsProcessor

        x = torch.tensor([[1., 2., 4., 8.]])
        proc = SimpleNamespace(scale=2., soft_cap=3., org_vocab_size=13, _apply_head=lambda *args: x.clone())
        proc._mask_outside_vocab = lambda logits, head: LogitsProcessor._mask_outside_vocab(proc, logits, head)
        head = SimpleNamespace(tp_size=2, shard_indices=SimpleNamespace(num_org_vocab_padding=1, org_vocab_start_index=10))
        comm = mock.Mock(disabled=False, world_size=2)
        comm.all_gather.side_effect = lambda packet, dim: packet.repeat(2, 1)
        group = SimpleNamespace(device_communicator=SimpleNamespace(sparknet_comm=comm))
        with mock.patch.object(runner.parallel_state, "get_tp_group", return_value=group):
            self.assertEqual(LogitsProcessor.get_top_tokens(proc, head, x).tolist(), [12])
            value = comm.all_gather.call_args.args[0].view(torch.float32)[0, 0]
            self.assertEqual(value, (x[0, 2] / 3).tanh() * 3 * 2)
            head.tp_size = 1
            self.assertEqual(LogitsProcessor.get_top_tokens(proc, head, x).tolist(), [12])
            comm.all_gather.assert_called_once()

    def test_only_the_copy_verify_window_grows(self):
        import runner

        config = {"method": "mtp", "num_speculative_tokens": 6, "num_speculative_tokens_per_batch_size": [[1, 4, 3]],
                  "draft_sample_method": "probabilistic"}
        # The harness has no weights: its target says 0, not whatever was in memory. The copy depends on it.
        zero = mock.patch.object(runner.sampler, "gumbel_sample", lambda logits, *a, **kw: torch.zeros(len(logits), dtype=torch.int64))
        with mock.patch.multiple(depth, ENABLED=True, LANES=True, MIN_DEPTH=2), mock.patch.object(cv, "COPY_SUFFIX", 16), zero:
            engine = runner.Engine(2, overlap=False, speculative_config=config)
            passage = list(range(101, 121))
            engine.add("a", passage + [0, *range(201, 211)] + passage, 100)
            engine.add("b", list(range(55, 120)), 100)
            controller = engine.scheduler.depth_controller
            with mock.patch.object(controller, "plan", wraps=controller.plan) as plan:
                first, _ = engine.step()
            self.assertEqual(plan.call_args.kwargs["context_tokens"], 65)
            self.assertIsNone(first.ml5_copy_windows)
            with mock.patch("vllm.v1.worker.gpu.spec_decode.speculator.gumbel_sample",
                            lambda logits, *a, **kw: torch.zeros(len(logits), dtype=torch.int64)):
                engine.draft()
            for req in engine.scheduler.running:
                req.append_output_token_ids(0)
                req.spec_token_ids = [-1] * first.num_spec_tokens_to_schedule
            with mock.patch.object(cv, "COPY_SUFFIX", 0):
                self.assertFalse(cv.copy_windows(engine.scheduler.running, 6, 16384, 32, ()))
            self.assertFalse(cv.copy_windows(engine.scheduler.running, 3, 16384, 32, ()))
            self.assertFalse(cv.copy_windows(engine.scheduler.running, 6, 56, 32, ()))
            second, _ = engine.step()
            self.assertEqual(second.ml5_copy_windows, {"a": (6, 31, False)})
            self.assertLessEqual(second.num_spec_tokens_to_schedule, 3)
            self.assertEqual(second.num_scheduled_tokens, {"a": 7, "b": 1 + first.num_spec_tokens_to_schedule})
            states = engine.runner.req_states
            self.assertEqual(states.draft_tokens[states.req_id_to_index["a"]].tolist(), list(range(201, 207)))


if __name__ == "__main__":
    unittest.main()
