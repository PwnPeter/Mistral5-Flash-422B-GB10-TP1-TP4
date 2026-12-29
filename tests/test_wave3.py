"""Final-wave regression tests for the unified native expert path."""

import contextvars
import ctypes
import os
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import test_pager as fixture
import torch
from cpu_pager import pager
from test_launch import launch, option, planned

from ml5_spark import depth, experts, snapshot, warmup

GIB = 2**30


def routes(start, count, repeats=1):
    return torch.arange(start, start + count, dtype=torch.int32).repeat(repeats).reshape(-1, 10)


class Traffic(unittest.TestCase):
    # Reuse the native-section checksum oracle without collecting the seed suite twice.
    open, step, absent = fixture.Pager.open, fixture.Pager.step, fixture.Pager.absent
    misses, check_slots = fixture.Pager.misses, fixture.Pager.check_slots

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.store = fixture.Store(Path(directory.name))

    def test_no_bulk_scan_evicts_twice_decoded_experts(self):
        p = self.open(120, 144)
        layer = p.layers[0]
        self.step(layer, routes(0, 120))
        self.step(layer, routes(0, 120))
        before = layer.table.clone()
        scan = routes(0, 512, 40)
        self.step(layer, scan)
        score = pager._integers(kind=ctypes.c_double)
        pager.library().ml5_scores(p.host, 0, score)
        self.assertEqual(score[120:], [0.] * (512 - 120))
        self.step(layer, torch.cat((scan, routes(480, 10, 4096))))
        self.assertTrue(torch.equal(before, layer.table))
        self.misses(p)
        self.step(layer, routes(0, 120))
        self.assertEqual(self.misses(p), (0, 0))

    def test_excess_frequency_still_warms_unprotected_slots(self):
        p = self.open(120)
        layer = p.layers[0]
        self.step(layer, torch.cat((routes(0, 512, 40), routes(410, 10, 1000))))
        self.assertFalse(set(range(410, 420)).intersection(self.absent(layer)))
        self.assertEqual(int((layer.table[120:512] >= 0).sum()), 10)

    def test_zipf_prior_is_once_by_observed_rank_with_equal_ties(self):
        p = self.open(120)
        layer = p.layers[0]
        ids = torch.cat((routes(0, 512, 20), routes(450, 10, 200), routes(190, 10, 100)))
        self.step(layer, ids)
        scores = pager._integers(kind=ctypes.c_double)
        pager.library().ml5_scores(p.host, 0, scores)
        weights = [rank ** -.841641914224085 for rank in range(1, 513)]
        probabilities = [w / sum(weights) for w in weights]
        self.assertAlmostEqual(sum(1 - (1 - p) ** 120 for p in probabilities), 80)
        decay = 2 ** (-1 / 512)
        credit = (1 - decay**16) / (1 - decay)
        before = scores[:]
        self.step(layer, ids)
        pager.library().ml5_scores(p.host, 0, scores)
        for first, rank, count in ((450, 10, 220), (190, 20, 120)):
            evidence = credit * 3 * (count - ids.numel() // 512) / len(ids)
            expected = 1 - (1 - probabilities[rank - 1]) ** 30 + evidence
            for e in range(first, first + 10):
                self.assertAlmostEqual(before[e], expected)
                self.assertAlmostEqual(scores[e], expected * decay**16 + evidence)
        self.assertEqual(scores[0], 0.)

    def test_scoring_router_order_is_independent_of_cache_and_padding(self):
        for mode in ("pread", "uring"):
            with self.subTest(mode=mode), mock.patch.dict(os.environ, ML5_PAGER_IO=mode):
                self.score()

    def score(self):
        p = self.open(120, 144)
        layer = p.layers[0]
        scoring = layer.scoring = contextvars.ContextVar("score", default=False)
        for ids in (routes(114, 20), routes(60, 200)):
            ids[0, :3] = -1
            partitions = []
            for start in (0, 210):
                self.step(layer, routes(start, 120))
                token = scoring.set(True)
                masks = []

                def compute(prepared, where, output):
                    masks.append((where >= 0).clone())
                    fixture.compute(prepared, where, output)

                if len(ids) > pager.STEP_TOKENS:
                    layer.prefetch(ids)
                    self.assertIsNone(layer.prompt)
                else:
                    layer.ask(ids)
                output = torch.empty((len(ids), 1), dtype=torch.float64)
                layer.apply(compute, ids, output)
                scoring.reset(token)
                self.check_slots(layer)
                self.assertTrue(torch.equal(output, self.store.sums[3][ids.long()].sum(1, keepdim=True)))
                self.assertEqual(len(masks), 1 if len(ids) == 2 else 4)
                partitions.append(torch.stack(masks))
            self.assertTrue(torch.equal(*partitions))
            self.assertTrue(torch.equal(partitions[0].sum(0), (ids >= 0).long()))
        scoring.set(True)
        self.step(layer, torch.full((32, 10), -1, dtype=torch.int32))


    def test_6k_then_chunked_25k_then_decode_on_both_read_engines(self):
        # The real prompt lengths and fanout, with small random four-plane records.
        # Rotate layers to displace both shared waves, forcing all cold reads again.
        for mode, depth in (("pread", 0), ("uring", 128)):
            with self.subTest(mode=mode), mock.patch.dict(os.environ, ML5_PAGER_IO=mode):
                p = self.open(330, 144)
                self.assertEqual(fixture.io(p)[0], depth)
                for layer in p.layers:
                    for _ in range(2):
                        self.step(layer, routes(0, 120), ahead=True)
                self.misses(p)
                before = pager.library().ml5_read_calls(p.host)
                for chunk, n in enumerate((6500, 16384, 9216, 16384, 9216)):
                    ids = (torch.arange(n * 10, dtype=torch.int32) % 512).reshape(n, 10)
                    for visit in range(37):
                        layer = p.layers[(chunk * 37 + visit) % len(p.layers)]
                        layer.prefetch(ids)
                        self.step(layer, ids)
                        record = p.entries[layer.number]["bytes"]
                        self.assertEqual(self.misses(p), (182, 182 * record))
                    fixture.Pager.check_nothing_is_left(self, p)
                self.assertGreater(pager.library().ml5_read_calls(p.host) - before, 8192)
                for layer in p.layers:
                    self.step(layer, routes(0, 120), ahead=True)
                    self.assertEqual(self.misses(p), (0, 0))
                p.close()

    def test_one_and_two_uring_misses_get_more_parallel_reads_without_extra_bytes(self):
        for mode, piece in (("pread", 32768), ("uring", 8192)):
            with mock.patch.dict(os.environ, ML5_PAGER_IO=mode):
                p = self.open(120, 144)
                layer = p.layers[1]
                self.misses(p)
                for count in (1, 2):
                    ids = torch.tensor([[*range(10 - count), *self.absent(layer)[:count]]], dtype=torch.int32)
                    calls = pager.library().ml5_read_calls(p.host)
                    self.step(layer, ids, ahead=True)
                    record = p.entries[layer.number]["bytes"]
                    self.assertEqual(self.misses(p), (count, count * record))
                    self.assertEqual(pager.library().ml5_read_calls(p.host) - calls, count * -(-record // piece))
                p.close()

    def test_completion_requires_every_suffix_and_rejects_invalid_tickets(self):
        with tempfile.TemporaryDirectory() as tmp:
            replay = str(Path(tmp, "ring"))
            subprocess.run(["clang", "-std=c11", "-O2", "-D_GNU_SOURCE", "-Wall", "-Wextra", "-Werror",
                            "-pthread", Path(__file__).with_name("ring_replay.c"), "-o", replay, "-lm"], check=True)
            subprocess.run([replay], check=True)
            for case, message in (("eof", "file ends"), ("oversize", "oversized"), ("bad", "ticket"), ("duplicate", "ticket")):
                result = subprocess.run([replay, case], capture_output=True, text=True)
                self.assertEqual(result.returncode, -signal.SIGABRT)
                self.assertIn(message, result.stderr)


class Profiles(unittest.TestCase):
    def test_25k_peak_is_separate_from_kv_and_watchdog(self):
        for free in range(75, 123):
            plan = launch.memory_plan(2, planned(), available=free)
            self.assertEqual((plan["KV cache"], plan["prefill peak"], plan["guard"]), (4, 2, 12))
            self.assertEqual(plan["experts"], min(68, free - 48))
            self.assertLessEqual(sum(plan.values()), free)
        self.assertEqual(launch.CHUNK[2], 16384)
        self.assertEqual(launch.memory_plan(2, planned(kv_gib=6), 115)["experts"], 65)
        for free in range(103, 123):
            plan = launch.memory_plan(1, planned(), available=free)
            self.assertLessEqual(sum(plan.values()), free)
            self.assertLessEqual(plan["experts"], 50)
            self.assertEqual((plan["load peak"], plan["guard"]), (7, 12))

    def test_only_a_pressured_eager_pair_releases_idle_segments_once(self):
        p = SimpleNamespace(tp=2, parts=1, reclaimed=False, device="cuda")
        def mem(gib):
            return f"MemAvailable: {gib * 2**20} kB\n"
        with (mock.patch.object(pager, "pager", return_value=p),
              mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False) as captured,
              mock.patch.object(torch.cuda, "memory_reserved", return_value=80 * GIB),
              mock.patch.object(torch.cuda, "memory_allocated", return_value=80 * GIB) as used,
              mock.patch.object(torch.cuda, "empty_cache") as release,
              mock.patch.object(Path, "read_text", return_value=mem(13)) as proc):
            pager.prepare_long_prefill()
            used.return_value = 79 * GIB
            for tp, parts, capture, available in ((1, 1, False, 13), (3, 1, False, 13), (2, 2, False, 14),
                                                  (2, 1, True, 13), (2, 1, False, 16)):
                p.tp, p.parts, captured.return_value, proc.return_value = tp, parts, capture, mem(available)
                pager.prepare_long_prefill()
            release.assert_not_called()
            proc.return_value = mem(15)
            pager.prepare_long_prefill()
            pager.prepare_long_prefill()
            release.assert_called_once()

    def test_fixed_depth_obeys_the_actual_user_limit(self):
        for tp in (1, 2, 3):
            args = planned(stream=False, tp=tp, mtp=3, vllm=["--max_num_seqs=2"])
            launch.check_pager_depth(args)
            for value in ("4", "0", "9", "NaN"):
                args.vllm = ["--max-num-seqs", value]
                with self.assertRaises(SystemExit):
                    launch.check_pager_depth(args)

    def test_paged_chain_is_opt_in_and_does_not_change_resident_commands(self):
        for layout in ("a", "ca", "abd", "cab", "abdc"):
            nodes = launch.load_nodes(layout)
            for node in nodes:
                args = planned(env=[("ML5_PAGER_IO", "uring")])
                command, env = launch.rank_command(nodes, node, args)
                self.assertEqual(env["VLLM_ML5_SHORT_PROFILE"], "1")
                self.assertEqual(env["ML5_PREFILL_SCRATCH"], "1")
                self.assertEqual("--security-opt" in command, len(nodes) < 3)
                self.assertEqual("ML5_EXPERT_STORE" in env, len(nodes) < 3)
                self.assertEqual("VLLM_ML5_TP1_TRIALS" in env, len(nodes) == 1)
                self.assertNotIn("--language-model-only", command)
                if len(nodes) != 3:
                    continue
                args.paged_tp3 = True
                hybrid, settings = launch.rank_command(nodes, node, args)
                self.assertEqual(settings["ML5_EXPERT_STORE"], "/packs")
                self.assertNotIn("ML5_LOAD_EXCHANGE", settings)
                self.assertEqual(settings["ML5_MIN_FREE_GIB"], "10")
                self.assertEqual(settings["ML5_PAGER_STEP_TOKENS"], "12")
                self.assertEqual(option(hybrid, "--max-num-batched-tokens"), "8192")
                self.assertEqual(option(hybrid, "--max-num-seqs"), "4")
                self.assertIn("--security-opt", hybrid)
                args.env = []
                self.assertNotIn("--security-opt", launch.rank_command(nodes, node, args)[0])
                self.assertEqual(launch.memory_plan(3, args, 106)["experts"], 64)

    def test_tp3_preserves_every_native_lane_and_only_pads_missing_tiles(self):
        shapes = [(1, 7168, 32), (1, 7168, 2), (1, 64, 3584), (1, 64, 224)]
        planes = [torch.randint(256, shape, dtype=torch.uint8) for shape in shapes]
        for tp in (1, 2, 3):
            widths = [7168 // tp] * tp if tp < 3 else [2432, 2432, 2304]
            shards = [experts.rank_planes(planes, tp, rank) for rank in range(tp)]
            for i, original in enumerate(planes):
                dim, factor = [(1, 1), (1, 1), (2, 2), (2, 32)][i]
                kept = []
                for rank, width in enumerate(widths):
                    data = shards[rank][i]
                    self.assertEqual(data.shape[dim] * factor, [0, 7168, 3584, 2560][tp])
                    real, pad = data.tensor_split([width // factor], dim)
                    self.assertTrue(torch.all(pad == (127 if i % 2 else 0)))
                    kept.append(real)
                self.assertTrue(torch.equal(torch.cat(kept, dim=dim), original))

    def test_tp1_needs_matching_cost_evidence_even_with_perfect_acceptance(self):
        for trials, duration, result in (("0", .48, 1), ("1", .48, 2), ("1", .65, 1)):
            with (mock.patch.object(depth, "TP1_TRIALS", trials), mock.patch.object(depth, "EXPLORE", 256)):
                controller = depth.DepthController([3], .27)
                controller.finished([16384])
                controller.finished([9216, 2])
                controller.finished([])
                self.assertEqual(controller.steps, 0)
                now = 0.
                for k, elapsed in ((1, .473), (2, duration)):
                    for _ in range(3):
                        self.assertEqual(controller.plan(3, {"a": 1}), k if trials == "1" else 1)
                        now += elapsed
                        with mock.patch.object(depth, "perf_counter", return_value=now):
                            controller.finished([k + 1])
                        controller.observe(k, k)
                self.assertEqual(controller.choose(3), result)
                self.assertEqual(controller.choose(1), 1)
                self.assertEqual(controller.choose(3, 2), 1)  # no two-user price

    def test_large_buffers_are_private_and_hint_before_the_first_read(self):
        for dtype in (torch.uint8, torch.bfloat16):
            with mock.patch.object(snapshot, "huge", wraps=snapshot.huge) as hint:
                t = snapshot.host_buffer((2048, 1024), dtype)
                hint.assert_called_once()
                self.assertEqual((t.device.type, t.dtype), ("cpu", dtype))
                t[1024].fill_(7)
                self.assertTrue(torch.all(t[1024] == 7))
                self.assertEqual(snapshot.host_buffer((2,), dtype).numel(), 2)
                hint.assert_called_once()

    def test_first_request_buffers_are_private_and_follow_rank_shape(self):
        for tp in (1, 2, 3, 4):
            config = SimpleNamespace(parallel_config=SimpleNamespace(
                decode_context_parallel_size=1, prefill_context_parallel_size=1, cp_kv_cache_interleave_size=1),
                model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_kpool=4)))
            build = mock.Mock()
            warmup._chunk(config, "cpu", build)
            self.assertEqual({(c.args[8], c.args[1].storage_offset()) for c in build.call_args_list},
                             {(n, offset) for n in (1, 15, 16) for offset in (0, 1)})
            for call in build.call_args_list:
                self.assertEqual(call.kwargs, {"num_reqs": 1, "COMPRESS_RATIO": 4})
                self.assertEqual(call.args[5].numel(), call.args[8])
                self.assertEqual(call.args[2].tolist(), [0, call.args[4].numel()])
            conv = torch.full((4, 5, 192 // tp), 7, dtype=torch.bfloat16).transpose(1, 2)
            exporter = SimpleNamespace(state_len=3, export=mock.Mock())
            layer = SimpleNamespace(_conv_state_and_weight=lambda: (conv, conv), _checkpoint_exporter=exporter)
            runner = SimpleNamespace(model=SimpleNamespace(modules=lambda: [layer]), device="cpu", vocab_size=256)
            warmup._checkpoint(runner, lambda *x: x)
            state = exporter.export.call_args.kwargs["conv_state"]
            self.assertEqual(state.stride(), conv.stride())
            self.assertNotEqual(state.data_ptr(), conv.data_ptr())
            self.assertEqual(exporter.export.call_args.kwargs["raw_qkv"].shape, (3, 192 // tp))
            state.zero_()
            self.assertTrue(torch.all(conv == 7))
            compute = mock.Mock()
            warmup._scores(runner, compute, 128)
            args, kw = compute.call_args
            self.assertEqual((args[0].shape, args[1], args[2].dtype), ((1, 256), 0, torch.int64))
            self.assertEqual(kw["max_per_req_token_ids"], 2)
            self.assertEqual(kw["logprob_token_ids_state"].token_ids.gpu[0, :2].tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main()
