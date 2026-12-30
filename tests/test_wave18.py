# SPDX-License-Identifier: Apache-2.0
"""Wave 18 unified consolidation & frontier test suite.

Covers every synthesized optimization across all three Wave 18 arms:
  - W0->W17 consolidation fixes (GDP fused decode prep, Q2 draft M<=16 + exact native
    BF12+CSR shortlist rescoring, TP2 WORLD=2 fused RoCE/mixer/BF12/release-only Strands,
    chain3 8192 B split + 65536 B quad relay, doorbell-first shared-expert overlap)
  - Strands K=5632 & K=2816 64-register restoration + dependent_load PDL hardening
  - Compact BF12+CSR draft shortlist rescoring (BF16/FP32 DraftLogitsCache parity,
    finite -2^20 background, exact cross-shard argmax)
  - Adaptive depth hysteresis, thinking-boundary regime shifts, and TP4 mixed 14-row C4
  - TP2 next-MoE predictive O_DIRECT pre-staging (slot invariance, prompt reclaim,
    and ASan+UBSan + TSan stress testing on both standalone and TP2 readers)
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/sparknet"), str(ROOT / "tests")]

import test_pager as fixture  # noqa: E402
import test_quantization as quant  # noqa: E402
import test_sm121 as kernels  # noqa: E402
from cpu_pager import pager  # noqa: E402
from ml5_spark import depth, draft, launch, sm121, spatial, strands  # noqa: E402
from patched import pieces, site_packages  # noqa: E402
from test_launch import planned  # noqa: E402


class ConsolidationDefaultsTest(unittest.TestCase):
    """Every W0->W17 consolidation fix is enabled by default and cleanly disabled by --reference."""

    def test_w18_defaults_on_all_tp_layouts(self):
        for chosen, tp in (("abdc", 4), ("abd", 3), ("ab", 2), ("a", 1)):
            nodes = launch.load_nodes(chosen)
            _, env = launch.rank_command(nodes, nodes[0], planned())
            self.assertEqual(env["VLLM_ML5_GDP_FUSED_DECODE_PREP"], "1", tp)
            self.assertEqual(env["VLLM_ML5_MTP_DRAFT_LMHEAD_BITS"], "2", tp)
            self.assertEqual(env["VLLM_ML5_MTP_DRAFT_LMHEAD_MAX_M"], "16", tp)
            self.assertEqual(env["VLLM_ML5_DRAFT_RESCORE_TOPK"], "32", tp)
            self.assertEqual(env["VLLM_ML5_COPY_SUFFIX"], "16", tp)
            self.assertEqual(env["VLLM_ML5_DEPTH_HYSTERESIS"], "1", tp)
            self.assertEqual(env["VLLM_ML5_LM_HEAD_BF12"], "1", tp)
            if tp == 2:
                self.assertEqual(env["VLLM_ML5_FUSE_ROCE"], "1")
                self.assertEqual(env["VLLM_ML5_FUSE_MIXER"], "1")
                self.assertEqual(env["VLLM_ML5_BF12_PROJECTIONS"], "1")
                self.assertEqual(env["VLLM_ML5_STRANDS"], "1")
                self.assertEqual(env["ML5_STRANDS_MIB"], "0")
                self.assertNotIn("ML5_PAGER_PRESTAGE", env)

    def test_reference_disables_all_w18_speed_paths(self):
        for chosen in ("abdc", "abd", "ab"):
            nodes = launch.load_nodes(chosen)
            _, env = launch.rank_command(nodes, nodes[0], planned(reference=True))
            for key in (
                "VLLM_ML5_GDP_FUSED_DECODE_PREP",
                "VLLM_ML5_DRAFT_RESCORE_TOPK",
                "VLLM_ML5_COPY_SUFFIX",
                "VLLM_ML5_DEPTH_HYSTERESIS",
                "ML5_PAGER_PRESTAGE",
            ):
                self.assertEqual(env[key], "0", (chosen, key))
            for key in ("VLLM_ML5_FUSE_ROCE", "VLLM_ML5_FUSE_MIXER", "VLLM_ML5_STRANDS", "VLLM_ML5_BF12_PROJECTIONS"):
                self.assertNotIn(key, env, (chosen, key))

    def test_chain3_cutthrough_constants_and_quad_relay_present(self):
        src = (ROOT / "third_party/sparknet/sparknet/oneshot/_roce_proxy.c").read_text(encoding="utf-8")
        self.assertIn("#define CHAIN_SPLIT_BYTES 8192u", src)
        self.assertIn("#define CHAIN_QUAD_BYTES 65536u", src)
        self.assertIn("post_chain_quad(", src)

    def test_sparknet_header_emits_all_nine_rank_positions(self):
        out = subprocess.check_output([sys.executable, str(ROOT / "csrc/sparknet_header.py")], text=True)
        for world in (2, 3, 4):
            for rank in range(world):
                self.assertIn(f"namespace roce{world}{rank}", out)
                self.assertIn(f"case {world * 10 + rank}:", out)

    def test_strands_64reg_and_sm121a_gate_hardening(self):
        strands_cu = (ROOT / "csrc/ml5_strands.cu").read_text(encoding="utf-8")
        self.assertIn("thread_of_loop()", strands_cu)
        self.assertIn('#include "dependent_load.cuh"', strands_cu)
        sm121_cu = (ROOT / "csrc/ml5_sm121.cu").read_text(encoding="utf-8")
        self.assertIn("dependent_load(", sm121_cu)
        gate = (ROOT / "tests/check_sm121a.sh").read_text(encoding="utf-8")
        self.assertIn("0 bytes spill stores, 0 bytes spill loads", gate)
        self.assertIn("2816|5632", gate)
        self.assertIn("variant==10", gate)

    def test_tp2_strands_release_only_clears_mixed_copies(self):
        src = (ROOT / "ml5_spark/strands.py").read_text(encoding="utf-8")
        self.assertIn("if group.world_size == 2 and os.environ.get(\"ML5_EXPERT_STORE\"):", src)
        self.assertIn("mixed.clear()", src)


class DraftShortlistRescoreTest(unittest.TestCase):
    """Q2/G64 screens per shard; native BF12+CSR rescores the shortlist with zero extra VRAM."""

    @classmethod
    def setUpClass(cls):
        kernels.setUpModule()
        cls.addClassCleanup(kernels.tearDownModule)
        sm121.library.cache_clear()
        cls.addClassCleanup(sm121.library.cache_clear)
        quant.setUpModule()

    def test_world2_fused_roce_reduction_cpu_shim(self):
        from fused import check_reduction

        for rank in (0, 1):
            check_reduction(self, "cpu", 2, rank, 1, 1 + rank)
            check_reduction(self, "cpu", 2, rank, 1, 1 + rank, pre_add=True)

    def test_only_draft_copy_screens_and_preserves_head_dtype_and_finite_background(self):
        site = site_packages() / "vllm"
        target = torch.nn.Module()
        target._bf12_csr_weight = quant.bf12.pack_bf12_csr_weight(torch.eye(128).bfloat16())
        screen = torch.arange(128).flip(0).float().repeat(4, 1)
        screen[:, 100:] = 9999  # shard padding must be excluded
        head = SimpleNamespace(
            _mtp_draft_lmhead=object(),
            bias=None,
            tp_size=1,
            shard_indices=SimpleNamespace(num_org_elements=100, org_vocab_start_index=0),
            quant_method=SimpleNamespace(apply=lambda h, x: screen),
        )
        share = pieces(
            site / "v1/worker/gpu/spec_decode/eagle/utils.py",
            "_should_share",
            "share_target_lm_head",
            quantized_lm_head_copy=lambda native, mode: head,
        )
        mtp = pieces(site / "models/mistral/mistral_large5/nvidia/mtp.py", "MistralLarge5MTP.compute_logits", os=os)
        x = torch.arange(128).repeat(4, 1).bfloat16()
        share.share_target_lm_head(SimpleNamespace(lm_head=None), target, "nvfp4")
        self.assertIs(head._ml5_native(), target)
        self.assertFalse(hasattr(target, "_mtp_draft_lmhead"))
        modules = {
            "vllm.distributed": SimpleNamespace(tensor_model_parallel_all_gather=None),
            "vllm.model_executor.layers.logits_processor": SimpleNamespace(_topk=torch.topk),
        }
        for head_dtype in (torch.bfloat16, torch.float32):
            with self.subTest(head_dtype=head_dtype):
                model = SimpleNamespace(
                    lm_head=head,
                    logits_processor=mock.Mock(org_vocab_size=100, soft_cap=None, scale=1.0, head_dtype=head_dtype),
                )
                with (
                    mock.patch.dict(sys.modules, modules),
                    mock.patch.dict(os.environ, launch.ENVIRONMENT),
                    mock.patch.object(draft, "MAX_ROWS", 16),
                    mock.patch.object(draft, "RESCORE_TOPK", 32),
                ):
                    logits = mtp.compute_logits(model, x)
                    self.assertEqual(logits.dtype, head_dtype)
                    self.assertTrue(torch.isfinite(logits).all())
                    self.assertEqual(logits.argmax(1).tolist(), [31] * 4)
                    self.assertTrue((logits[:, 32:] == draft._NEVER).all())
                    model.logits_processor.assert_not_called()
                    # Rows above MAX_ROWS fall back cleanly to logits_processor.
                    mtp.compute_logits(model, x.repeat(5, 1))
                    model.logits_processor.assert_called_once()
                    # RESCORE_TOPK=0 disables rescoring cleanly (used by --reference).
                    with mock.patch.object(draft, "RESCORE_TOPK", 0):
                        mtp.compute_logits(model, x)
                    self.assertEqual(model.logits_processor.call_count, 2)

    def test_exact_rescore_with_outliers_and_cross_shard_argmax(self):
        g = torch.Generator().manual_seed(18)
        x = torch.randint(-2, 3, (2, 256), generator=g).bfloat16()
        weight = torch.randint(-7, 8, (64, 256), generator=g).bfloat16()
        weight[:, :20] = 2.0 ** torch.arange(-10, 10)
        packed = quant.bf12.pack_bf12_csr_weight(weight)
        self.assertGreater(packed.nnz, 0)
        ref = x.float() @ weight.float().T
        screen = torch.randperm(2 * 64, generator=g).view(2, 64).float()
        p0 = draft.candidates(x, screen[:, :55].contiguous(), packed, 0, torch.topk, k=32)
        p1 = draft.candidates(x, screen[:, :55].contiguous(), packed, 64, torch.topk, k=32)
        _, ids = screen[:, :55].topk(32)
        self.assertTrue(torch.equal(p0[:, 0], ids.float()))
        self.assertTrue(torch.equal(p0[:, 1], ref.gather(1, ids)))
        self.assertTrue(torch.equal(p1[:, 0], (ids + 64).float()))
        # Concatenating 2 disjoint shards keeps all 64 exact native BF12+CSR logits without global sort.
        gathered = torch.cat([p0, p1], dim=2)
        logits = draft.shortlist(gathered, 128, dtype=torch.float32, scale=0.5)
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual((logits != draft._NEVER).sum(1).tolist(), [64, 64])
        for row in range(2):
            for idx in ids[row].tolist():
                self.assertEqual(logits[row, idx].item(), ref[row, idx].item() * 0.5)
                self.assertEqual(logits[row, idx + 64].item(), ref[row, idx].item() * 0.5)


class DepthAndOverlapTest(unittest.TestCase):
    """Doorbell-first shared-expert overlap, hysteresis, regime shifts, and TP4 mixed 14-row C4."""

    def test_doorbell_first_shared_expert_ar_fork_order(self):
        site = site_packages() / "vllm"
        order: list[str] = []
        main, side = mock.Mock(), mock.Mock()
        fork, done = mock.Mock(), mock.Mock()
        main.record_event.side_effect = lambda ev: order.append("record_fork")
        side.wait_event.side_effect = lambda ev: order.append("side_wait_fork")
        side.record_event.side_effect = lambda ev: order.append("record_done")

        def fake_ar(x):
            order.append("all_reduce")
            return x * 2

        def fake_shared(x):
            order.append("shared_experts")
            return x * 3

        layer_id = 99918
        reg = {layer_id: (fake_shared, side, fork, done)}
        shared_out_store: dict[int, torch.Tensor] = {}
        moe_ops = pieces(
            site / "models/mistral/mistral_large5/nvidia/moe.py",
            "_ml5_shared_experts_ar_fork",
            "_ml5_shared_experts_join",
            torch=torch,
            _OVERLAP_SHARED_REG=reg,
            _OVERLAP_SHARED_OUT=shared_out_store,
            tensor_model_parallel_all_reduce=fake_ar,
        )
        ffn_in = torch.ones(4, 8)
        routed = torch.ones(4, 8)
        with (
            mock.patch.object(torch.cuda, "current_stream", return_value=main),
            mock.patch.object(torch.cuda, "stream", return_value=contextlib.nullcontext()),
        ):
            out = moe_ops._ml5_shared_experts_ar_fork(ffn_in, routed, layer_id)
            self.assertEqual(order, ["record_fork", "all_reduce", "side_wait_fork", "shared_experts", "record_done"])
            self.assertTrue(torch.equal(out, routed * 2))
            shared_out = moe_ops._ml5_shared_experts_join(out, ffn_in, out, layer_id, 8)
            self.assertTrue(torch.equal(shared_out, ffn_in * 3))
            main.wait_event.assert_called_once_with(done)

    def test_think_boundary_resolver_tokenizer_and_tekken_fallback(self):
        tok = SimpleNamespace(all_special_tokens=["[THINK]", "[/THINK]", "<s>"], all_special_ids=[34, 35, 1])
        self.assertEqual(depth.resolve_think_boundaries(tok), {34: True, 35: False})
        with tempfile.TemporaryDirectory() as td:
            Path(td, "tekken.json").write_text(
                json.dumps({"special_tokens": [{"token_str": "<think>", "rank": 41}, {"token_str": "</think>", "rank": 42}]}),
                encoding="utf-8",
            )
            self.assertEqual(depth.resolve_think_boundaries(None, td), {41: True, 42: False})

    def test_depth_hysteresis_regime_shift_and_tp4_mixed_14_row(self):
        with mock.patch.multiple(depth, MIN_DEPTH=2, LANES=True, PACKED=True, EXPLORE=0, HYSTERESIS=True, TP1_TRIALS=None):
            with mock.patch.dict(os.environ, {"ML5_EXPERT_STORE": ""}, clear=False):
                ctrl = depth.DepthController([3, 3, 3, 3], cost=0.14)
                ctrl.seconds[(1, 2)] = 1.0
                ctrl.seconds[(1, 3)] = 1.13
                ctrl.samples[(1, 2)] = 4
                ctrl.samples[(1, 3)] = 4
                ctrl.first, ctrl.again, ctrl.third = 0.72, 0.45, 0.25
                self.assertEqual(ctrl.choose(3, 1), 2)
                # Tiny margin (~0.55%, <1.5%) holds at k=2 on first call, promotes to k=3 on 2nd consecutive confirmation.
                ctrl.first, ctrl.again, ctrl.third = 0.85, 0.70, 0.56
                self.assertEqual(ctrl.choose(3, 1), 2)
                self.assertEqual(ctrl.choose(3, 1), 3)
                # Regime shift into reasoning blends EMA and clears hysteresis locks.
                ctrl.on_regime_shift(None, in_reasoning=True)
                self.assertLess(ctrl.first, 0.85)
                self.assertIsNone(ctrl.third)
                # Resident TP4 C4: 2 strong lanes + 2 weak lanes promote mixed 14-row batch over uniform 12-row k=2.
                ctrl.new_batch()
                ctrl.seconds[(4, 2)] = 1.00
                ctrl.seconds[(4, 3)] = 1.12
                sched = {"r0": 3, "r1": 3, "r2": 3, "r3": 3}
                ctrl.plan(3, sched)
                for key in ("r0", "r1"):
                    ctrl.lanes[key].first, ctrl.lanes[key].again, ctrl.lanes[key].third = 0.92, 0.85, 0.75
                for key in ("r2", "r3"):
                    ctrl.lanes[key].first, ctrl.lanes[key].again, ctrl.lanes[key].third = 0.30, 0.15, 0.05
                chosen = ctrl.plan(3, sched)
                self.assertEqual(chosen, 3)
                self.assertEqual(ctrl.trim, {"r2", "r3"})


class Prestage(unittest.TestCase):
    """TP2 next-MoE predictive O_DIRECT pre-staging: zero slot drift, zero races, ASan/UBSan/TSan clean."""

    check_slots, absent, misses = fixture.Pager.check_slots, fixture.Pager.absent, fixture.Pager.misses
    setUpClass = fixture.Pager.__dict__["setUpClass"]

    def open(self, prestage: str = "1", slots: int = 156, buffers: int = 144) -> pager.Pager:
        with mock.patch.dict(os.environ, {"ML5_PAGER_IO": "pread", "ML5_PAGER_PRESTAGE": prestage}):
            return fixture.Pager.open(self, slots, buffers)

    def step(self, layer: pager.Layer, ids: torch.Tensor, *guess) -> None:
        output = torch.full((len(ids), 1), torch.nan, dtype=torch.float64)
        layer.ask(ids, *guess)
        layer.apply(fixture.compute, ids, output)
        self.assertTrue(torch.equal(output, self.store.sums[layer.number][ids.long()].sum(1, keepdim=True)))
        self.check_slots(layer)

    def until(self, done) -> None:
        end = time.monotonic() + 30
        while not done():
            self.assertLess(time.monotonic(), end, "nothing happened in 30 seconds")
            time.sleep(0.001)

    def rows(self, experts: list[int]) -> torch.Tensor:
        return torch.tensor(experts, dtype=torch.int32).view(-1, 10)

    def resident(self, layer: pager.Layer) -> list[int]:
        return sorted({*range(512)} - {*self.absent(layer)})

    def test_a_right_guess_is_read_once_and_before_it_is_asked_for(self):
        p = self.open()
        self.assertEqual(p.guesses, 24)
        here, ahead = p.layers[0], p.layers[1]
        wanted = self.absent(ahead)[:20]
        calls = pager.library().ml5_read_calls(p.host)
        self.step(here, self.rows(self.resident(here)[:10]), (ahead, self.rows(wanted + self.resident(ahead)[:10])))
        self.until(lambda: pager.library().ml5_read_calls(p.host) - calls == 20 * 3)
        self.misses(p)
        self.step(ahead, self.rows(wanted))
        self.assertEqual(self.misses(p), (20, 0))
        self.assertEqual(pager.prestage_stats(p.host)[:3], (20, 20, 20))
        self.assertFalse({*wanted} & {*self.absent(ahead)})
        with self.assertLogs("vllm.ml5_spark.pager", "INFO") as log:
            p.report()
        self.assertIn("guesses read=20 used=20 complete=20", "\n".join(log.output))

    def test_guesses_change_neither_outputs_nor_slots(self):
        """Two ranks whose drives and guesses differ must still agree on every slot."""
        random = torch.Generator().manual_seed(18)
        guessing, plain = self.open(), self.open("0")
        for number in range(8):
            for i, layer in enumerate(guessing.layers):
                tokens = 1 + int(torch.randint(12, (), generator=random))
                ids = fixture.some_experts(tokens, range(0, 512, 1 + number % 3))
                if i == 0 or number % 3 == 2:
                    following = None
                else:
                    ids = following
                guess = ()
                if i + 1 < len(guessing.layers):
                    following = fixture.some_experts(1 + number % 12)
                    seen = following.clone()
                    wrong = torch.rand(seen.shape, generator=random) < number % 4 / 3
                    seen[wrong] = torch.randint(-1, 512, seen.shape, dtype=torch.int32, generator=random)[wrong]
                    guess = ((guessing.layers[i + 1], seen),)
                self.step(layer, ids, *guess)
                self.step(plain.layers[i], ids)
                self.assertTrue(torch.equal(layer.table, plain.layers[i].table), (number, i))
        begun, used, ready, _ = pager.prestage_stats(guessing.host)
        self.assertTrue(begun > used > 0 and used >= ready > 0, (begun, used, ready))
        self.assertEqual(pager.prestage_stats(plain.host), (0, 0, 0, 0))

    def test_a_prompt_takes_the_buffers_of_the_guesses_back(self):
        p = self.open()
        here, ahead = p.layers[0], p.layers[1]
        for _ in range(2):
            self.step(here, fixture.some_experts(2), (ahead, self.rows(self.absent(ahead)[:120])))
            ids = fixture.some_experts(400)
            ahead.prefetch(ids)
            output = torch.empty(len(ids), 1, dtype=torch.float64)
            ahead.apply(fixture.compute, ids, output)
            self.assertTrue(torch.equal(output, self.store.sums[ahead.number][ids.long()].sum(1, keepdim=True)))
            self.check_slots(ahead)

    def test_both_readers_under_the_sanitizers(self):
        """prestage.c: guesses of any quality change no slot, wait for requests, end before a prompt, and stop when useless."""
        with tempfile.TemporaryDirectory() as work:
            pair = Path(work, "pair.c")
            subprocess.run(
                ["patch", "--batch", "--fuzz=0", "-o", pair, ROOT / "csrc/ml5_pager.c"],
                input=(ROOT / "csrc/tp2_reader.patch").read_bytes(),
                check=True,
                capture_output=True,
            )
            for source in (ROOT / "csrc/ml5_pager.c", pair):
                for sanitizer in ("address,undefined", "thread"):
                    name = Path(work, f"{source.stem}-{sanitizer[:7]}")
                    subprocess.run(
                        [
                            "clang", "-std=c11", "-O2", "-g", f"-fsanitize={sanitizer}", "-Wall", "-Wextra", "-Werror",
                            "-pthread", "-D_GNU_SOURCE", "-DML5_NO_URING", "-DPIECE_BYTES=4096u", "-Dpread=drive",
                            "-I", ROOT / "csrc", source, ROOT / "tests/prestage.c", "-lm", "-o", name,
                        ],
                        check=True,
                    )
                    with self.subTest(name.name):
                        proc = subprocess.run([name, f"{name}.store", "300"], capture_output=True, text=True, timeout=300)
                        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_buffers_that_decode_needs_are_never_lent(self):
        p = self.open(buffers=80)
        self.assertEqual(p.guesses, 0)
        here, ahead = p.layers[0], p.layers[1]
        self.misses(p)
        self.step(here, self.rows(self.resident(here)[:10]), (ahead, self.rows(self.absent(ahead)[:10])))
        time.sleep(0.05)
        self.assertEqual(self.misses(p), (0, 0))
        self.assertEqual(pager.prestage_stats(p.host), (0, 0, 0, 0))

    def test_two_sparks_guess_by_default_and_one_does_not(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("ML5_PAGER_PRESTAGE", None)
            self.assertTrue(pager.prestages(2))
            self.assertFalse(pager.prestages(1))
            self.assertFalse(pager.prestages(3))
            os.environ["ML5_PAGER_PRESTAGE"] = "0"
            self.assertFalse(pager.prestages(2))
        for layout in ("ab", "abdc"):
            nodes = launch.load_nodes(layout)
            self.assertNotIn("ML5_PAGER_PRESTAGE", launch.rank_command(nodes, nodes[0], planned())[1])
            _, env = launch.rank_command(nodes, nodes[0], planned(env=[("ML5_PAGER_PRESTAGE", "0")]))
            self.assertEqual(env["ML5_PAGER_PRESTAGE"], "0")


if __name__ == "__main__":
    unittest.main()
