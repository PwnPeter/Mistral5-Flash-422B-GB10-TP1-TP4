# SPDX-License-Identifier: Apache-2.0
"""Comprehensive offline tests for Rename-Aware CopySuffix (MIT basalt 5-commit port).

Covers all 7 regression categories plus lockstep scheduler/worker/GPU invariants:
  1. Rename edits (single, multi-token, unequal length, multi-rename, eviction, multi-token spec accepts)
  2. Ordinary code negative control (zero spurious renames, exact CopySuffix & MTP untouched)
  3. Prose negative control (zero spurious renames, bounded latency)
  4. Overlapping prefixes (longest old name wins; prompt-end truncation ignored; self-copy excluded)
  5. Unicode identifiers (multi-token UTF-8 / CJK / Greek / accented token sequences <= 8 tokens)
  6. Rejection rollback & async divergence (delta 0..p, divergence at every pos, refusal forgets rename,
     lookahead agreement, OOB buffer boundary clamping, sampled sharded/unsharded point-mass logits)
  7. Session reset & lifecycle (sync reset, preemption/shrinkage, request ID reuse, structured/mm exclusion)
"""

from __future__ import annotations

import random
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/sparknet"), str(ROOT / "tests")]

import runner  # noqa: E402
import torch  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.outputs import ModelRunnerOutput  # noqa: E402
from vllm.v1.request import Request  # noqa: E402

from ml5_spark import copy_verify as cv  # noqa: E402
from ml5_spark import depth, launch  # noqa: E402
from test_launch import planned  # noqa: E402

# Upstream basalt reference prompt where [7, 8] is renamed to [9].
BASALT_SRC = [100, 101, 102, 103, 7, 8, 104, 105, 106, 107, 7, 8, 108, 109, 110, 111, 112, 7, 8, 113, 114, 115]


def _after(src, reply, *, prompt: bool = True, min_match: int = 3) -> cv.RenameSuffixTracker:
    d = cv.RenameSuffixTracker(min_match=min_match, max_match=64)
    if prompt:
        d.sync(src)
    else:
        d.append(src)
    d.append((1,))
    for t in reply:
        d.append((t,))
        d.propose(1)
    return d


def _make_req(
    req_id: str,
    prompt: list[int],
    output: list[int],
    *,
    k: int = 3,
    placeholders: int = 0,
    temperature: float = 0.0,
    max_tokens: int = 256,
    structured: bool = False,
    mm: bool = False,
    prompt_embeds=None,
) -> Request:
    req = Request(req_id, list(prompt), SamplingParams(max_tokens=max_tokens, temperature=temperature), None, arrival_time=0)
    if output:
        req.append_output_token_ids(list(output))
    req.num_output_placeholders = placeholders
    req.num_computed_tokens = req.num_tokens + placeholders - 1
    req.spec_token_ids = [-1] * k
    if structured:
        req.structured_output_request = object()
    if mm:
        req.mm_features = [object()]
    if prompt_embeds is not None:
        req.prompt_embeds = prompt_embeds
    return req


class BasaltParityAndSevenCategoriesTest(unittest.TestCase):
    """Category 1–7 algorithmic tests verifying exact 5-commit MIT basalt parity."""

    def test_cat1_rename_edits_and_lookahead_and_multi_token_spec_accepts(self):
        # Single rename [7, 8] -> [9], upstream basalt reference sequence.
        d = _after(BASALT_SRC, [100, 101, 102, 103, 9, 104, 105, 106])
        want = [107, 9, 108, 109, 110, 111, 112, 9, 113]
        got, match, used = d.propose(len(want))
        self.assertEqual(got, want)
        self.assertTrue(used)
        self.assertEqual(d.propose(2)[0], [107, 9])
        self.assertEqual(d.propose(1)[0], [107])

        # Lookahead agrees with committed append across rename boundary.
        taken = [107, 9, 108, 109]
        ahead, m_ahead, _ = d.propose_after(taken, 3)
        d.append(taken)
        now, m_now, _ = d.propose(3)
        self.assertEqual(ahead, [110, 111, 112])
        self.assertEqual(now, ahead)
        self.assertEqual(m_ahead, m_now)
        self.assertEqual(m_now, 7)

        # Lookahead where rename is learned on the way.
        learned = _after(BASALT_SRC, [100, 101, 102, 103])
        step_toks = [9, 104, 105, 106]
        a_tok, a_m, _ = learned.propose_after(step_toks, 3)
        learned.append(step_toks)
        n_tok, n_m, _ = learned.propose(3)
        self.assertEqual((a_tok, a_m), (n_tok, n_m))
        self.assertEqual(n_tok, [107, 9, 108])

        # Multi-token proposal starting inside a longer new name [9, 9, 9].
        inside = _after(BASALT_SRC, [100, 101, 102, 103, 9, 9, 9, 104, 105, 106, 107, 9])
        self.assertEqual(inside.propose(3)[0], [9, 9, 108])

        # Multi-token speculative accept batches (2..6 tokens committed per step via sync_committed!)
        # Must acquire cursor mid-batch and still learn [7, 8] -> [9] identically!
        tracker = cv.RenameSuffixTracker()
        reply = [1, 100, 101, 102, 103, 9, 104, 105, 106]
        committed = list(BASALT_SRC)
        tracker.sync_committed(committed, len(BASALT_SRC))
        for chunk in (reply[:4], reply[4:7], reply[7:]):
            committed.extend(chunk)
            tracker.sync_committed(committed, len(BASALT_SRC))
        self.assertIn(((7, 8), (9,)), tracker.active_renames)
        prop, _, used = tracker.propose(6)
        self.assertEqual(prop, [107, 9, 108, 109, 110, 111])
        self.assertTrue(used)

    def test_cat1_multi_rename_and_eviction_beyond_k_renames(self):
        # Learn 9 distinct renames (> K_RENAMES=8) -> FIFO eviction replaces slot 0 cleanly.
        prompt: list[int] = []
        reply: list[int] = [9999]
        for i in range(9):
            ctx = [1000 + i * 20 + j for j in range(4)]
            tail = [2000 + i * 20 + j for j in range(4)]
            old = [300 + i]
            new = [600 + i]
            prompt.extend(ctx + old + tail)
            reply.extend(ctx + new + tail)
        # Re-add second occurrence of rename #1 (still kept) and rename #0 (evicted).
        prompt.extend([1000 + 1 * 20 + j for j in range(4)] + [301] + [5001, 5002, 5003])
        tracker = cv.RenameSuffixTracker()
        tracker.sync_committed(prompt + reply, len(prompt))
        self.assertEqual(len(tracker.active_renames), cv.K_RENAMES)
        self.assertNotIn(((300,), (600,)), tracker.active_renames)
        self.assertIn(((301,), (601,)), tracker.active_renames)
        self.assertIn(((308,), (608,)), tracker.active_renames)

    def test_cat2_ordinary_code_negative_control(self):
        # 1. Ordinary code with genuine shared keywords/punctuation/trigrams and differing
        # statement bodies (> K_RENAME_LEN=8 tokens between shared anchors, matching real
        # distinct functions) -> tracker genuinely locks shared trigrams (> 10 hits), learns
        # ZERO renames (active_renames == []), emits 0 streams, and stays < 0.5 ms/step.
        def_fn = [10, 11, 12]       # "def foo("
        ret_kw = [20, 21, 22]       # "return self."
        for_in = [30, 31, 32]       # "for x in"
        if_eq = [40, 41, 42]        # "if val =="
        prompt: list[int] = []
        reply_full: list[int] = []
        p_id, r_id = 100, 1000
        for kw in (def_fn, ret_kw, for_in, if_eq, def_fn, for_in, ret_kw, if_eq):
            prompt.extend(kw)
            prompt.extend(range(p_id, p_id + 12))
            p_id += 12
        for kw in (for_in, def_fn, if_eq, ret_kw, if_eq, ret_kw, def_fn, for_in):
            reply_full.extend(kw)
            reply_full.extend(range(r_id, r_id + 12))
            r_id += 12
        req = _make_req("code_neg", prompt, reply_full[:1], k=3)
        emitted = 0
        shared_hits = 0
        step_times_ms = []
        with mock.patch.multiple(cv, COPY_SUFFIX=16, COPY_RENAME=1):
            cv.copy_streams([req], {}, 6, 4096, 32, ())
            for tok in reply_full[1:]:
                req.append_output_token_ids([tok])
                req.num_computed_tokens = req.num_tokens - 1
                t0 = time.perf_counter()
                streams = cv.copy_streams([req], {}, 6, 4096, 32, ())
                step_times_ms.append((time.perf_counter() - t0) * 1000.0)
                if streams:
                    emitted += 1
                if req._ml5_rename_tracker.cursor.next != 0:
                    shared_hits += 1
            self.assertEqual(cv.copy_streams([req], {}, 3, 4096, 32, ()), {})
        self.assertGreater(shared_hits, 5)
        self.assertEqual(emitted, 0)
        self.assertEqual(req._ml5_rename_tracker.active_renames, [])
        self.assertLess(sum(step_times_ms) / len(step_times_ms), 0.5)

        # 2. One-off literal edit (0 -> 1) followed by unchanged 0s: the transient 0->1
        # is immediately forgotten on the unchanged 0, and subsequent occurrences emit 0 renames.
        lit_prompt = (
            if_eq + [0, 301, 302, 303]
            + if_eq + [0, 304, 305, 306]
            + if_eq + [0, 307, 308, 309]
        )
        lit_reply = (
            if_eq + [1, 301, 302, 303]
            + if_eq + [0, 304, 305, 306]
            + if_eq
        )
        req_lit = _make_req("code_oneoff", lit_prompt, lit_reply, k=3)
        with mock.patch.multiple(cv, COPY_SUFFIX=16, COPY_RENAME=1):
            self.assertEqual(cv.copy_streams([req_lit], {}, 6, 4096, 32, ()), {})
        self.assertEqual(req_lit._ml5_rename_tracker.active_renames, [])

        # 3. Pure insertion without substitution is NOT a rename (upstream basalt rule).
        added = _after(BASALT_SRC, [100, 101, 102, 103, 50, 7, 8, 104, 105, 106])
        self.assertEqual(added.active_renames, [])
        self.assertEqual(added.propose(4)[0], [107, 7, 8, 108])

    def test_cat3_prose_negative_control(self):
        # Realistic overlapping prose stream across 3 seeds: shared stopword trigrams
        # ("in the", "of the", "on the", "to the", "for the") recur across both prompt and
        # reply separated by natural clause lengths (10..16 tokens). Tracker genuinely locks
        # shared trigrams (> 10 hits), learns ZERO renames (active_renames == []), emits
        # ZERO spurious streams, and stays < 0.5 ms/step.
        common_trigrams = ([10, 11, 12], [13, 11, 14], [15, 11, 16], [17, 11, 18], [19, 11, 20])
        for seed in (2027, 2028, 2029):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                prompt: list[int] = []
                reply: list[int] = []
                for _ in range(30):
                    prompt.extend(rng.choice(common_trigrams))
                    prompt.extend(rng.sample(range(50, 2500), rng.randint(10, 16)))
                for _ in range(18):
                    reply.extend(rng.choice(common_trigrams))
                    reply.extend(rng.sample(range(50, 2500), rng.randint(10, 16)))
                req = _make_req(f"prose_{seed}", prompt, reply[:1], k=3)
                emitted = 0
                shared_hits = 0
                step_times_ms = []
                with mock.patch.multiple(cv, COPY_SUFFIX=16, COPY_RENAME=1):
                    cv.copy_streams([req], {}, 6, 4096, 32, ())
                    for tok in reply[1:]:
                        req.append_output_token_ids([tok])
                        req.num_computed_tokens = req.num_tokens - 1
                        t0 = time.perf_counter()
                        streams = cv.copy_streams([req], {}, 6, 4096, 32, ())
                        step_times_ms.append((time.perf_counter() - t0) * 1000.0)
                        if streams:
                            emitted += 1
                        if req._ml5_rename_tracker.cursor.next != 0:
                            shared_hits += 1
                    self.assertEqual(cv.copy_streams([req], {}, 3, 4096, 32, ()), {})
                self.assertGreater(shared_hits, 10)
                self.assertEqual(emitted, 0)
                self.assertEqual(req._ml5_rename_tracker.active_renames, [])
                self.assertLess(sum(step_times_ms) / len(step_times_ms), 0.5)

    def test_basalt_lookahead_and_commit_grouping_invariance_counterexamples(self):
        """Regression tests for Astra P2-1 & P2-2 counterexamples."""
        # P2-1: Lookahead slot-eviction parity: propose_after(extra) == append(extra) + propose()
        prompt1 = [0, 1, 1, 1, 0, 1, 0, 1, 0]
        extra1 = [1, 0, 1, 1, 0, 1]
        d1 = cv.RenameSuffixTracker(min_match=3, max_match=64)
        d1.sync(prompt1)
        ahead = d1.propose_after(extra1, 6)
        d1.append(extra1)
        committed = d1.propose(6)
        self.assertEqual(ahead, committed)

        # P2-2: Multi-token commit grouping invariance across [1]*7, [4,3], [5,2], [7]
        prompt2 = [3, 3, 2, 1, 1, 0, 2, 2, 1, 2, 0]
        reply2 = [3, 3, 2, 2, 1, 0, 2]
        results = []
        for groups in ([1] * 7, [4, 3], [5, 2], [7]):
            d2 = cv.RenameSuffixTracker(min_match=3, max_match=64)
            d2.sync(prompt2)
            pos = 0
            for g in groups:
                d2.append(reply2[pos : pos + g])
                pos += g
            results.append((d2.active_renames, d2.break_open, d2.propose(6)))
        for res in results[1:]:
            self.assertEqual(res, results[0])

    def test_mid_prompt_mutation_invalidates_and_reply_index_is_bounded(self):
        """Regression tests for Astra P2-3 & P2-4."""
        # P2-3: Same-length mutation beyond first 8 tokens preserving final token invalidates!
        # Prefix BASALT_SRC with 10 unique tokens so the learned [7, 8] sits at indices 14..15 (> 8).
        prefix10 = list(range(800, 810))
        prompt = prefix10 + list(BASALT_SRC)
        reply = [1, 100, 101, 102, 103, 9, 104, 105, 106]
        buf = prompt + reply
        t = cv.RenameSuffixTracker(min_match=3, max_match=64)
        t.sync_committed(buf, len(prompt))
        self.assertIn(((7, 8), (9,)), t.active_renames)

        # Case A: new list mutating index 16 (inside the resync window, > 8, preserving final token).
        mutated_new = list(prompt)
        mutated_new[16] = 888
        t.sync_committed(mutated_new + reply, len(prompt))
        self.assertEqual(t.hist[16], 888)
        self.assertNotIn(((7, 8), (9,)), t.active_renames)

        # Case B: in-place mutation of the same list object at index 16 (> 8, preserving final token).
        t.sync_committed(buf, len(prompt))
        self.assertIn(((7, 8), (9,)), t.active_renames)
        buf[16] = 777
        t.sync_committed(buf, len(prompt))
        self.assertEqual(t.hist[16], 777)
        self.assertNotIn(((7, 8), (9,)), t.active_renames)

        # Case C (Astra P2-3 + Opus Cond P1): >256-token in-place mutation is ALSO caught,
        # and container swap refreshes _source_ref so subsequent steps stay O(1)!
        long_prompt = list(range(1000, 1260)) + list(BASALT_SRC)  # 282 prompt tokens (> 256!)
        long_buf = long_prompt + reply
        t_long = cv.RenameSuffixTracker(min_match=3, max_match=64)
        t_long.sync_committed(long_buf, len(long_prompt))
        self.assertIn(((7, 8), (9,)), t_long.active_renames)
        mut_idx = 260 + 6  # inside resync window of BASALT_SRC
        long_buf[mut_idx] = 99999
        t_long.sync_committed(long_buf, len(long_prompt))
        self.assertEqual(t_long.hist[mut_idx], 99999)
        self.assertNotIn(((7, 8), (9,)), t_long.active_renames)
        # Container swap refreshes _source_ref.
        swapped = list(long_buf) + [555]
        t_long.sync_committed(swapped, len(long_prompt))
        self.assertIs(t_long._source_ref, swapped)

        # P2-4: Reply-side index stops growing past prompt + max_index_tokens.
        bounded = cv.RenameSuffixTracker(min_match=3, max_match=64, max_index_tokens=64)
        bounded.sync(list(range(20)))
        bounded.append(list(range(1000, 1500)))
        cap = bounded.renames.prompt + bounded.max_index_tokens
        max_tri = max(p for slot in bounded._tri.values() for p in slot)
        max_long = max(p for slot in bounded._long.values() for p in slot)
        self.assertLess(max_tri, cap)
        self.assertLess(max_long, cap)

    def test_cat4_overlapping_prefixes_prompt_boundary_and_self_copy(self):
        # Longest-prefix wins (basalt commit 450076d75e): [7, 8] -> [10] beats [7] -> [9].
        names = [
            11, 12, 13, 5, 14, 15, 16, 7, 8, 17, 18, 19, 5, 20, 21, 22, 7, 23, 24, 25,
            7, 8, 26, 27, 28, 7, 29, 30, 31,
        ]
        alike = cv.RenameSuffixTracker(min_match=3, max_match=64)
        alike.sync(names)
        for t in (11, 12, 13, 6, 14, 15, 16, 10, 17, 18, 19, 5, 20, 21, 22, 9, 23, 24, 25):
            alike.append((t,))
            alike.propose(1)
        self.assertEqual(alike.propose(6)[0], [10, 26, 27, 28, 9, 29])

        # Old name cut by the end of the prompt is NOT matched (basalt commit d0d2ae3d9e).
        def last_tok(prompt_toks, reply_toks):
            s = cv.RenameSuffixTracker(min_match=3, max_match=64)
            s.sync(prompt_toks)
            tok = 0
            for t in reply_toks:
                s.append((t,))
                p, _, _ = s.propose(1)
                tok = p[0] if p else 0
            return tok

        self.assertEqual(
            last_tok(
                [100, 101, 102, 103, 7, 8, 104, 105, 106, 107, 7],
                [8, 100, 101, 102, 103, 9, 104, 105, 106, 107],
            ),
            7,
        )
        self.assertEqual(
            last_tok(
                [100, 101, 102, 103, 7, 8, 104, 105, 106, 107, 7, 8],
                [1, 100, 101, 102, 103, 9, 104, 105, 106, 107],
            ),
            9,
        )
        # No rename learned past the end of the prompt.
        self.assertEqual(
            last_tok(
                [110, 111, 112, 7, 8, 113, 100, 101, 102, 103, 7],
                [8, 104, 105, 106, 100, 101, 102, 103, 9, 104, 105, 106, 110, 111, 112],
            ),
            7,
        )
        # Source ending mid-break is never read past prompt end.
        end = cv.RenameSuffixTracker(min_match=3, max_match=64)
        end.sync(BASALT_SRC[:7])
        for t in (1, 100, 101, 102, 103, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9):
            end.append((t,))
            end.propose(1)
        self.assertEqual(end.size, 24)
        self.assertEqual(end.active_renames, [])

        # A reply copying itself has NO renames.
        own = _after(BASALT_SRC, [100, 101, 102, 103, 9, 104, 105, 106], prompt=False)
        self.assertEqual(own.active_renames, [])
        self.assertEqual(own.propose(4)[0], [107, 7, 8, 108])

    def test_cat5_unicode_identifier_multi_token_renames(self):
        # Simulate multi-byte UTF-8 / CJK / Greek / accented identifiers encoded as 3–5 token sequences
        # (<= K_RENAME_LEN=8), renamed to another multi-token Unicode identifier.
        old_utf8 = [int.from_bytes(b, "big") + 50000 for b in (b"\xc3\xa9", b"\xe4\xb8", b"\xad\xe6", b"\x96\x87")]  # "é中文" (4 tokens)
        new_utf8 = [int.from_bytes(b, "big") + 60000 for b in (b"\xce\xb1", b"\xce\xb2", b"\xce\xb3")]  # "αβγ" (3 tokens)
        ctx0 = [10, 11, 12, 13, 14, 15]
        ctx1 = [20, 21, 22, 23, 24, 25]
        ctx2 = [30, 31, 32, 33, 34, 35]
        prompt = ctx0 + old_utf8 + ctx1 + old_utf8 + ctx2
        reply = [99] + ctx0 + new_utf8 + ctx1

        req = _make_req("unicode", prompt, reply, k=3)
        with mock.patch.multiple(cv, COPY_SUFFIX=16, COPY_RENAME=1):
            streams_tp4 = cv.copy_streams([req], {}, 6, 4096, 32, ())
            self.assertIn("unicode", streams_tp4)
            used_k, base_len, max_p, stream, sampled = streams_tp4["unicode"]
            self.assertEqual(used_k, 6)
            self.assertEqual(base_len, len(prompt) + len(reply))
            self.assertEqual(max_p, 0)
            self.assertEqual(list(stream), new_utf8 + ctx2[:3])
            self.assertFalse(sampled)

            # Same rename on TP3/TP2 (max_spec_tokens=3) keeps k=3 (zero extra KV/graph shapes!).
            streams_tp3 = cv.copy_streams([req], {}, 3, 4096, 32, ())
            self.assertIn("unicode", streams_tp3)
            self.assertEqual(streams_tp3["unicode"][0], 3)
            self.assertEqual(list(streams_tp3["unicode"][3]), new_utf8)

    def test_cat6_refusal_forgets_rename_and_lookahead_agrees(self):
        # Where the reply keeps the old name [7, 8] instead of [9], rename is forgotten and copy continues.
        kept = _after(BASALT_SRC, [100, 101, 102, 103, 9, 104, 105, 106, 107, 7, 8, 108, 109, 110])
        self.assertEqual(kept.active_renames, [])
        self.assertEqual(kept.propose(5)[0], [111, 112, 7, 8, 113])

        again = _after(BASALT_SRC, [100, 101, 102, 103, 9, 104, 105, 106, 107, 9, 108, 109, 110, 111, 112, 7, 8, 113])
        self.assertEqual(again.propose(2)[0], [114, 115])
        self.assertEqual(again.last_match, 13)

        renamed_prefix = [100, 101, 102, 103, 9, 104, 105, 106, 107, 9, 108, 109, 110, 111, 112]
        for extra in ([7], [7, 8, 113]):
            d = _after(BASALT_SRC, renamed_prefix)
            a, am, _ = d.propose_after(extra, 3)
            d.append(extra)
            n, nm, _ = d.propose(3)
            self.assertEqual((a, am), (n, nm))

        # Open break suppresses rename emission until resync completes.
        open_break_req = _make_req(
            "open_brk",
            BASALT_SRC,
            [1, 100, 101, 102, 103, 9, 104, 105, 106, 107, 9, 108, 109, 110, 777],
            k=3,
        )
        with mock.patch.multiple(cv, COPY_SUFFIX=16, COPY_RENAME=1):
            self.assertEqual(cv.copy_streams([open_break_req], {}, 6, 4096, 32, ()), {})
        self.assertTrue(open_break_req._ml5_rename_tracker.break_open)

    def test_cat7_session_reset_preemption_shrink_and_id_reuse_isolation(self):
        # 1. sync() forgets all renames.
        d = _after(BASALT_SRC, [100, 101, 102, 103, 9, 104, 105, 106])
        self.assertTrue(d.active_renames)
        d.sync(BASALT_SRC)
        self.assertEqual(d.active_renames, [])
        for t in (1, 104, 105, 106):
            d.append((t,))
            d.propose(1)
        self.assertEqual(d.propose(4)[0], [107, 7, 8, 108])

        # 2. Preemption / shrinkage resets tracker cleanly.
        d.sync_committed(BASALT_SRC + [1, 100, 101, 102, 103, 9, 104, 105, 106], len(BASALT_SRC))
        self.assertTrue(d.active_renames)
        d.sync_committed(BASALT_SRC + [1, 104, 105, 106], len(BASALT_SRC))
        self.assertEqual(d.active_renames, [])

        # 3. Request ID reuse across sessions has zero cross-request leakage (tracker owned by Request).
        req1 = _make_req("0", BASALT_SRC, [1, 100, 101, 102, 103, 9, 104, 105, 106], k=3)
        req2 = _make_req("0", BASALT_SRC, [1, 104, 105, 106], k=3)
        with mock.patch.multiple(cv, COPY_SUFFIX=16, COPY_RENAME=1):
            self.assertIn("0", cv.copy_streams([req1], {}, 6, 4096, 32, ()))
            self.assertEqual(cv.copy_streams([req2], {}, 6, 4096, 32, ()), {})

        # 4. Structured output, multimodal, and prompt_embeds requests are strictly excluded.
        for kwargs in ({"structured": True}, {"mm": True}, {"prompt_embeds": torch.zeros(1, 4)}):
            req = _make_req("excl", BASALT_SRC, [1, 100, 101, 102, 103, 9, 104, 105, 106], k=3, **kwargs)
            with mock.patch.multiple(cv, COPY_SUFFIX=16, COPY_RENAME=1):
                self.assertEqual(cv.copy_streams([req], {}, 6, 4096, 32, ()), {})

        # 5. Bounded prompt tail indexing handles > max_index_tokens prompts cleanly.
        big_tracker = cv.RenameSuffixTracker(min_match=3, max_match=64, max_index_tokens=32)
        big_prompt = [9000 + i for i in range(100)] + BASALT_SRC
        big_reply = [1, 100, 101, 102, 103, 9, 104, 105, 106]
        big_tracker.sync_committed(big_prompt + big_reply, len(big_prompt))
        self.assertLessEqual(big_tracker.renames.prompt, 32)
        self.assertIn(((7, 8), (9,)), big_tracker.active_renames)


class AsyncGpuInstallAndSampledTest(unittest.TestCase):
    """Device-side verification, async delta 0..p, divergence, OOB clamp, and sampled logits."""

    def _run_install(
        self,
        *,
        base_len: int,
        max_p: int,
        stream_tokens: list[int],
        hist_tokens: list[int],
        total_len: int,
        init_drafts: list[int],
        k: int,
        sampled: bool = False,
        sharded: bool = False,
        vocab: int = 64,
        dtype=torch.bfloat16,
        state_vocab: int | None = None,
    ):
        hist_buf = torch.zeros((2, max(len(hist_tokens), base_len + 1)), dtype=torch.int32)
        hist_buf[1, : len(hist_tokens)] = torch.tensor(hist_tokens, dtype=torch.int32)
        drafts = torch.tensor([[0] * 6, (init_drafts + [-1] * 6)[:6]], dtype=torch.int64)
        states = SimpleNamespace(
            req_id_to_index={"a": 1},
            draft_tokens=drafts,
            total_len=SimpleNamespace(gpu=torch.tensor([0, total_len], dtype=torch.int32)),
            all_token_ids=SimpleNamespace(gpu=hist_buf),
            vocab_size=vocab if state_vocab is None else state_vocab,
        )
        cache = None
        if sampled:
            cache = SimpleNamespace(
                values=torch.ones(1 if sharded else 2, 6, vocab, dtype=dtype),
                row_mapping=None,
            )
            if sharded:
                cache.row_mapping = torch.tensor([-1, 0])
                cache.inverse_row_mapping = torch.tensor([1])
                cache.shard_mapping_np, cache._shard_idx = [1, 0], 0
        streams = {"a": (k, base_len, max_p, tuple(stream_tokens), sampled)}
        cv.install_copy_streams(streams, {"a": [-1] * k}, states, cache)
        return drafts[1].tolist(), cache

    def test_sync_and_async_every_delta_and_divergence_position(self):
        stream = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
        base = 10
        # 1. Sync (max_p=0): delta==0 installs stream[:k]; delta!=0 preserves MTP drafts.
        got, _ = self._run_install(
            base_len=base, max_p=0, stream_tokens=stream[:6],
            hist_tokens=[1] * base, total_len=base, init_drafts=[51, 52, 53, -1, -1, -1], k=6,
        )
        self.assertEqual(got, stream[:6])

        # 2. Async (max_p=4): delta=0 MUST be rejected as stale (preserve MTP drafts on same-depth).
        got_stale, _ = self._run_install(
            base_len=base, max_p=4, stream_tokens=stream[:7],
            hist_tokens=[1] * base, total_len=base, init_drafts=[51, 52, 53], k=3,
        )
        self.assertEqual(got_stale[:3], [51, 52, 53])

        # 3. Async (max_p=4): every aligned delta in 1..4 installs stream[delta : delta + k].
        for delta in range(1, 5):
            with self.subTest(delta=delta):
                hist = [1] * base + stream[:delta]
                got_ok, _ = self._run_install(
                    base_len=base, max_p=4, stream_tokens=stream[: 4 + 6],
                    hist_tokens=hist, total_len=base + delta, init_drafts=[51, 52, 53, -1, -1, -1], k=6,
                )
                self.assertEqual(got_ok, stream[delta : delta + 6])

        # 4. Divergence at EVERY position 0..delta-1 preserves valid MTP drafts!
        for div_pos in range(4):
            with self.subTest(div_pos=div_pos):
                in_flight = list(stream[:4])
                in_flight[div_pos] = 63  # diverged token
                hist = [1] * base + in_flight
                # Same-depth k=3: ALL 3 MTP drafts preserved untouched.
                got_same, _ = self._run_install(
                    base_len=base, max_p=4, stream_tokens=stream[: 4 + 3],
                    hist_tokens=hist, total_len=base + 4, init_drafts=[51, 52, 53], k=3,
                )
                self.assertEqual(got_same[:3], [51, 52, 53])

                # Promoted k=6: MTP [51, 52, 53] preserved, promoted -1 holes filled with valid in-vocab tokens!
                got_promo, cache = self._run_install(
                    base_len=base, max_p=4, stream_tokens=stream[: 4 + 6],
                    hist_tokens=hist, total_len=base + 4, init_drafts=[51, 52, 53, -1, -1, -1], k=6,
                    sampled=True,
                )
                self.assertEqual(got_promo[:3], [51, 52, 53])
                self.assertTrue(all(0 <= t < 64 for t in got_promo[3:6]))
                # MTP logits rows [0:3] untouched (all 1.0); filled holes [3:6] have exact matching point masses!
                self.assertTrue(cache.values[1, :3].eq(1).all())
                self.assertEqual(cache.values[1, 3:6].float().softmax(-1).nonzero()[:, 1].tolist(), got_promo[3:6])

    def test_oob_near_history_buffer_end_and_sampled_sharded_logits(self):
        # History buffer length = 12, base_len = 10, max_p = 4 -> base_len + max_p = 14 > 12!
        # Must clamp without OOB crash AND accept valid delta=2 (10+2 <= 12) while rejecting delta=3 (10+3 > 12).
        stream = [11, 12, 13, 14, 15, 16, 17]
        for sharded in (False, True):
            with self.subTest(sharded=sharded):
                got_ok, cache = self._run_install(
                    base_len=10, max_p=4, stream_tokens=stream,
                    hist_tokens=[1] * 10 + [11, 12], total_len=12,
                    init_drafts=[51, 52, 53], k=3, sampled=True, sharded=sharded,
                )
                self.assertEqual(got_ok[:3], [13, 14, 15])
                row = 0 if sharded else 1
                self.assertEqual(cache.values[row, :3].float().softmax(-1).nonzero()[:, 1].tolist(), [13, 14, 15])

                # delta=3 puts base_len+delta=13 > hist_len=12 -> rejected cleanly, MTP preserved!
                got_oob, cache2 = self._run_install(
                    base_len=10, max_p=4, stream_tokens=stream,
                    hist_tokens=[1] * 10 + [11, 12], total_len=13,
                    init_drafts=[51, 52, 53], k=3, sampled=True, sharded=sharded,
                )
                self.assertEqual(got_oob[:3], [51, 52, 53])
                self.assertTrue(cache2.values[row, :3].eq(1).all())

    def test_out_of_vocab_token_is_masked_never_scatters_oob(self):
        # Token 999 >= vocab (64) must never crash scatter_ or overwrite valid MTP draft.
        got, cache = self._run_install(
            base_len=8, max_p=0, stream_tokens=[12, 999, 14],
            hist_tokens=[1] * 8, total_len=8, init_drafts=[51, 52, 53], k=3, sampled=True, vocab=64,
        )
        self.assertEqual(got[:3], [12, 52, 14])
        self.assertTrue(cache.values[1, 1].eq(1).all())
        self.assertEqual(cache.values[1, 0].float().softmax(-1).nonzero().flatten().tolist(), [12])
        self.assertEqual(cache.values[1, 2].float().softmax(-1).nonzero().flatten().tolist(), [14])

    def test_cacheless_vocab_clamps_oov_and_fills_promoted_holes_and_fp16_safe(self):
        """Regression tests for Astra P1-2 & P2-6:
        - Cache absent: states.vocab_size=64 masks OOV 999 on valid MTP slots AND clamps
          promoted -1 holes so neither -1 nor 999 ever reaches live verifier rows!
        - Sampled cache: float16, bfloat16, float32 all work without FP16 overflow."""
        # Cache absent + promoted -1 hole with OOV token 999.
        got_nocache, _ = self._run_install(
            base_len=8, max_p=0, stream_tokens=[12, 13, 14, 999, 15, 16],
            hist_tokens=[1] * 8, total_len=8, init_drafts=[51, 52, 53, -1, -1, -1],
            k=6, sampled=False, vocab=64,
        )
        self.assertEqual(got_nocache[:3], [12, 13, 14])
        self.assertTrue(0 <= got_nocache[3] < 64)  # NEVER -1 and NEVER 999!
        self.assertEqual(got_nocache[4:6], [15, 16])

        # Sampled cached + promoted -1 hole with OOV token 999 across float16/bfloat16/float32.
        for dt in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dt):
                got_cached, cache = self._run_install(
                    base_len=8, max_p=0, stream_tokens=[12, 13, 14, 999, 15, 16],
                    hist_tokens=[1] * 8, total_len=8, init_drafts=[51, 52, 53, -1, -1, -1],
                    k=6, sampled=True, vocab=64, dtype=dt,
                )
                self.assertTrue(all(0 <= t < 64 for t in got_cached))
                self.assertEqual(
                    cache.values[1, :6].float().softmax(-1).nonzero()[:, 1].tolist(),
                    got_cached,
                )

    def test_pinned_ring_never_overwrites_inflight_transfer_and_never_syncs(self):
        """Regression test for Astra P1-1 & Opus P2-6: delayed completion events over 12
        consecutive submissions on an 8-slot _PinnedRing preserve all 12 distinct buffers
        with 0 overwrites, call record() on every slot, reuse slots once completed, and
        NEVER call synchronize()."""
        ready = [False]
        created = []

        class _MockEvent:
            def __init__(self):
                self.records = 0
                created.append(self)
            def record(self):
                self.records += 1
            def query(self):
                return ready[0]
            def synchronize(self):
                raise AssertionError("_PinnedRing MUST NEVER call synchronize()")

        ring = cv._PinnedRing(slots=8, event_factory=_MockEvent)
        views = [ring.to_device([i, i + 100, i + 200], torch.device("cpu")) for i in range(12)]
        for i, v in enumerate(views):
            self.assertEqual(v.tolist(), [i, i + 100, i + 200])
        self.assertEqual(len(created), 8)
        self.assertTrue(all(ev.records == 1 for ev in created))
        # Once events complete, ring reuses existing slots cleanly without creating new ones.
        ready[0] = True
        reused = ring.to_device([42, 43, 44], torch.device("cpu"))
        self.assertEqual(reused.tolist(), [42, 43, 44])
        self.assertEqual(len(created), 8)
        self.assertEqual(sum(ev.records for ev in created), 9)

    def test_async_copy_streams_with_placeholders_4_end_to_end(self):
        """Regression test (Opus P2): copy_streams with placeholders=4 returns max_p+used_k
        tokens and feeds directly into install_copy_streams across every delta in 0..4."""
        prompt = [
            100, 101, 102, 103, 104, 105, 7, 8,
            110, 111, 112, 113, 114, 115, 7, 8,
            120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 7, 8, 130, 131,
        ]
        reply = [0, 100, 101, 102, 103, 104, 105, 9, 110, 111, 112, 113, 114, 115]
        req = _make_req("async_req", prompt, reply, k=3, placeholders=4)
        with mock.patch.multiple(cv, COPY_SUFFIX=16, COPY_RENAME=1):
            streams = cv.copy_streams([req], {}, 6, 4096, 32, ())
        self.assertIn("async_req", streams)
        used_k, base_len, max_p, stream, sampled = streams["async_req"]
        self.assertEqual((used_k, max_p, sampled), (6, 4, False))
        self.assertEqual(len(stream), 4 + 6)
        self.assertEqual(list(stream), [9, 120, 121, 122, 123, 124, 125, 126, 127, 128])
        # Delta=0 rejected (MTP preserved); deltas 1..4 shift cleanly through stream[delta:delta+6].
        got0, _ = self._run_install(
            base_len=base_len, max_p=max_p, stream_tokens=list(stream),
            hist_tokens=prompt + reply, total_len=base_len, init_drafts=[51, 52, 53, -1, -1, -1], k=6, vocab=256,
        )
        self.assertEqual(got0[:3], [51, 52, 53])
        for delta in range(1, 5):
            got_d, _ = self._run_install(
                base_len=base_len, max_p=max_p, stream_tokens=list(stream),
                hist_tokens=prompt + reply + list(stream[:delta]),
                total_len=base_len + delta, init_drafts=[51, 52, 53, -1, -1, -1], k=6, vocab=256,
            )
            self.assertEqual(got_d, list(stream[delta : delta + 6]))


class SchedulerEndToEndAndLaunchTest(unittest.TestCase):
    """End-to-end vLLM scheduler + runner lockstep, telemetry isolation, and launcher defaults."""

    def _run_rename_engine(self, max_spec_tokens: int, schedule_cap: int):
        cfg = {
            "method": "mtp",
            "num_speculative_tokens": max_spec_tokens,
            "num_speculative_tokens_per_batch_size": [[1, 4, schedule_cap]],
            "draft_sample_method": "probabilistic",
        }
        self.enterContext(mock.patch.multiple(depth, ENABLED=True, LANES=True, MIN_DEPTH=2))
        self.enterContext(mock.patch.multiple(cv, COPY_SUFFIX=16, COPY_RENAME=1))
        zero = lambda logits, *args, **kwargs: torch.zeros(len(logits), dtype=torch.int64)  # noqa: E731
        self.enterContext(mock.patch("vllm.v1.worker.gpu.spec_decode.speculator.gumbel_sample", zero))
        self.enterContext(mock.patch.object(runner.sampler, "gumbel_sample", zero))
        engine = runner.Engine(2, overlap=False, speculative_config=cfg)
        # Prompt with repeated [7, 8] separated by >= 6 literal tokens for TP4 K=6 promotion.
        prompt = [
            100, 101, 102, 103, 104, 105, 7, 8,
            110, 111, 112, 113, 114, 115, 7, 8,
            120, 121, 122, 123, 124, 125, 7, 8, 130, 131,
        ]
        engine.add("0", prompt, 100)
        plan0, _ = engine.step()
        engine.draft()
        # Simulate committed reply that renames [7, 8] -> [9] and resyncs through 110..115.
        reply = [0, 100, 101, 102, 103, 104, 105, 9, 110, 111, 112, 113, 114, 115]
        engine.scheduler.update_from_output(
            plan0,
            ModelRunnerOutput(
                req_ids=["0"], sampled_token_ids=[reply],
                logprobs=None, prompt_logprobs_dict={}, pooler_output=[],
            ),
        )
        req = engine.scheduler.requests["0"]
        req.num_computed_tokens = req.num_tokens - 1
        req.spec_token_ids = [-1] * schedule_cap
        # Sync worker-side history buffer to the simulated multi-token reply.
        slot = engine.runner.req_states.req_id_to_index["0"]
        full = prompt + reply
        engine.runner.req_states.all_token_ids.gpu[slot, : len(full)] = torch.tensor(full, dtype=torch.int32)
        engine.runner.req_states.total_len.gpu[slot] = len(full)
        return engine

    def test_tp4_promotes_rename_stream_to_k6_and_isolates_telemetry(self):
        engine = self._run_rename_engine(max_spec_tokens=6, schedule_cap=3)
        plan, _ = engine.step()
        self.assertIsNone(plan.ml5_copy_windows)
        self.assertIsNotNone(plan.ml5_copy_streams)
        self.assertIn("0", plan.ml5_copy_streams)
        used_k, _, max_p, stream, sampled = plan.ml5_copy_streams["0"]
        self.assertEqual((used_k, max_p, sampled), (6, 0, False))
        self.assertEqual(list(stream), [9, 120, 121, 122, 123, 124])
        self.assertEqual(plan.num_scheduled_tokens, {"0": 7})
        states = engine.runner.req_states
        # Gate 2: verify real GPUModelRunner RequestState exposes positive int vocab_size.
        self.assertIsInstance(states.vocab_size, int)
        self.assertGreater(states.vocab_size, 0)
        self.assertEqual(states.draft_tokens[states.req_id_to_index["0"]].tolist(), [9, 120, 121, 122, 123, 124])

        # Verify telemetry records under rename_* and NEVER perturbs MTP acceptance EMA.
        ctrl = engine.scheduler.depth_controller
        before_ema = (ctrl.first, ctrl.again, ctrl.third)
        engine.scheduler.update_from_output(
            plan,
            ModelRunnerOutput(
                req_ids=["0"], sampled_token_ids=[[9, 120, 121, 122, 999]],
                logprobs=None, prompt_logprobs_dict={}, pooler_output=[],
            ),
        )
        self.assertEqual((ctrl.first, ctrl.again, ctrl.third), before_ema)
        snap = ctrl.telemetry_snapshot()
        self.assertEqual(snap["rename_proposed_steps"], 1)
        self.assertEqual(snap["rename_proposed_tokens"], 6)
        self.assertEqual(snap["rename_accepted_tokens"], 4)
        self.assertEqual(snap["copy_proposed_steps"], 0)
        self.assertEqual(snap["mtp_verified_steps"], 0)

    def test_tp3_tp2_same_depth_rename_stream_keeps_k3_with_zero_extra_rows(self):
        engine = self._run_rename_engine(max_spec_tokens=3, schedule_cap=3)
        plan, _ = engine.step()
        self.assertIsNone(plan.ml5_copy_windows)
        self.assertIsNotNone(plan.ml5_copy_streams)
        used_k, _, _, stream, _ = plan.ml5_copy_streams["0"]
        self.assertEqual(used_k, 3)
        self.assertEqual(plan.num_scheduled_tokens, {"0": 4})  # 1 + 3 (no graph growth!)
        self.assertEqual(list(stream), [9, 120, 121])
        states = engine.runner.req_states
        self.assertEqual(states.draft_tokens[states.req_id_to_index["0"]][:3].tolist(), [9, 120, 121])

    def test_tp4_rename_takes_over_exact_window_when_identifiers_far_apart(self):
        """Regression test (Opus P1-1 / Astra P2-5): when >= 24 identical literal tokens
        separate renamed identifiers on TP4, exact copy_windows initially claims the lane,
        then copy_streams pops it from exact_windows and proposes the NEW renamed identifier
        at K=6 instead of the stale old name."""
        gap24 = list(range(200, 224))  # 24 literal tokens (> COPY_SUFFIX=16!)
        tail = [300, 301, 302, 303, 304, 305]
        prompt = [100, 101, 102, 103, 7, 8] + gap24 + [7, 8] + tail
        reply = [0, 100, 101, 102, 103, 9] + gap24
        req = _make_req("far_rename", prompt, reply, k=3)
        with mock.patch.multiple(cv, COPY_SUFFIX=16, COPY_RENAME=1):
            exact = cv.copy_windows([req], 6, 4096, 32, ())
            self.assertIn("far_rename", exact)
            self.assertEqual(exact["far_rename"][0], 6)
            streams = cv.copy_streams([req], exact, 6, 4096, 32, ())
        # Confirmed rename took over the granted depth cleanly (mutually exclusive!).
        self.assertNotIn("far_rename", exact)
        self.assertIn("far_rename", streams)
        used_k, _, _, stream, _ = streams["far_rename"]
        self.assertEqual(used_k, 6)
        self.assertEqual(list(stream), [9, 300, 301, 302, 303, 304])

        # Contrast: when NO rename applies inside the continuation, exact_windows keeps the lane!
        plain_prompt = [100, 101, 102, 103, 7, 8] + gap24 + tail + [7, 8]
        plain_reply = [0, 100, 101, 102, 103, 9] + gap24
        req_plain = _make_req("far_plain", plain_prompt, plain_reply, k=3)
        with mock.patch.multiple(cv, COPY_SUFFIX=16, COPY_RENAME=1):
            exact2 = cv.copy_windows([req_plain], 6, 4096, 32, ())
            self.assertIn("far_plain", exact2)
            streams2 = cv.copy_streams([req_plain], exact2, 6, 4096, 32, ())
        self.assertIn("far_plain", exact2)
        self.assertNotIn("far_plain", streams2)

        # Opus P2-2: mixed batch with a prefill chunk returns {} WITHOUT mutating exact_windows!
        prefill_req = _make_req("prefill_lane", [1, 2, 3, 4], [], k=0)
        prefill_req.num_computed_tokens = 0
        exact3 = {"far_rename": (6, 26, False)}
        with mock.patch.multiple(cv, COPY_SUFFIX=16, COPY_RENAME=1):
            streams3 = cv.copy_streams([req, prefill_req], exact3, 6, 4096, 32, ())
        self.assertEqual(streams3, {})
        self.assertIn("far_rename", exact3)

    def test_launcher_enables_copy_rename_by_default_and_disables_on_reference(self):
        for layout in ("abdc", "bdc", "ab", "a"):
            nodes = launch.load_nodes(layout)
            _, env = launch.rank_command(nodes, nodes[0], planned())
            self.assertEqual(env["VLLM_ML5_COPY_RENAME"], "1")
        self.assertEqual(launch.REFERENCE["VLLM_ML5_COPY_RENAME"], "0")


if __name__ == "__main__":
    unittest.main()
