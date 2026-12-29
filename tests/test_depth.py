"""The draft depth controller: what it picks, what that is worth, and that it changes no output."""

import os
import random
import subprocess
import sys
import unittest
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml5_spark import depth  # noqa: E402
from ml5_spark.depth import DepthController  # noqa: E402

COST = 0.157  # step time per draft beyond two, measured by ring-s8 for one user
# Seconds of a step on four Sparks by the number of drafts, for one user and for four: ARCHITECTURE.md's model.
ONE, FOUR = {1: 0.0307, 2: 0.0361, 3: 0.0415}, {1: 0.0502, 2: 0.0625, 3: 0.0735}
# How often each draft is accepted when those before it were.
PROSE, AVERAGE, CODE, JSON = (0.59, 0.5, 0.5), (0.72, 0.56, 0.62), (0.85, 0.8, 0.8), (0.93, 0.93, 0.93)


def play(requests, seconds, *texts, always=None, steps=4000):
    """Steps with one text after the other. Returns tokens per second, and the depths of the last quarter of the steps."""
    controller, rng, now, tokens, picks = DepthController([3], COST), random.Random(2), 0.0, 0, []
    for step in range(steps):
        acceptance = texts[step * len(texts) // steps]
        k = always or controller.choose(3, requests)
        picks.append(k)
        now += seconds[k]
        with mock.patch.object(depth, "perf_counter", lambda: now):  # noqa: B023
            controller.finished([k + 1] * requests)
        for _ in range(requests):
            accepted = 0
            while accepted < k and rng.random() < acceptance[accepted]:
                accepted += 1
            tokens += 1 + accepted
            controller.observe(k, accepted)
    return tokens / now, picks[-steps // 4 :]



def paged(seconds, text, explore, cost=0.27, steps=4000):
    """One user on one Spark: the drive makes every step slow, and the prior says a draft costs 0.27 of a two-draft step."""
    with mock.patch.object(depth, "EXPLORE", explore):
        controller, rng, now, tokens, picks = DepthController([3], cost), random.Random(5), 0.0, 0, []
        for _ in range(steps):
            k = controller.choose(3, 1)
            picks.append(k)
            now += seconds[k]
            with mock.patch.object(depth, "perf_counter", lambda: now):  # noqa: B023
                controller.finished([k + 1])
            accepted = 0
            while accepted < k and rng.random() < text[accepted]:
                accepted += 1
            tokens += 1 + accepted
            controller.observe(k, accepted)
    return tokens / now, picks[-steps // 4 :]


class ExploreTest(unittest.TestCase):
    """TP1 kept one draft per step (drafts_per_step 1.00) because nothing ever timed two. Exploring does, on TP1 and TP2 only."""

    def test_a_prior_that_wins_alone_is_corrected_by_timing(self):
        cheap = {1: 0.40, 2: 0.42, 3: 0.50}  # a second draft that adds few misses, as when consecutive tokens share experts
        stuck, picks = paged(cheap, AVERAGE, explore=0)
        self.assertEqual(picks.count(1), len(picks))
        explored, picks = paged(cheap, AVERAGE, explore=256)
        self.assertGreater(picks.count(2), 0.9 * len(picks))
        self.assertGreater(explored, 1.1 * stuck)

    def test_exploring_costs_little_where_the_prior_was_right(self):
        dear = {1: 0.40, 2: 0.56, 3: 0.72}  # every draft brings its own misses from the drive
        stuck, _ = paged(dear, AVERAGE, explore=0)
        explored, picks = paged(dear, AVERAGE, explore=256)
        self.assertGreater(picks.count(1), 0.9 * len(picks))
        self.assertGreater(explored, 0.98 * stuck)

    def test_every_depth_runs_in_a_row_at_the_start_of_a_period(self):
        controller = DepthController([3], 0.27)
        seen = []
        with mock.patch.object(depth, "EXPLORE", 24):
            for _ in range(30):
                seen.append(controller.explore(depth.choices(3)))
                controller.finished([2])
            self.assertIsNone(controller.explore(range(1, 2)))  # nothing to compare: C4 on one Spark
        self.assertEqual(seen, [1] * 3 + [2] * 3 + [3] * 3 + [None] * 15 + [1] * 3 + [2] * 3)
        with mock.patch.object(depth, "EXPLORE", 0):
            self.assertIsNone(controller.explore(depth.choices(3)))

    def test_lanes_explore_too_and_the_setting_is_checked(self):
        controller = DepthController([3], 0.17)
        with mock.patch.object(depth, "EXPLORE", 64), mock.patch.object(depth, "LANES", True), \
                mock.patch.dict(os.environ, {"ML5_EXPERT_STORE": "/packs"}):
            self.assertEqual(controller.plan(3, {"a": 1}), 1)
            controller.steps = 3
            self.assertEqual(controller.plan(3, {"a": 1}), 2)
        for value in ("5", "-1"):
            done = subprocess.run([sys.executable, "-c", "import ml5_spark.depth"], capture_output=True, text=True,
                                  cwd=Path(__file__).resolve().parent.parent, env=os.environ | {"VLLM_ML5_DEPTH_EXPLORE": value})
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("VLLM_ML5_DEPTH_EXPLORE must be 0 or at least 12", done.stderr)

class ChoiceTest(unittest.TestCase):
    def test_resident_starts_at_two_and_adapts_to_verified_tokens(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/sparknet"))
        from ml5_spark.launch import DEPTH_COST
        with mock.patch.object(depth, "MIN_DEPTH", 2):
            for tp, users in product((3, 4), (1, 4)):
                self.assertEqual(DEPTH_COST[tp], {3: 0.14, 4: 0.12}[tp])
                controller = DepthController([3], DEPTH_COST[tp])
                self.assertEqual(controller.choose(3, users), 2)
                for accepted, chosen in ((0, 2), (3, 3), (0, 2)):
                    for _ in range(64):
                        k = controller.choose(3, users)
                        controller.observe(k, min(k, accepted))
                    self.assertEqual(controller.choose(3, users), chosen)

    def test_paged_pair_can_drop_back_to_one_or_trim_a_weak_pair(self):
        with (mock.patch.dict(depth.os.environ, ML5_EXPERT_STORE="/packs"),
              mock.patch.multiple(depth, LANES=True, PACKED=True, MIN_DEPTH=1)):
            c = DepthController([3, 3, 3, 2], .17)
            self.assertEqual(c.plan(3, {"a": 3}), 2)
            c.seconds.update({(1, 1): .080, (1, 2): .116})
            self.assertEqual(c.plan(3, {"a": 3}), 1)
            ids = dict.fromkeys("abcd", 3)
            c.plan(2, ids)
            c.seconds.update({(4, 1): .18, (4, 2): .20})
            for lane, history in c.lanes.items():
                history.first = history.again = .99 if lane in "ac" else .01
            self.assertEqual(c.plan(2, ids), 2)
            self.assertEqual(c.trim, {"b", "d"})
            self.assertEqual(c.plan(1, ids), 1)
            self.assertFalse(c.trim)

    def test_fresh_burst_keeps_machine_prices_without_previous_text(self):
        with mock.patch.object(depth, "MIN_DEPTH", 2):
            c = DepthController([3], 0.12)
            c.seconds.update({(4, 2): .060, (4, 3): .069, (1, 2): .036, (1, 3): .039})
            for _ in range(100):
                c.observe(3, 0)
            c.new_batch()
            self.assertEqual((c.first, c.again, c.third), (.72, .56, None))
            self.assertAlmostEqual(c.relative_time(3, 4), 1.15)
            self.assertEqual((c.choose(3, 1), c.choose(3, 4)), (3, 2))
            for _ in range(4 * 4):
                c.observe(2, 2)
            self.assertEqual(c.choose(3, 4), 3)

    def test_extrapolation_against_the_measured_third_draft(self):
        # ring-s8 measured 1.72, 2.12 and 2.37 tokens a step with one, two and three drafts.
        controller = DepthController([3], COST)
        for k, measured in ((1, 1.72), (2, 2.12), (3, 2.37)):
            self.assertAlmostEqual(controller.tokens_per_step(k), measured, delta=0.03)

    def test_expensive_third_draft_is_priced_separately(self):
        controller = DepthController([3], COST)
        for _ in range(96):
            controller.observe(3, 2)
        self.assertEqual(controller.choose(3, 4), 2)
        self.assertGreater(controller.tokens_per_step(2), 2.9)
        for _ in range(96):
            k = controller.choose(3, 4)
            controller.observe(k, k)
        self.assertEqual(controller.choose(3, 4), 3)

    def test_there_is_a_choice_whatever_the_schedule(self):
        """The schedule has the most drafts for a number of users. Three Sparks have 3 for all, and always drafted 3."""
        for schedule in ([3] * 8, [3, 3, 3, 2]):
            controller = DepthController(schedule, COST)
            for first, again, best in ((0.3, 0.3, 1), (0.72, 0.56, 2), (0.95, 0.95, 3)):
                controller.first, controller.again = first, again
                self.assertEqual(controller.choose(3), best, (schedule, first))

    def test_two_drafts_on_average_text_three_on_predictable_text(self):
        for text, best in ((AVERAGE, 2), ((0.5, 0.4, 0.4), 1), (JSON, 3), (CODE, 3)):
            self.assertGreater(play(1, ONE, text)[1].count(best), 750, (text, best))

    def test_as_fast_as_the_best_depth_for_each_text(self):
        for requests, seconds in ((1, ONE), (4, FOUR)):
            for text in (PROSE, AVERAGE, CODE, JSON):
                fixed = [play(requests, seconds, text, always=k)[0] for k in (1, 2, 3)]
                speed = play(requests, seconds, text)[0]
                print(f"  {requests} users, acceptance {text}: {speed / fixed[1] - 1:+.1%} against a fixed depth of 2", file=sys.stderr)
                self.assertGreater(speed, 0.985 * max(fixed), (requests, text))

    def test_worth_it_on_code_and_harmless_on_prose(self):
        for text, least_gain in ((AVERAGE, -0.02), (CODE, 0.03), (JSON, 0.09)):
            self.assertGreater(play(1, ONE, text)[0] / play(1, ONE, text, always=2)[0] - 1, least_gain, text)
        self.assertGreater(play(4, FOUR, PROSE)[0] / play(4, FOUR, PROSE, always=2)[0] - 1, 0.03)

    def test_mixed_prices_veto_slow_graphs_and_lanes_follow_request_ids(self):
        with mock.patch.multiple(depth, LANES=True, PACKED=True, MIN_DEPTH=1):
            c = DepthController([3], .12)
            ids = dict.fromkeys("abcd", 3)
            self.assertEqual(c.plan(3, ids), 2)
            for _ in range(80):
                for req in ids:
                    c.observe(3, 0 if req == "a" else 3, req)
            self.assertEqual(c.plan(3, ids), 3)
            self.assertFalse(c.trim)
            c.seconds[4, 3] = 0.070
            c.plan(3, dict(reversed(ids.items())))
            self.assertEqual(c.trim, {"a"})
            c.packed_seconds[4, 3, 2] = .073
            c.plan(3, ids)
            self.assertFalse(c.trim)
            self.assertEqual(c.plan(3, {"d": 3}), 3)
            self.assertEqual(set(c.lanes), {"d"})
            c.plan(3, ids)
            self.assertEqual(c.lanes["a"].first, .72)
            self.assertEqual(c.plan(1, ids), 1)
            c.new_batch()
            self.assertFalse(c.packed_seconds or c.lanes or c.trim)
            self.assertEqual(c.seconds, {(4, 3): .070})

    def test_packed_third_drafts_respect_the_resident_floor_and_measured_price(self):
        ids = dict.fromkeys("abcd", 4)
        with mock.patch.multiple(depth, LANES=True, PACKED=True, MIN_DEPTH=2):
            c = DepthController([3], .12)
            c.seconds[4, 3] = .070
            c.plan(3, ids)
            for _ in range(100):
                for key in ids:
                    c.observe(3, 2 if key in "ac" else 3, key)
            self.assertEqual(c.plan(3, ids), 3)
            self.assertEqual(c.trim, {"a", "c"})
            c.packed_seconds[4, 3, 2] = .071
            c.plan(3, ids)
            self.assertFalse(c.trim)
            self.assertEqual(c.plan(2, ids), 2)
            self.assertFalse(c.trim)
            self.assertEqual(c.plan(1, ids), 1)

    def test_long_c4_does_not_inherit_short_prices_or_trim_the_straggler(self):
        ids = dict.fromkeys("abcd", 4)
        remaining = dict.fromkeys(ids, 1024)
        for lanes, prior in ((False, .105), (True, .10)):
            with mock.patch.multiple(depth, LANES=lanes, PACKED=lanes, MIN_DEPTH=2, LONG_COST=prior):
                c = DepthController([3], .12 if lanes else .14)
                c.seconds.update({(4, 2): .060, (4, 3): .080})
                self.assertEqual(c.plan(3, ids), 2)
                self.assertEqual(c.plan(3, ids, remaining), 3)
                for end, k in ((1, 2), (1.1, 2), (1.3, 3), (1.42, 3)):
                    with mock.patch.object(depth, "perf_counter", return_value=end):
                        c.finished([k + 1] * 4, long_context=True)
                self.assertEqual(c.plan(3, ids, remaining), 2)
                self.assertEqual(c.seconds, {(4, 2): .060, (4, 3): .080})
                for lane in c.lanes.values():
                    lane.first = lane.again = .95
                    lane.third = .95
                c.lanes["a"].third = 0
                self.assertEqual(c.plan(3, ids, remaining), 2)
                self.assertEqual(c.plan(3, ids, remaining | {"a": 100}), 3)
                self.assertFalse(c.trim)
                self.assertEqual(c.plan(2, ids, remaining), 2)
                self.assertEqual(c.plan(0, ids, remaining), 0)

    def test_the_schedule_is_the_limit(self):
        controller = DepthController([3] * 15 + [2], COST)
        controller.first, controller.again = 0.99, 0.99
        self.assertEqual(controller.choose(3), 3)
        self.assertEqual(controller.choose(2), 2)
        self.assertEqual(controller.choose(0), 0)  # no drafts at all: keep what vLLM gave

    def test_what_a_step_teaches(self):
        controller = DepthController([3], COST)
        before = controller.first, controller.again
        controller.observe(0, 0)
        self.assertEqual((controller.first, controller.again), before)
        controller.observe(1, 1)  # about the first draft, and through it a little about a second
        self.assertGreater(controller.first, before[0])
        self.assertAlmostEqual(controller.again, before[1], delta=0.01)
        now = controller.first, controller.again
        controller.observe(3, 0)  # nothing about what follows an accepted draft
        self.assertLess(controller.first, now[0])
        self.assertEqual(controller.again, now[1])
        controller.observe(3, 2)
        self.assertGreater(controller.again, now[1])
        controller.observe(3, 1)
        controller.observe(3, 1)
        self.assertLess(controller.again, now[1])

    def test_one_draft_is_not_for_ever(self):
        """It says nothing about a second one. Prose for four users, for whom each draft costs most, and then JSON."""
        self.assertGreater(play(4, FOUR, PROSE)[1].count(1), 900)
        self.assertGreater(play(4, FOUR, PROSE, JSON)[1].count(3), 900)

    def test_it_comes_back_as_fast_as_it_went(self):
        """Where even the first draft is rejected, nothing is learned about those after it. 100 steps of each text."""
        self.assertGreater(play(1, ONE, JSON, (0, 0, 0), JSON, steps=300)[1].count(3), 55)

    def test_the_price_of_a_draft_is_learned(self):
        """Four users with similar texts share experts, so a third draft costs them less. On two Sparks it costs more. By
        the assumed cost, two and three drafts are worth about the same here."""
        text = (0.8, 0.7, 0.7)
        self.assertGreater(play(4, {1: 0.054, 2: 0.058, 3: 0.062}, text)[1].count(3), 900)
        self.assertGreater(play(1, {1: 0.050, 2: 0.060, 3: 0.074}, text)[1].count(2), 900)

    def test_only_steps_that_just_decode_are_timed(self):
        controller = DepthController([3], COST)
        steps = [(0, [3]), (1, [3]), (2, [8000, 3]), (9, [3]), (10, [3]), (500, [3, 3]),
                 (501, [3, 3]), (504, [4, 4]), (505.2, [4, 4]), (508, [2, 2]), (508.8, [2, 2])]
        for now, tokens in steps:
            with mock.patch.object(depth, "perf_counter", lambda: now):  # noqa: B023
                controller.finished(tokens)
        self.assertEqual({kind: round(seconds, 3) for kind, seconds in controller.seconds.items()}, {(1, 2): 1, (2, 2): 1, (2, 3): 1.2, (2, 1): 0.8})

    def test_a_pause_does_not_count_as_a_step(self):
        controller = DepthController([3], COST)
        now = 0.0
        for took in [0.04] * 50 + [30.0] + [0.04] * 5:
            now += took
            with mock.patch.object(depth, "perf_counter", lambda: now):  # noqa: B023
                controller.finished([3])
        self.assertLess(controller.seconds[1, 2], 0.043)

    def test_all_rejected_is_survived(self):
        controller = DepthController([3], COST)
        for _ in range(5000):
            controller.observe(3, 0)
        self.assertEqual(controller.choose(3), 1)


# A Markov "target" and a "drafter" that disagrees with it, over three tokens.
TARGET = [[F(1, 2), F(1, 3), F(1, 6)], [F(1, 5), F(1, 5), F(3, 5)], [F(3, 4), F(1, 8), F(1, 8)]]
DRAFT = [[F(1, 3), F(1, 3), F(1, 3)], [F(1, 2), F(1, 4), F(1, 4)], [F(1, 2), F(3, 8), F(1, 8)]]


def block_verify(last, drafts):
    """Yield (probability, accepted, next token) of block verification (Sun et al., 2024)."""
    keep, context, gates = F(1), last, []
    for i, x in enumerate(drafts):
        keep = min(F(1), keep * TARGET[context][x] / DRAFT[context][x])
        context = x
        excess = [max(keep * t - d, F(0)) for t, d in zip(TARGET[x], DRAFT[x])]
        gate = keep if i == len(drafts) - 1 else (sum(excess) / (sum(excess) + 1 - keep) if sum(excess) + 1 - keep else F(0))
        gates.append((gate, TARGET[x] if i == len(drafts) - 1 else excess))
    first = [max(t - d, F(0)) for t, d in zip(TARGET[last], DRAFT[last])]
    none_later = F(1)
    for i in range(len(drafts), -1, -1):  # the longest accepted prefix wins
        gate, weights = gates[i - 1] if i else (F(1), first)
        if none_later * gate and sum(weights):
            for y, w in enumerate(weights):
                if w:
                    yield none_later * gate * w / sum(weights), i, y
        none_later *= 1 - gate


def output_law(length, choose):
    """The exact distribution of the first ``length`` tokens after token 0. ``choose`` lists
    every possible draft with how many of its tokens are put up for verification."""
    law, stack = {}, [(F(1), (0,), (0.72, 0.56))]
    while stack:
        p, tokens, state = stack.pop()
        if len(tokens) > length:
            law[tokens[1 : length + 1]] = law.get(tokens[1 : length + 1], 0) + p
            continue
        controller = DepthController([3], COST)
        controller.first, controller.again = state
        for drafts, k in choose(controller):
            q, context = F(1), tokens[-1]
            for x in drafts:
                q, context = q * DRAFT[context][x], x
            for r, accepted, y in block_verify(tokens[-1], drafts[:k]):
                controller.first, controller.again = state
                controller.observe(k, accepted)
                stack.append((p * q * r, (*tokens, *drafts[:accepted], y), (controller.first, controller.again)))
    return law


def from_history(controller):
    k = controller.choose(3)
    return [(drafts, k) for drafts in product(range(3), repeat=k)]


def peeking(controller):
    """What must never be done: cut the draft short after seeing token 2 in it."""
    return [(drafts, 1 if drafts[1] == 2 else 2) for drafts in product(range(3), repeat=2)]


class ExactnessTest(unittest.TestCase):
    LENGTH = 4

    def target_law(self):
        law = {}
        for tokens in product(range(3), repeat=self.LENGTH):
            p, last = F(1), 0
            for x in tokens:
                p, last = p * TARGET[last][x], x
            law[tokens] = p
        return law

    def test_output_distribution_is_exactly_the_targets(self):
        with mock.patch.object(depth, "_MEMORY", 2):  # react fast, so the depth varies within four tokens
            seen = set()

            def choose(controller):
                options = from_history(controller)
                seen.add(options[0][1])
                return options

            self.assertEqual(output_law(self.LENGTH, choose), self.target_law())
        self.assertGreater(len(seen), 1, "the depth never changed, so this proved nothing")

    def test_a_depth_that_peeks_at_the_drafts_is_caught(self):
        law = output_law(self.LENGTH, peeking)
        self.assertEqual(sum(law.values()), 1)
        self.assertNotEqual(law, self.target_law())


if __name__ == "__main__":
    unittest.main()
