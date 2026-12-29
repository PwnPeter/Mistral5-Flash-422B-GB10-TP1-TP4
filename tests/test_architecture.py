"""The arithmetic of ARCHITECTURE.md, done again: from the model's dimensions, the launcher's plan and the image's files.

The old bandwidth model has its own regression fixture. The current launch and capacity inputs include Track F.
"""

import argparse
import ast
import json
import math
import re
import unittest
from statistics import mean
from unittest import mock

import fakes
import test_image  # not its classes, or their tests would run here too
from test_launch import LAYOUTS, ROOT, launch

from ml5_spark import experts, pager

TEXT = (ROOT / "ARCHITECTURE.md").read_text() + "\n" + (ROOT / "tests/fixtures/w2-model.md").read_text()
PARAMS = json.loads((ROOT / "tests/fixtures/params.json").read_text())
LAYERS = {kind: PARAMS["hybrid_layer_pattern"].count(kind) for kind in "M*E-"}
DIM, LATENT, NEURONS = PARAMS["dim"], PARAMS["moe"]["expert_latent_dim"], PARAMS["moe"]["expert_hidden_dim"]
ROUTED = PARAMS["moe"]["num_experts_per_tok"]
BLOCKS = LAYERS["M"] + LAYERS["*"]
SIZES = (4, 3, 2, 1)
# Bytes per weight. The block formats have a scale of one byte for 32 weights; test_quantization.py measures BF12.
MXFP8, MXFP4, BF16, BF12 = 33 / 32, 17 / 32, 2, 1.5013
# The draft head: for up to two users 2 bits, and for every 64 a BF16 scale and a zero point; for more, NVFP4.
DRAFT_HEAD = {1: (2 + 18 / 64) / 8, 4: 4.5 / 8}

# Wave 1, live on these Sparks (WAVE_1_LEADERBOARD.md): ml5-ring4, Opus, Astra. Tokens a second. The three have the same
# kernels for decoding, so their mean is the best guess for one more engine with them.
LIVE_STEP = 36.2
LIVE = {
    "Chat, 1 user, prose": (52.4, 52.4, 51.5), "Chat, 1 user, code": (56.4, 51.4, 52.5), "Chat, 1 user, JSON": (77.8, 79.1, 77.2),
    "Raw, 1 user, prose": (55.4, 55.5, 54.5), "Raw, 1 user, code": (76.5, 72.3, 73.6), "Raw, 1 user, JSON": (89.6, 88.4, 89.5),
    "Chat, 4 users, prose": (123.4, 130.9, 121.3), "Chat, 4 users, code": (121.1, 125.3, 120.1),
    "Raw, 4 users, prose": (136.2, 135.8), "Raw, 4 users, code": (179.2, 168.0, 184.5),
}  # fmt: skip
LIVE_PREFILL = {6500: (2965, 3100), 25600: (3176, 3269), 51200: (3120, 3131)}  # Opus, Astra
# Seconds for one and for four prompts of 97K tokens with answers of 512. Opus, Astra
LONG, ANSWER, LIVE_LONG = {1: 96_700, 4: 385_000}, 512, {1: (44.12, 43.31), 4: (158.32, 154.54)}

# Decoding. Milliseconds of the collectives in a step with 2 drafts, for each draft more, and more for four users.
BUS = 237
COLLECTIVES = {4: (2.8, 0.3, 0.7), 3: (2.6, 0.3, 0.7), 2: (1.7, 0.2, 0.4), 1: (0, 0, 0)}
HIDDEN = 0.5  # of the collectives' time, by what the L2 prefetch reads meanwhile
SAVED = 0.3, 1.0  # ms that the drafts' metadata took in every step (0308)

# Prompts.
BULK = {4: 14.5, 3: 12.0, 2: 21.5}  # GB/s of large all-reduces
INDEX = {"DeepGEMM": 1.36, "b12x": 0.29}  # µs for a prompt token and every 1,000 before it, in all layers that search them
SHORT_CHUNK = 0.97  # how fast chunks of 8,192 tokens compute, by that of 16,384 (ring-s8's sweep)

# Experts on a drive.
DRIVE, NFS = 9.6, 2.4e9 / 2**30  # GiB/s
FIRST_READ = 0.2  # ms before the drive's first bytes of a layer
RECORD = {tp: -(-2 * NEURONS // tp * LATENT * 17 // 32 // experts.BLOCK) * experts.BLOCK for tp in (2, 1)}  # an expert on it, as build() writes it
SLOTS = {2: 344, 1: 138}
W2_STEP_TOKENS = 12  # Historical bandwidth fixture. TP1 now has a separate graph limit.


# --- The document -----------------------------------------------------------------------------------


def section(title: str) -> str:
    """The text under a heading, up to the next one of its level or above."""
    (start,) = re.finditer(rf"^(#+) {re.escape(title)}.*$", TEXT, re.M)
    rest = TEXT[start.end() :]
    end = re.search(rf"^#{{2,{len(start[1])}}} ", rest, re.M)
    return rest[: end.start()] if end else rest


def rows(title: str) -> dict[str, list[str]]:
    """The rows of the tables in a section, by their first cell, without markup."""
    found: dict[str, list[str]] = {}
    for line in re.findall(r"^ *\| ?(.*?) ?\|$", section(title), re.M):
        first, *others = [cell.replace("**", "").strip(" *`") for cell in line.split("|")]
        if first.strip("-:"):
            assert first not in found, (title, first)
            found[first] = others
    return found


def span(low: float, high: float, step: float = 1) -> str:
    """A range as the tables write it, to multiples of ``step``."""
    ends = [f"{round(x / step) * step:,.{0 if step >= 1 else 1}f}" for x in sorted((low, high))]
    return "–".join(dict.fromkeys(ends))


# --- What a Spark holds and reads -------------------------------------------------------------------


def share(units: int, tp: int, whole: int = 1) -> int:
    """How many of ``units`` each of ``tp`` Sparks has, in multiples of ``whole``: silent ones fill up."""
    return math.ceil(units / tp / whole) * whole


def trunk(tp: int) -> dict[str, float]:
    """GB that a Spark reads once in each forward pass."""
    gdp, index = PARAMS["gdp"], PARAMS["dsa"]
    heads, reflections, value = share(gdp["n_qk_heads"], tp), gdp["num_householder"], gdp["v_head_dim"]
    channels = heads * ((1 + reflections) * gdp["qk_head_dim"] + reflections * value)  # of query, keys and values
    parts = {
        "GDP projections": LAYERS["M"] * (channels + 2 * heads * value) * DIM * MXFP8,
        "Shared experts": LAYERS["E"] * 2 * share(NEURONS, tp, 128) * DIM * MXFP8,
        "Latent projections": LAYERS["E"] * LATENT * DIM * (1 + 1 / tp) * MXFP8,
        "Attention projections": LAYERS["*"] * 2 * (share(PARAMS["n_heads"], tp) + 1) * PARAMS["head_dim"] * DIM * MXFP8,
        "Dense layers": LAYERS["-"] * 2 * share(PARAMS["hidden_dim"], tp, 128) * DIM * MXFP8,
        "Output head": share(PARAMS["vocab_size"], tp, 64) * DIM * BF12,
        "Expert router": LAYERS["E"] * PARAMS["moe"]["num_experts"] * DIM * BF16,
        "Sparse-attention index": LAYERS["*"] * ((index["n_heads"] + 1) * index["head_dim"] + index["n_heads"]) * DIM * BF16,
        "GDP step sizes, decays, convolutions": LAYERS["M"] * ((1 + reflections) * heads * DIM + channels * gdp["conv_kernel_size"]) * BF16,
    }  # fmt: skip
    return {name: size / 1e9 for name, size in parts.items()}


def token_experts(tp: int) -> float:
    """GB of experts for one token in the trunk."""
    return LAYERS["E"] * ROUTED * 2 * LATENT * share(NEURONS, tp, 128) * MXFP4 / 1e9


def draft(tp: int, users: int = 1) -> float:
    """GB of one pass of the draft model: attention, input projection, MoE and its own head."""
    projections = 2 * (share(PARAMS["n_heads"], tp) + 1) * PARAMS["head_dim"] + 2 * share(DIM, tp) + 2 * share(NEURONS, tp, 128) + LATENT * (1 + 1 / tp)
    index = (PARAMS["dsa"]["n_heads"] + 1) * PARAMS["dsa"]["head_dim"] + PARAMS["dsa"]["n_heads"] + PARAMS["moe"]["num_experts"]
    routed = users * ROUTED * 2 * LATENT * share(NEURONS, tp, 128) * MXFP4
    return (projections * DIM * MXFP8 + index * DIM * BF16 + routed + share(PARAMS["vocab_size"], tp, 64) * DIM * DRAFT_HEAD[users]) / 1e9


# --- How unevenly experts are used ------------------------------------------------------------------


def law(count: int, exponent: float) -> list[float]:
    """Zipf's: how likely a use is one of the most used expert, of the second one, and so on."""
    weights = [i**-exponent for i in range(1, count + 1)]
    return [w / sum(weights) for w in weights]


def different(chances: list[float], uses: int) -> float:
    """How many different experts so many uses have."""
    return sum(1 - (1 - p) ** uses for p in chances)


def exponent(count: int, uses: int, found: float) -> float:
    """That of the law by which so many uses of ``count`` experts have ``found`` different ones."""
    low, high = 0.0, 5.0
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if different(law(count, middle), uses) > found else (low, middle)
    return low


FOUR_WORTH = 8.0  # tokens' worth of experts that the 12 tokens of four users read: what their live speed says
EVEN = law(512, exponent(512, 12 * ROUTED, FOUR_WORTH * ROUTED))
UNEVEN = law(512, exponent(384, 156, 56))  # DeepSeek V4.1 Flash, counted by dgpp


# --- Decoding ---------------------------------------------------------------------------------------


def worth(drafts: int, users: int) -> float:
    """Tokens' worth of experts that a step reads. One user's count in full: BUS allows for those they share."""
    return drafts + 1 if users == 1 else different(EVEN, users * (drafts + 1) * ROUTED) / ROUTED


def step_reads(tp: int, drafts: int = 2, users: int = 1) -> float:
    return sum(trunk(tp).values()) + worth(drafts, users) * token_experts(tp) + drafts * draft(tp, users)


def sums_ms(tp: int, drafts: int = 2, users: int = 1) -> float:
    """What the collectives add to a step."""
    two, one_more, four = COLLECTIVES[tp]
    return HIDDEN * (two + (drafts - 2) * one_more + four * (users > 1))


def step_ms(tp: int, drafts: int = 2, users: int = 1) -> float:
    return step_reads(tp, drafts, users) / BUS * 1000 + sums_ms(tp, drafts, users)


def record_ms(tp: int, speed: float = DRIVE) -> float:
    """To read one expert."""
    return RECORD[tp] / 2**30 / speed * 1000


def absent(tp: int, uses: int, chances: list[float]) -> float:
    """How many experts so many uses lack, if the most used ones are in memory."""
    return different(chances[SLOTS[tp] :], uses)


def wait_ms(tp: int, hidden: float, lacking: float, speed: float = DRIVE) -> float:
    """How long the GPU waits for the drive in a layer that lacks ``lacking`` experts on average (Poisson). Reading takes
    ``hidden`` ms less for it, those since the request."""
    chance, total = math.exp(-lacking), 0.0
    for n in range(1, 121):
        chance *= lacking / n
        total += chance * max(0, FIRST_READ + n * record_ms(tp, speed) - hidden)
    return total


def paged_ms(tp: int, drafts: int, users: int, lacking, speed: float = DRIVE) -> float:
    """The trunk asks for experts when a block begins, the draft model only when it needs them. ``lacking(uses)`` says how
    many are absent."""
    step, uses = step_ms(tp, drafts, users), users * ROUTED
    return step + LAYERS["E"] * wait_ms(tp, step / BLOCKS, lacking(uses * (drafts + 1)), speed) + drafts * wait_ms(tp, 0, lacking(uses), speed)


def tokens(first: float, drafts: int) -> float:
    """A step gives a user, if the first draft is accepted so often. Each one after an accepted one is taken to be accepted
    as often as ring-s8's averages have it: 0.56 where the first is 0.72."""
    return 1 + sum(first * first ** (1.8 * k) for k in range(drafts))


def best(ms, first: float, users: int, depths=(1, 2, 3)) -> float:
    """Tokens a second of all users with the best number of drafts."""
    return max(1000 * users * tokens(first, k) / ms(k) for k in depths)


def acceptance(speed: float, users: int) -> float:
    """Of the first draft, where Wave 1, which had 2 or 3, gave so many tokens a second."""
    low, high = 0.0, 1.0
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (low, middle) if best(lambda k: step_ms(4, k, users), middle, users, (2, 3)) > speed else (middle, high)
    return low


def expected(name: str, tp: int) -> tuple[float, float]:
    """Tokens a second in one of the benchmark's tests. With all experts in memory: at least what the drafts' metadata took,
    at most also what the choice of one draft gives. Else: by how unevenly the experts are used."""
    users = 4 if "4 users" in name else 1
    first = acceptance(mean(LIVE[name]), users)
    if tp > 2:
        low, high = (lambda k, saved=saved: step_ms(tp, k, users) - saved for saved in SAVED)
        return best(low, first, users, (2, 3)), best(high, first, users)
    ends = zip((EVEN, UNEVEN), SAVED, strict=True)
    depths = range(1, W2_STEP_TOKENS // users)  # a step has at most 12 tokens
    return tuple(best(lambda k: paged_ms(tp, k, users, lambda uses: absent(tp, uses, chances)) - saved, first, users, [k for k in depths if k < 4])  # noqa: B023
                 for chances, saved in ends)  # fmt: skip


# --- Prompts ----------------------------------------------------------------------------------------


def multiplications(tp: int) -> float:
    """1e9 per prompt token and Spark, without the index."""
    dense = [size for name, size in trunk(tp).items() if name.split()[-1] in ("projections", "experts", "layers")]
    return sum(dense) / MXFP8 + token_experts(tp) / MXFP4


def sums_us(tp: int) -> float:
    """Of a prompt token: one all-reduce for each sublayer, and one of latent width for each MoE."""
    return BF16 * (len(PARAMS["hybrid_layer_pattern"]) * DIM + LAYERS["E"] * LATENT) / BULK[tp] / 1000 if tp > 1 else 0


def index_us(kernel: str, length: int) -> float:
    """Of a token of a prompt with so many, on average."""
    return INDEX[kernel] * length / 2000


def rate() -> float:
    """1e12 multiplications a second: what Wave 1's prompt of 25,600 tokens leaves after its sums and its index."""
    return multiplications(4) * 1e-3 / (1 / LIVE_PREFILL[25600][0] - (sums_us(4) + index_us("DeepGEMM", 25600)) / 1e6)


def computing_us(tp: int) -> float:
    return 1000 * multiplications(tp) / rate() / (1 if launch.CHUNK[tp] == 16384 else SHORT_CHUNK)


def chunk(tp: int) -> int:
    """Tokens in a step of a long prompt: it ends with a whole block of the key/value cache."""
    block = int(rows("10. Memory")["Tokens in a block of the cache"][SIZES.index(tp)].replace(",", ""))
    return launch.CHUNK[tp] // block * block


def reading_us(tp: int, length: int) -> float:
    """Of a prompt token: every step of a prompt, the last one too, reads every absent expert of each layer once."""
    return (512 - SLOTS[tp]) * (LAYERS["E"] + 1) * record_ms(tp) * 1000 * math.ceil(length / chunk(tp)) / length if tp in SLOTS else 0


def live_prefill(length: int) -> float:
    """Opus's tokens a second. For 97K tokens: what the answer leaves of the measured seconds."""
    return LIVE_PREFILL[length][0] if length in LIVE_PREFILL else LONG[1] / (LIVE_LONG[1][0] - ANSWER * mean_ms() / 1000)


def mean_ms() -> float:
    """Of a token in Opus's long answer of `launch.sh step`: 54.6 a second."""
    return 1000 / 54.6


def prefill_speeds(tp: int, length: int) -> tuple[float, float]:
    """Tokens a second. If all that a chunk waits for ran beside its computing, it would take as long as the longest of them.
    Taken to be reached: a quarter of the way there with DeepGEMM's index, half of it with b12x's. By how much Wave 1's
    speed at this length was off this model, so will this one be."""
    off, ends = live_prefill(length) * (computing_us(4) + sums_us(4) + index_us("DeepGEMM", length)) / 1e6, []
    for kernel, way in (("DeepGEMM", 1 / 4), ("b12x", 1 / 2)):
        parts = computing_us(tp) + index_us(kernel, length), sums_us(tp), reading_us(tp, length)
        slow, fast = 1e6 / sum(parts), 1e6 / max(parts)
        ends.append(off * (slow + way * (fast - slow)))
    return ends[0], ends[1]


def long_s(tp: int, users: int) -> tuple[float, float]:
    """Seconds for the test with 97K tokens a user: its prompts, and what Wave 1 took beside them by how fast it decoded."""
    name = f"Chat, {users} user{'s' * (users > 1)}, prose"
    beside = LIVE_LONG[users][0] - LONG[users] / live_prefill(LONG[1])
    fast = zip(prefill_speeds(tp, LONG[1]), expected(name, tp), strict=True)
    low, high = (LONG[users] / prompt + beside * mean(LIVE[name]) / answer for prompt, answer in fast)
    return low, high


def busiest(draws: int) -> float:
    """The most of ``draws`` that fall to one of three Sparks, over the mean."""
    total = sum(max(a, b, draws - a - b) * math.comb(draws, a) * math.comb(draws - a, b) for a in range(draws + 1) for b in range(draws - a + 1))
    return total / 3**draws / (draws / 3)


def plan(tp: int) -> dict[str, float]:
    return launch.memory_plan(tp, argparse.Namespace(env=[], kv_gib=None, reference=False))


# --- The tests --------------------------------------------------------------------------------------


class PartsTest(unittest.TestCase):
    def test_the_number_of_patches(self):
        series = [line for line in (ROOT / "patches/series").read_text().splitlines() if line.endswith(".patch")]
        ours = [line for line in series if line.startswith("patches/")]
        self.assertIn(f"{len(series)} patches", section("2. What runs"))
        self.assertIn(f"{len(ours)} local", section("2. What runs"))

    def test_what_the_new_parts_are_worth(self):
        worths = {name: cells[-1] for name, cells in rows("2.1 New since Wave 1").items()}
        once, cut = (1e6 / (computing_us(4) + index_us("DeepGEMM", 25600) + sums) for sums in (sums_us(4), 0))
        quarter, half = ((cut - once) * way / once for way in (1 / 4, 1 / 2))
        self.assertEqual(worths["Prompts in two halves (0304)"], f"{quarter:.0%} to {half:.0%} of TP4's prefill [E]".replace("% to", " to"))
        per_token = {length: computing_us(4) + sums_us(4) + index_us("DeepGEMM", length) for length in (25600, LONG[1])}
        gains = [us / (us - index_us("DeepGEMM", length) + index_us("b12x", length)) - 1 for length, us in per_token.items()]
        self.assertEqual(worths["b12x's index for long prompts (0313)"], "{:.0%} at 25K tokens, {:.0%} at 97K [E], if its trial passes".format(*gains))
        self.assertEqual(worths["All drafts in one CUDA graph (0308)"], "{} to {:.0f} ms of a step [E]".format(*SAVED))
        first = acceptance(mean(LIVE["Chat, 4 users, prose"]), 4)
        one, two = (tokens(first, k) / step_ms(4, k, 4) for k in (1, 2))
        self.assertEqual(worths["One to three drafts, by what they cost (0314)"], f"up to {one / two - 1:.0%} for four users who write prose [E]")

    def test_the_guide_expects_the_same(self):
        guide = (ROOT / "VERIFY_GB10.md").read_text()
        for tp in (4, 3):
            cutoff = launch.DBO_THRESHOLD[tp]
            self.assertIn(f"TP{tp} splits at {cutoff:,}", guide)
            self.assertLess(6500, cutoff)
            self.assertGreaterEqual(chunk(tp), cutoff)
        for size in (6500, 25600, 51200, 100000):
            self.assertIn(str(size), guide)

    def test_the_tests_it_names_exist(self):
        """Every file, and every test in it that is named beside it."""
        for document in ("ARCHITECTURE.md", "VERIFY_GB10.md"):
            text = (ROOT / document).read_text()
            files = {*re.findall(r"tests/(\w+\.py)", text)} | {f"{name}.py" for name in re.findall(r"`(test_\w+)\.\w+`", text)}
            self.assertEqual({file for file in files if not (ROOT / "tests" / file).exists()}, set(), document)
            for file, name in re.findall(r"`(test_\w+)\.(test_\w+)`", text):
                tree = ast.parse((ROOT / "tests" / f"{file}.py").read_text())
                self.assertIn(name, {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}, (document, file))


class StepTest(unittest.TestCase):
    def test_the_model_gives_what_was_measured(self):
        self.assertAlmostEqual(step_ms(4), LIVE_STEP, delta=LIVE_STEP / 100)
        # Four users, from how often one user's drafts are accepted.
        for one, four in (("Chat, 1 user, prose", "Chat, 4 users, prose"), ("Raw, 1 user, code", "Raw, 4 users, code")):
            first = acceptance(mean(LIVE[one]), 1)
            speed = best(lambda k: step_ms(4, k, 4), first, 4, (2, 3))
            self.assertAlmostEqual(speed, mean(LIVE[four]), delta=0.03 * speed, msg=four)

    def test_bytes_per_step(self):
        table = rows("4.1 What a Spark reads")
        for name in trunk(4):
            self.assertEqual(table[name][1:], [f"{trunk(tp)[name]:.3f}" for tp in SIZES], name)
        for name, value in {
            "All that is read once": lambda tp: sum(trunk(tp).values()),
            "Experts, for each token verified": token_experts,
            "One pass of the draft model": draft,
        }.items():
            self.assertEqual(table[name][1:], [f"{value(tp):.3f}" for tp in SIZES], name)

    def test_milliseconds_per_step(self):
        table = rows("4.2 From bytes to milliseconds")
        for users, whose in ((1, "one user"), (4, "four users")):
            for drafts in (1, 2, 3):
                name = f"Step for {whose}, {drafts} draft{'s' * (drafts > 1)}"
                fits = [tp > 2 or users * (drafts + 1) <= W2_STEP_TOKENS for tp in SIZES]
                self.assertEqual(table[name], [f"{step_ms(tp, drafts, users):.1f} ms" if fit else "–" for tp, fit in zip(SIZES, fits)], name)
        self.assertEqual(table["Read with 2 drafts"], [f"{step_reads(tp):.2f} GB" for tp in SIZES])
        self.assertEqual(table["Half of the collectives, 2 drafts"], [f"{sums_ms(tp):.2f} ms" for tp in SIZES])
        self.assertIn("reads the experts of {:.1f}, {:.1f} or {:.1f} tokens".format(*(worth(k, 4) for k in (1, 2, 3))), section("4.2"))

    def test_expected_speeds(self):
        table, steps = rows("1. Expected result"), []
        for tp in SIZES:
            if tp > 2:
                steps.append(span(*(step_ms(tp) - saved for saved in SAVED), step=0.5) + " ms")
            else:
                ends = zip((EVEN, UNEVEN), SAVED, strict=True)
                steps.append(span(*(paged_ms(tp, 2, 1, lambda uses: absent(tp, uses, chances)) - saved for chances, saved in ends)) + " ms")  # noqa: B023
        self.assertEqual(table["Decode step, 2 drafts"], ["36.2 / 36.95 ms", *steps])
        for name, (*_, opus, astra) in LIVE.items():
            self.assertEqual(table[name], [f"{opus} / {astra}", *(span(*expected(name, tp)) for tp in SIZES)], name)

    def test_expected_prompts(self):
        table = rows("1. Expected result")
        for length in (*LIVE_PREFILL, LONG[1]):
            speeds = [span(*prefill_speeds(tp, length), step=50 if tp > 1 else 10) for tp in SIZES]
            cells = table[f"Prefill, {length / 1000:.3g}K tokens"]
            self.assertEqual(cells[1:], speeds, length)
            if length in LIVE_PREFILL:
                self.assertEqual(cells[0], "{:,} / {:,}".format(*LIVE_PREFILL[length]))
        for users, name in ((1, "Prompt of 97K, answer of 512"), (4, "Four of those at once")):
            seconds = [span(*long_s(tp, users)) + " s" if tp > 1 or users == 1 else "–" for tp in SIZES]
            self.assertEqual(table[name], ["{:.0f} / {:.0f} s".format(*LIVE_LONG[users]), *seconds])

    def test_the_targets(self):
        """What the brief asks of four Sparks, next to what the model expects."""
        table = rows("1.1 Against the targets")
        for target, value in {
            "Prefill 3,400 to 3,800 tokens/s": span(*prefill_speeds(4, 25600), step=50) + " at 25.6K",
            "Prefill ≥ 2,800 tokens/s at 100K": span(*prefill_speeds(4, LONG[1]), step=50),
            "Chat, 1 user ≥ 60": "{} with prose, {} with JSON".format(*(span(*expected(f"Chat, 1 user, {kind}", 4)) for kind in ("prose", "JSON"))),
            "Step ≤ 33.5 ms": rows("1. Expected result")["Decode step, 2 drafts"][1],
            "Chat, 4 users ≥ 145": span(*expected("Chat, 4 users, prose", 4)),
            "Raw, 4 users ≥ 200": span(*expected("Raw, 4 users, code", 4)) + " with code",
        }.items():
            self.assertEqual(table[target][0], value, target)
        # Even if nothing but the native weights were read, once for each step and without any network:
        self.assertIn(f"{step_reads(4) / BUS * 1000:.1f} ms", section("1.1 Against the targets"))


class PrefillTest(unittest.TestCase):
    def test_the_model_gives_what_was_measured(self):
        """From the prompt of 25.6K tokens to that of 97K, for which nothing was fitted."""
        us = computing_us(4) + sums_us(4) + index_us("DeepGEMM", LONG[1])
        self.assertAlmostEqual(1e6 / us, live_prefill(LONG[1]), delta=60)

    def test_a_token(self):
        table = rows("5.1 What a prompt token takes")
        self.assertEqual(table["Multiplications, without the index"], [f"{multiplications(tp):.2f}" for tp in SIZES])
        for name, value in {
            "Computing": computing_us, "Sums over the cables": sums_us, "Absent experts from the drive, at 25.6K tokens": lambda tp: reading_us(tp, 25600),
            "Index at 25.6K tokens, DeepGEMM": lambda tp: index_us("DeepGEMM", 25600), "The same, b12x": lambda tp: index_us("b12x", 25600),
            "Index at 97K tokens, DeepGEMM": lambda tp: index_us("DeepGEMM", LONG[1]), "The same at 97K, b12x": lambda tp: index_us("b12x", LONG[1]),
        }.items():  # fmt: skip
            self.assertEqual(table[name], [f"{value(tp):.0f} µs" if value(tp) else "–" for tp in SIZES], name)
        self.assertIn(f"{rate():.1f} × 10¹² multiplications", section("5.1 What a prompt token takes"))


class ThreeTest(unittest.TestCase):
    def test_silent_units(self):
        table = rows("7.1 Silent units")
        for name, units, whole in (
            ("Attention heads", PARAMS["n_heads"], 1), ("GDP heads", PARAMS["gdp"]["n_qk_heads"], 1), ("Neurons of a dense layer", PARAMS["hidden_dim"], 128),
            ("Neurons of an expert, routed or shared", NEURONS, 128), ("Tokens of the vocabulary", PARAMS["vocab_size"], 64),
        ):  # fmt: skip
            each = share(units, 3, whole)
            self.assertEqual(table[name], [f"{units:,}", f"{3 * each:,}", f"{each:,}", f"{3 * each / units - 1:.2%}"], name)
        silent = step_reads(3)
        with mock.patch(f"{__name__}.share", lambda units, tp, whole=1: units / tp):
            self.assertIn(f"A step reads {silent / step_reads(3) - 1:.1%} more", section("7.1 Silent units"))

    def test_against_whole_experts_and_a_pipeline(self):
        table = rows("7.3 Against the alternatives")
        # Every expert whole on one of the Sparks: the one that has the most of those a step needs sets the pace.
        whole = LAYERS["E"] * NEURONS * ROUTED * 2 * LATENT * MXFP4 / 3 / 1e9
        uses = {1: 3 * ROUTED, 4: round(FOUR_WORTH * ROUTED)}
        parallel = {n: step_ms(3, 2, n) + worth(2, n) * (whole * busiest(uses[n]) - token_experts(3)) / BUS * 1000 for n in (1, 4)}
        # Every layer whole on one of the Sparks: a pass goes through them in turn, up to three passes at a time.
        def through(users):
            return (sum(trunk(1).values()) + worth(2, users) * token_experts(1) + 2 * draft(1, 4 if users == 4 else 1)) / BUS * 1000

        rounds = [max(max(map(through, batches)), sum(map(through, batches)) / 3) for batches in ((1, 1, 1, 1), (4,))]
        steps = step_ms(3), parallel[1], through(1)
        self.assertEqual(table["Step, 1 user, 2 drafts"], [f"{ms:.1f} ms" for ms in steps])
        for users, times in ((1, steps), (4, (step_ms(3, 2, 4), parallel[4], min(rounds)))):
            name = f"Chat, {users} user{'s' * (users > 1)}, prose, 2 drafts"
            gain = mean(LIVE[name.removesuffix(", 2 drafts")]) * step_ms(4, 2, users)
            self.assertEqual(table[name], [f"{gain / ms:.0f}" for ms in times])
        text = section("7.3 Against the alternatives")
        for draws in (10, 30):
            self.assertIn(f"{busiest(draws) - 1:.0%}", text)


class DriveTest(unittest.TestCase):
    def test_what_a_share_means(self):
        table = rows("8.3 What the share in memory means")
        first = {users: acceptance(mean(LIVE[name]), users) for users, name in ((1, "Chat, 1 user, prose"), (4, "Chat, 4 users, prose"))}
        for tp, shares, speed, name in ((2, (0.98, 0.95, 0.92, 0.9), DRIVE, "TP2"), (2, (0.98, 0.95, 0.92, 0.9), NFS, "TP2 over NFS"), (1, (0.9, 0.8, 0.7, 0.6), DRIVE, "TP1")):  # fmt: skip
            self.assertEqual(table[f"{name}, in memory"], [f"{s:.0%}" for s in shares])

            def ms(k, users, share):
                return paged_ms(tp, k, users, lambda uses: (1 - share) * different(EVEN, uses), speed)  # noqa: B023

            for k in (1, 2):
                self.assertEqual(table[f"{name}, step with {k} draft{'s' * (k > 1)}"], [f"{ms(k, 1, s):.0f} ms" for s in shares])
            for users, whose in ((1, "1 user"), (4, "4 users")):
                speeds = [best(lambda k: ms(k, users, s), first[users], users, (1, 2)) for s in shares]  # noqa: B023
                self.assertEqual(table[f"{name}, chat prose, {whose}"], [f"{x:.0f}" for x in speeds])

    def test_how_many_are_found(self):
        """By the two laws: of the different experts that a step with 2 drafts uses, as the log counts."""
        for tp in SLOTS:
            low, high = (1 - absent(tp, 30, chances) / different(chances, 30) for chances in (EVEN, UNEVEN))
            self.assertIn(f"TP{tp}: {low:.0%} to {high:.0%}".replace("% to", " to"), section("8.3 What the share in memory means"))

    def test_the_experts_in_memory(self):
        """As many as the launcher's plan leaves room for, by the pager's own rule."""
        for tp, slots in SLOTS.items():
            buffers = pager.staging_buffers(launch.STAGING_GIB[tp] * 2**30 // RECORD[tp])
            rest = plan(tp)["experts"] * 2**30 - (buffers + 2 * pager.WAVE) * RECORD[tp]
            current = int(rest / (RECORD[tp] * (LAYERS["E"] + 1)))
            self.assertEqual(current, {2: 330, 1: 116}[tp])  # TP1: the 50 GiB cap
            self.assertIn("330 or 116 slots per layer", section("10. Memory"))
            # The W2 fixture models its original 48-record waves and budgets.
            old = (71 if tp == 2 else 59) * 2**30 // RECORD[tp]
            self.assertEqual((old - 183 - 96) // 37, slots)
            self.assertEqual(rows("1. Expected result")["Experts in memory"][5 - tp], f"{slots} of 512")


class MemoryTest(unittest.TestCase):
    def test_the_plan(self):
        table = rows("10. Memory")
        plans = {tp: plan(tp) for tp in SIZES}
        for name, value in {
            "All weights but the experts": lambda p: p["weights"],
            "Experts": lambda p: p["experts"],
            "Key/value cache": lambda p: p["KV cache"],
            "CUDA, its graphs, buffers, Python": lambda p: p["engine"],
            "Temporary load allowance": lambda p: p.get("load peak", 0),
            "Temporary prefill allowance": lambda p: p.get("prefill peak", 0),
            "What the container may use": lambda p: sum(p.values()) - p["guard"],
            "Startup reserve": lambda p: p["guard"],
            "Needed to start": lambda p: sum(p.values()),
        }.items():
            self.assertEqual(table[name], [f"{value(plans[tp]):g}" for tp in SIZES], name)
        least = [sum(launch.memory_plan(tp, argparse.Namespace(env=[], kv_gib=None, reference=False), available=0).values()) for tp in (2, 1)]
        self.assertIn("down to {:g} GiB in all on two and {:g} on one".format(*least), section("10. Memory"))
        refusals = "`GiB of memory available, {:g} needed` (four Sparks), `{:g}` (three), `{:g}` (two) or `{:g}` (one)"
        self.assertIn(refusals.format(*(sum(plans[tp].values()) for tp in (4, 3)), *least), (ROOT / "VERIFY_GB10.md").read_text())
        serve = {"Longest context": launch.CONTEXT, "Users at a time": launch.USERS, "Prompt tokens in a step": launch.CHUNK}
        short = {1 << 20: "1M", 1 << 18: "256K", 1 << 17: "128K", 1 << 16: "64K"}
        for name, values in serve.items():
            self.assertEqual(table[name], [short.get(values[tp], f"{values[tp]:,}") for tp in SIZES], name)
        self.assertIn("at most " + "{:,}, {:,}, {:,} and {:,} of its tokens".format(*map(chunk, SIZES)), section("10. Memory"))

    def test_what_stays_free(self):
        """Of the 116 GiB that an idle Spark has: less what is really loaded, and not what was planned for it."""
        table = rows("10. Memory")
        loaded, cache, engine = ([float(cell) for cell in table[name]] for name in ("Loaded: weights and experts", "Key/value cache", "In use beside them, as computed"))
        free = [f"{116 - sum(parts):.0f}" for parts in zip(loaded, cache, engine, strict=True)]
        self.assertEqual(table["So free, of 116"], free)
        self.assertEqual(free, ["23", "15", "15", "21"])
        for tp, gib in zip(SIZES, loaded):
            planned = plan(tp)
            self.assertTrue(planned["weights"] + planned["experts"] - 1.5 <= gib <= planned["weights"] + planned["experts"], (tp, gib))


class DiskTest(unittest.TestCase):
    def test_packs_and_snapshots(self):
        table = rows("11. Disk, and where the weights come from")
        packs = {tp: launch.WEIGHTS[tp][1] for tp in (2, 1)}
        self.assertEqual(table["Packs of experts, all ranks"], ["–", "–", *(f"{tp} × {packs[tp]} GiB" for tp in (2, 1))])
        sizes = [tp * (launch.WEIGHTS[tp][0] + (launch.WEIGHTS[tp][1] if tp > 2 else 0)) for tp in SIZES]
        self.assertEqual(table["Snapshots, all ranks"], [f"{size} GiB" for size in sizes])
        kept = test_image.LayoutTest
        kept.setUpClass()
        image = sum(size or 32 * 2**20 for size in kept.layers.values()) / test_image.GIB
        for name, free in fakes.FREE_GIB.items():
            self.assertEqual(table[name][:2], [f"{free} GiB" if free < 1024 else f"{free / 1024:.1f} TiB", f"{free - image:,.0f} GiB"], name)
        room, all_packs = fakes.FREE_GIB["spark-node-a"] - image - launch.DISK_RESERVE_GIB, sum(tp * size for tp, size in packs.items())
        self.assertIn(f"all packs, {all_packs} GiB, and the snapshots for four Sparks or for three", table["spark-node-a"][2])
        self.assertTrue(all_packs + max(sizes) < room < all_packs + sizes[0] + sizes[1])

    def test_layers_on_gb10_c_worker(self):
        layout = test_image.LayoutTest
        layout.setUpClass()
        sizes = {part: layout.layers[part] or 32 * 2**20 for part in test_image.PARTS}
        used, free = 0.0, fakes.FREE_GIB["spark-node-c"]
        table = rows("The image, layer by layer")
        for part, size in sizes.items():
            size /= test_image.GIB
            (cells,) = [cells for name, cells in table.items() if name.startswith(f"{part} ")]
            self.assertEqual([cell.strip("*") for cell in cells], [f"{x:.3f}" for x in (size, used, used + 2 * size, free - used - size)], part)
            used += size
        peak = launch.pull_peak([*sizes.items()], (), keeps_packed=False) / test_image.GIB
        self.assertIn(f"{peak:.1f} GiB at the peak", section("The image, layer by layer"))
        self.assertIn(f"{used:.1f} GiB in the end", section("The image, layer by layer"))


class LayoutTest(unittest.TestCase):
    def test_every_choice_is_there(self):
        """The table at the top has all choices of Sparks that the launcher takes, and no others."""
        top = TEXT[: TEXT.index("## 2. What runs")]
        named = {*re.findall(r"`(\w+)`", "".join(line for line in top.splitlines() if line.startswith("| **TP")))}
        self.assertEqual(named, {choice.split()[-1] if "--tp 4" not in choice else launch.RING for choice in LAYOUTS} - {"spark-node-a", "spark-node-b"} | {"a", "b"})


if __name__ == "__main__":
    unittest.main()
