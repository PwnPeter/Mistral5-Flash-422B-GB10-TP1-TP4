"""csrc/ml5_sm121.cu itself, compiled for the CPU and called through ml5_spark/sm121.py.

tests/cuda_shim runs each CUDA thread of the kernels as an OS thread, so this covers the
indexing, the reductions, the rounding and the argument layout of the code the GPU runs.
What it cannot show is PDL ordering and speed: VERIFY_GB10.md checks those on the GPU.
"""

import ctypes
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch
from patched import site_packages

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/sparknet")]
BF16 = torch.bfloat16
HIDDEN = 5632  # Mistral 5 Flash


def setUpModule():
    global sm121, build
    build = tempfile.TemporaryDirectory()
    lib = f"{build.name}/libml5_cpu.so"
    subprocess.run(
        ["clang++", "-x", "c++", "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Werror", "-Wno-unknown-pragmas",
         "-DML5_CPU_SHIM", "-I", ROOT / "tests/cuda_shim", "-shared", "-fPIC", "-o", lib, ROOT / "csrc/ml5_sm121.cu"],
        check=True,
    )  # fmt: skip
    os.environ.update(ML5_SM121_LIB=lib, VLLM_ML5_L2_PREFETCH_MB="8")
    from ml5_spark import sm121


def tearDownModule():
    build.cleanup()


def fma(a, b, c):
    return (a.double() * b.double() + c.double()).float()


class Case:
    """One block's tensors, the kernel's result and the same maths written with torch."""

    def __init__(self, rows, hidden=HIDDEN, write=True, extra=False, reads=2, seed=0, padding=0):
        g = torch.Generator().manual_seed(seed)
        normal = lambda *shape: torch.randn(shape, generator=g)  # noqa: E731
        self.rows, self.hidden, self.write = rows, hidden, write
        # Rows of real tensors can be views of wider ones.
        wide = lambda width: (30 * normal(rows, width + padding)).to(BF16)[:, :width]  # noqa: E731
        self.streams = wide(3 * hidden)
        self.update = wide(hidden) if write else None
        self.extra = wide(hidden) if extra else None
        self.write_logit, self.retention_logit = normal(3), normal(3)
        self.new_streams = torch.zeros(rows, 3 * hidden, dtype=BF16)
        self.reads = [
            (normal(3), (1 + 0.1 * normal(hidden)).to(BF16), 1e-5, torch.zeros(rows, hidden, dtype=BF16)) for _ in range(reads)
        ]

    def run(self):
        sm121.wide_write_read_rms_norm(
            0, self.streams, self.update, self.extra, self.write_logit, self.retention_logit, 0.1, self.new_streams, self.reads
        )
        return self

    def expected(self):
        x = self.streams.float().view(self.rows, 3, self.hidden)
        if self.write:
            update = self.update.float() + (self.extra.float() if self.extra is not None else 0)
            gain = 2 * torch.sigmoid(self.write_logit)
            keep = fma(torch.sigmoid(-self.retention_logit), torch.tensor(-0.1), torch.tensor(1.0))
            x = torch.stack([fma(update, gain[s], x[:, s] * keep[s]) for s in range(3)], 1).to(BF16).float()
        outs = []
        for logit, weight, eps, _ in self.reads:
            factor = torch.sigmoid(logit).to(BF16).float()
            mix = torch.zeros(self.rows, self.hidden)
            for s in range(3):
                mix = fma(factor[s], x[:, s], mix)
            mix = mix.to(BF16).float()
            scale = torch.rsqrt((mix * mix).sum(1, keepdim=True) / self.hidden + eps)
            outs.append((mix * scale * weight.float()).to(BF16))
        return x.reshape(self.rows, -1).to(BF16), outs


def steps_apart(a, b):
    """Distance in BF16 values: 1 for neighbours."""
    ordered = lambda t: (lambda i: torch.where(i < 0, -32768 - i, i))(t.view(torch.int16).int())  # noqa: E731
    return (ordered(a) - ordered(b)).abs()


class WideResidualTest(unittest.TestCase):
    def test_sparknet_channel(self):
        from threading import Lock
        from sparknet.oneshot.runtime import RoceOneshotAllReduce

        updates = torch.empty(17, HIDDEN, dtype=BF16)
        rt = SimpleNamespace(
            topology="chain3", world_size=3, rank=1, stripe_count=2, _blocks=64, _counter_classes=7,
            _slot_bytes=262144, _layout=SimpleNamespace(slots=2, flag_stride=128), _trace_base=0, _lock=Lock(),
            _send_base=16, _recv_base=32, _flag_base=48, _ctrl_base=64,
            _counters=torch.zeros(17, dtype=torch.int32), device="cuda",
            _order_stream=mock.Mock(), _mark_stream=mock.Mock(), check_health=mock.Mock(),
            should_allreduce=lambda x: x.is_contiguous(),
        )
        rt._counter_indices = lambda n: RoceOneshotAllReduce._counter_indices(rt, n)
        comm = SimpleNamespace(disabled=False, _runtime=rt)
        for topology, world in (("direct", 2), ("chain3", 3), ("ring4", 4)):
            for rank in range(world):
                with mock.patch.multiple(rt, topology=topology, world_size=world, rank=rank):
                    for m in (1, 3, 4, 12, 16):
                        self.assertTrue(sm121.can_fuse(comm, updates[:m]))
        with mock.patch.object(rt, "_slot_bytes", updates[:12].nbytes - 1):
            self.assertFalse(sm121.can_fuse(comm, updates[:12]))
        with mock.patch.object(rt, "topology", "ring4"):
            self.assertFalse(sm121.can_fuse(comm, updates[:4]))
        self.assertFalse(sm121.can_fuse(comm, updates[:3].float()))
        self.assertFalse(sm121.can_fuse(comm, updates))
        self.assertFalse(sm121.can_fuse(comm, updates[::2]))
        with mock.patch.object(rt, "_trace_base", 16):
            self.assertFalse(sm121.can_fuse(comm, updates[:3]))
        with (mock.patch("torch.cuda.device"), mock.patch("torch.cuda.current_stream"),
              mock.patch("torch.cuda.is_current_stream_capturing", return_value=True),
              mock.patch.object(sm121, "wide_write_read_rms_norm") as launch):
            sm121.reduce_wide(comm, None, updates[:3], None, None, None, 0.1, None, [], [])
            r = launch.call_args.kwargs["roce"]
            self.assertEqual((r.stage, r.tail, r.rung, r.arrival, r.rows), (3, 10, 15, 16, 3))
            rt._order_stream.assert_called_once_with(True)
            rt._mark_stream.assert_called_once_with(True)
            with self.assertRaises(ValueError):
                sm121.reduce_wide(comm, None, updates[:3], updates[::2][:3], None, None, 0.1, None, [], [], pre_add=True)
            rt.check_health.side_effect = RuntimeError("timeout")
            with self.assertRaisesRegex(RuntimeError, "timeout"):
                sm121.reduce_wide(comm, None, updates[:3], None, None, None, 0.1, None, [], [])
            launch.assert_called_once()

    def test_sparknet_fused_slots(self):
        from fused import check_reduction

        for world in (3, 4):
            for rank in range(world):
                for rows in [1]:
                    with self.subTest(world=world, rank=rank, rows=rows):
                        check_reduction(self, "cpu", world, rank, rows, 1 + rank % 2)
                        check_reduction(self, "cpu", world, rank, rows, 1 + rank % 2, pre_add=True)

    def check(self, case):
        case.run()
        streams, outs = case.expected()
        if case.write:
            self.assertTrue(torch.equal(case.new_streams, streams), "residual streams differ")
        differing = total = 0
        for (_, _, _, got), want in zip(case.reads, outs, strict=True):
            apart = steps_apart(got, want)
            self.assertLessEqual(apart.max().item(), 1)
            differing += (apart > 0).sum().item()
            total += apart.numel()
        # The squares are summed in another order than torch's, which now and then moves a
        # value that sat on a rounding boundary.
        self.assertLess(differing / total, 1e-3)

    def test_every_variant_matches_torch(self):
        for write, extra in ((True, False), (True, True), (False, False)):
            for reads in (1, 2):
                with self.subTest(write=write, extra=extra, reads=reads):
                    self.check(Case(4, write=write, extra=extra, reads=reads, seed=reads))

    def test_row_counts_and_widths(self):
        for rows, hidden in ((1, HIDDEN), (17, HIDDEN), (3, 6144), (3, 2048), (2, 8)):
            with self.subTest(rows=rows, hidden=hidden):
                self.check(Case(rows, hidden, seed=rows))

    def test_padded_rows(self):
        self.check(Case(3, extra=True, padding=64))

    def test_a_row_does_not_depend_on_its_batch(self):
        batch = Case(6).run()
        for row in range(6):
            alone = Case(6)
            alone.rows = 1
            alone.streams, alone.update = alone.streams[row : row + 1], alone.update[row : row + 1]
            alone.run()
            self.assertTrue(torch.equal(alone.new_streams[0], batch.new_streams[row]))
            for one, all_rows in zip(alone.reads, batch.reads, strict=True):
                self.assertTrue(torch.equal(one[3][0], all_rows[3][row]))

    def test_repeats_are_bit_identical(self):
        a, b = Case(5, seed=9).run(), Case(5, seed=9).run()
        self.assertTrue(torch.equal(a.reads[1][3], b.reads[1][3]) and torch.equal(a.new_streams, b.new_streams))

    def test_what_the_kernel_cannot_take_goes_to_triton(self):
        ok = torch.zeros(2, HIDDEN, dtype=BF16)
        self.assertTrue(sm121.wide_supported(HIDDEN, (ok, None)))
        self.assertFalse(sm121.wide_supported(HIDDEN, (ok.float(),)))
        self.assertFalse(sm121.wide_supported(HIDDEN + 4, (ok,)))
        self.assertFalse(sm121.wide_supported(6152, (ok,)))
        self.assertFalse(sm121.wide_supported(HIDDEN, (torch.zeros(HIDDEN + 1, dtype=BF16)[1:],)))
        self.assertFalse(sm121.wide_supported(HIDDEN, (torch.zeros(2, HIDDEN + 1, dtype=BF16)[:, :HIDDEN],)))

    def test_bad_launch_raises(self):
        with self.assertRaisesRegex(RuntimeError, "invalid argument"):
            Case(1, 8192).run()


def copied(text, minimum):
    """The three drafts for a request that holds ``text``, or None: what followed the longest earlier
    match of its last tokens (up to 32 count, the latest wins a tie), going round when it is short."""
    best = (0, 0)
    for end in range(1, len(text)):
        length = 0
        while length < min(end, 32) and text[end - 1 - length] == text[-1 - length]:
            length += 1
        best = max(best, (length, end))
    length, end = best
    return [text[end + k % (len(text) - end)] for k in range(3)] if length >= minimum else None


class CopySuffixTest(unittest.TestCase):
    """What a request has already written once is the best draft of what comes next."""

    WIDTH, VOCAB = 701, 512  # so that rows start anywhere in a 128-bit pack

    def run_batch(self, texts, minimum=4, temperature=0.0, sampled=1, slots=None, logits=None, rows=None):
        """The drafts of a batch whose request ``i`` sits in slot ``slots[i]``. MTP drafted -7."""
        slots = list(range(len(texts))) if slots is None else slots
        # A slot had other requests before, whose tokens still lie behind the new one's.
        history = torch.full((max(slots) + 2, max(self.WIDTH, *map(len, texts))), 7, dtype=torch.int32)
        length = torch.zeros(len(history), dtype=torch.int32)
        for slot, text in zip(slots, texts, strict=True):
            if slot >= 0:
                history[slot, : len(text)], length[slot] = torch.tensor(text, dtype=torch.int32), len(text)
        per_row = lambda value, dtype: torch.as_tensor(value, dtype=dtype).expand(len(texts)).contiguous()  # noqa: E731
        drafts = torch.full((len(texts), 3), -7)
        sm121.copy_suffix(
            0, minimum, drafts, torch.tensor(slots), per_row(sampled, torch.int32), history, length,
            torch.full((len(history),), temperature), logits, rows,
        )  # fmt: skip
        return drafts.tolist()

    def test_it_drafts_what_followed_the_longest_earlier_match(self):
        g = torch.Generator().manual_seed(18)
        texts = []
        for trial in range(60):
            # A small alphabet repeats itself at every length, a large one hardly ever.
            text = torch.randint(0, (2, 4, 400)[trial % 3], (int(torch.randint(1, self.WIDTH, (1,), generator=g)),), generator=g).tolist()
            if trial % 2 and len(text) > 90:  # and a long passage that comes back word for word
                start, size = int(torch.randint(0, 40, (1,), generator=g)), 4 + trial % 40
                text = text[:-size] + text[start : start + size]
            texts.append(text)
        texts += [[7] * n for n in (1, 2, 5, 6, 40, self.WIDTH)] + [[1, 2, 3] * 40, [1, 2, 3, 4] * 2]
        found = 0
        for minimum in (4, 16):
            wanted = [copied(text, minimum) for text in texts]
            self.assertEqual(self.run_batch(texts, minimum), [draft or [-7] * 3 for draft in wanted])
            found += sum(draft is not None for draft in wanted)
        self.assertGreater(found, 40)
        self.assertLess(found, 2 * len(texts) - 20)

    def test_a_long_history_is_searched_to_its_start(self):
        end, texts = [*range(100, 140)], []  # each thread reads every 1,024th token, and 8,192 at a time
        for places in ({5: end}, {5: end[20:], 5 + 1024: end[20:]}, {5: end, 5 + 8192: end}, {5: end, 3000: end[8:]}, {5: end, 3000: end[9:]}):
            texts.append([*range(1000, 20963)] + end)
            for start, passage in places.items():
                texts[-1][start : start + len(passage)] = passage
        wanted = [copied(text, 16) for text in texts]
        # Beyond 32 tokens a longer match is no better, and the later one wins.
        self.assertEqual([draft[0] - 1000 for draft in wanted], [45, 25 + 1024, 45 + 8192, 3032, 45])
        self.assertEqual(self.run_batch(texts, 16), wanted)

    def test_requests_without_a_new_token_keep_their_drafts(self):
        loop = [1, 2, 3, 4] * 9
        self.assertEqual(self.run_batch([loop, loop, loop], sampled=[1, 0, 2]), [[1, 2, 3], [-7] * 3, [1, 2, 3]])
        self.assertEqual(self.run_batch([loop, loop], slots=[-1, 3]), [[-7] * 3, [1, 2, 3]])

    def test_a_token_outside_the_vocabulary_is_never_drafted(self):
        # Image placeholders sit in the history too.
        text = [1, 2, 3, 4, 5, self.VOCAB, 6, 1, 2, 3, 4, 5]
        logits = torch.zeros(1, 3, self.VOCAB, dtype=BF16)
        self.assertEqual(self.run_batch([text], logits=logits), [[-7] * 3])

    def test_sampling_sees_a_copied_draft_as_certain(self):
        """Rejection sampling stays exact only against the distribution a draft came from: here one token."""
        loop, new = [1, 2, 3, 4] * 9, list(range(40))
        for dtype in (BF16, torch.float32):
            for temperature in (0.0, 0.01, 1.3):
                with self.subTest(dtype=dtype, temperature=temperature):
                    before = torch.randn(4, 3, self.VOCAB, generator=torch.Generator().manual_seed(1)).to(dtype)
                    logits = before.clone()
                    # Slot 2 has its logits in row 1 here, slot 0 on another rank, and slot 1 nothing to copy.
                    where = torch.tensor([-1, 0, 1, 2, 3], dtype=torch.int32)
                    drafts = self.run_batch([loop, new, loop], slots=[0, 1, 2], temperature=temperature, logits=logits, rows=where)
                    self.assertEqual(drafts, [[1, 2, 3], [-7] * 3, [1, 2, 3]])
                    if temperature:
                        chance = torch.softmax(logits[1].float() / temperature, -1)
                        self.assertTrue(torch.equal(chance, torch.nn.functional.one_hot(torch.tensor([1, 2, 3]), self.VOCAB).float()))
                        self.assertTrue(logits[1].isfinite().all())
                        logits[1] = before[1]
                    self.assertTrue(torch.equal(logits, before), "another request's logits changed")

    def test_without_the_logits_sampled_requests_keep_their_drafts(self):
        loop = [1, 2, 3, 4] * 9
        self.assertEqual(self.run_batch([loop], temperature=0.7), [[-7] * 3])
        self.assertEqual(self.run_batch([loop], temperature=0.7, logits=torch.zeros(3, 3, self.VOCAB, dtype=torch.float16)), [[-7] * 3])
        self.assertEqual(self.run_batch([loop]), [[1, 2, 3]])


class Request(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_void_p), ("bytes", ctypes.c_int), ("time_ns", ctypes.c_ulonglong)]


class PrefetchTest(unittest.TestCase):
    def requests(self, args):
        sm121.launch_prefetch(0, args)
        buffer = (Request * 4096)()
        return buffer[: sm121.library().shim_take_requests(buffer)]

    def test_budget_is_spent_in_read_order(self):
        gate, down = torch.zeros(512, HIDDEN, dtype=BF16), torch.zeros(1536, HIDDEN, dtype=torch.uint8)
        args = sm121.plan_prefetch([gate, down], budget=8_000_000)
        self.assertEqual((args.ptr[0], args.bytes[0]), (gate.data_ptr(), 512 * HIDDEN * 2))
        self.assertEqual((args.ptr[1], args.bytes[1]), (down.data_ptr(), 8_000_000 - 512 * HIDDEN * 2))
        self.assertEqual(list(args.bytes)[2:], [0, 0])

    def test_requests_cover_the_plan_once_and_are_paced(self):
        weights = [torch.zeros(200_000, dtype=torch.uint8), torch.zeros(65536 * 3 + 48, dtype=torch.uint8)]
        args = sm121.plan_prefetch(weights, budget=10**9)
        requests = self.requests(args)
        covered = []
        for r in requests:
            self.assertTrue(0 < r.bytes <= 65536 and r.bytes % 16 == 0)
            if covered and covered[-1][1] == r.ptr:
                covered[-1][1] += r.bytes
            else:
                covered.append([r.ptr, r.ptr + r.bytes])
        self.assertEqual(covered, [[w.data_ptr(), w.data_ptr() + w.numel()] for w in weights])
        gaps = [b.time_ns - a.time_ns for a, b in zip(requests[1:], requests[2:])]
        self.assertGreaterEqual(min(gaps), sm121.PREFETCH_PACE_NS)

    def test_packed_away_weights_cost_nothing(self):
        self.assertEqual(self.requests(sm121.plan_prefetch([torch.empty(0)], budget=1000)), [])

    def test_strided_weights_are_refused(self):
        with self.assertRaises(ValueError):
            sm121.plan_prefetch([torch.zeros(64, 64)[:, ::2]], budget=1000)


class WindowTest(unittest.TestCase):
    """The op that the patches put around the trunk's all-reduces, over the 52 blocks of the model."""

    def setUp(self):
        self.events, self.names, self.cut = [], {}, False
        self.context = SimpleNamespace(cudagraph_runtime_mode="full")
        record = self.events.append

        class Stream:
            cuda_stream = 0

            def __init__(self, name="side"):
                self.name = name

            def wait_stream(self, other):
                record(f"{self.name} waits for {other.name}")

            def __enter__(self):
                self.outside, self.now[0] = self.now[0], self.name

            def __exit__(self, *_):
                self.now[0] = self.outside

        now = Stream.now = ["main"]

        class Linear(SimpleNamespace):
            def __call__(self, x):
                record(f"{self.name} on {now[0]}")
                self.took = x
                return (x[0] if isinstance(x, tuple) else x), None


        def launch(stream, args):
            record("read " + " ".join(self.names[p] for p in args.ptr if p))

        modules = {
            "vllm.config.compilation": {"CUDAGraphMode": SimpleNamespace(PIECEWISE="piecewise")},
            "vllm.distributed": {"tensor_model_parallel_all_reduce": lambda x: record("all-reduce") or x},
            "vllm.forward_context": {"get_forward_context": lambda: self.context},
            "vllm.model_executor.layers.fusion.quant_activation": {"QuantizedActivation": lambda *parts: parts},
            "vllm.model_executor.layers.quantization.utils.quant_utils": {"kMxfp8Dynamic": "MXFP8"},
            "vllm.utils.torch_utils": {"current_stream": lambda: Stream("main"), "direct_register_custom_op": lambda **_: None},
            "vllm.v1.worker.ubatching": {"dbo_enabled": lambda: self.cut},
        }
        self.Linear = Linear
        for name in [*modules]:
            for parent in Path(name.replace(".", "/")).parents:
                modules.setdefault(str(parent).replace("/", "."), {})
        for name, content in modules.items():
            modules[name] = ModuleType(name)
            vars(modules[name]).update(content)
        for patch in (
            mock.patch.dict(sys.modules, modules), mock.patch.object(torch.cuda, "Stream", Stream),
            mock.patch.object(torch.cuda, "stream", lambda stream: stream),
            mock.patch.object(torch.Tensor, "record_stream", lambda x, stream: record(f"kept for {stream.name}")),
            mock.patch.object(sm121, "launch_prefetch", launch),
        ):  # fmt: skip
            patch.start()
            self.addCleanup(patch.stop)
        source = site_packages() / "vllm/models/mistral/mistral_large5/nvidia/prefetch.py"
        spec = importlib.util.spec_from_file_location("prefetch", source)
        self.prefetch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.prefetch)

        pattern = json.loads((ROOT / "tests/fixtures/params.json").read_text())["hybrid_layer_pattern"]
        self.layers = [self.block(i, *kinds) for i, kinds in enumerate(re.findall("([M*])([E-]?)", pattern))]
        self.prefetch.attach_windows(self.layers)

    def linear(self, name, packed=False):
        """A linear layer. b12x moves the weights of a packed one and leaves ``weight`` empty."""
        weight = torch.zeros(64)
        self.names[weight.data_ptr()] = name
        if not packed:
            return self.Linear(name=name, weight=weight)
        return self.Linear(name=name, weight=torch.empty(0), b12x_mxfp8_packed_weight=SimpleNamespace(weight=SimpleNamespace(values=weight)))

    def block(self, i, mixer, ffn):
        spec = SimpleNamespace(is_linear_attention=mixer == "M", is_moe=ffn == "E")
        attn = {"wqkv_gate": self.linear(f"{i}.gdp", True)} if mixer == "M" else {"qkv_proj": self.linear(f"{i}.mqa", True)}
        mlp = {
            "": None, "-": SimpleNamespace(w1=self.linear(f"{i}.w1", True)),
            "E": SimpleNamespace(gate=self.linear(f"{i}.gate"), routed_expert_down_proj=self.linear(f"{i}.down", True), asks_ahead=False),
        }[ffn]  # fmt: skip
        return SimpleNamespace(spec=spec, self_attn=SimpleNamespace(**attn), mlp=mlp)

    def forward(self, rows):
        self.events.clear()
        for layer in self.layers:
            for window in layer.prefetch_windows:
                self.prefetch._prefetch_all_reduce(torch.zeros(rows, 1), window)
        return self.events

    def test_each_all_reduce_reads_ahead_what_comes_next(self):
        want = []
        for i, layer in enumerate(self.layers):
            mixer = f"{i}.gdp" if layer.spec.is_linear_attention else f"{i}.mqa"
            ffn = [] if layer.mlp is None else [f"{i}.gate {i}.down" if layer.spec.is_moe else f"{i}.w1"]
            want += [mixer, *ffn]
        self.assertEqual((len(self.layers), len(want)), (52, 92))
        events = []
        for following in want[1:]:
            events += ["side waits for main", f"read {following}", "all-reduce"]
        self.assertEqual(self.forward(4), [*events, "all-reduce", "main waits for side"])
        self.assertEqual(self.forward(64), [*events, "all-reduce", "main waits for side"])  # and once more in the next step

    def test_a_paged_moe_routes_before_its_block(self):
        """Its router is read with the block's mixer, so it is read ahead with that, and not once more after it."""
        for layer in self.layers:
            if layer.spec.is_moe:
                layer.mlp.asks_ahead = True
        reads = [event.removeprefix("read ") for event in self.forward(4) if event.startswith("read ")]
        want = []
        for i, layer in enumerate(self.layers):
            mixer = f"{i}.gdp" if layer.spec.is_linear_attention else f"{i}.mqa"
            want += [f"{i}.gate {mixer}", f"{i}.down"] if layer.spec.is_moe else [mixer] if layer.mlp is None else [mixer, f"{i}.w1"]
        self.assertEqual(reads, want[1:])

    def test_a_prompt_routes_while_the_mixer_is_summed(self):
        """An MoE's router and down-projection take what the block started with, before its mixer."""
        window = self.layers[4].prefetch_windows[0]
        after = ["4.gate on main", "4.down on main"]
        for rows, cut, want in (
            (65, False, ["side waits for main", "all-reduce", "4.gate on side", "4.down on side", "main waits for side", *["kept for main"] * 2]),
            (65, True, ["all-reduce", *after]),  # the other half of the step computes meanwhile
            (64, False, ["side waits for main", "read 4.gate 4.down", "all-reduce", *after]),  # a decode step waits for memory
        ):
            with self.subTest(rows=rows, cut=cut):
                self.events.clear()
                self.cut = cut
                mixer, shortcut, down, scale = (torch.full((rows, 1), float(i)) for i in range(4))
                summed, logits, latent = self.prefetch._shortcut_all_reduce(mixer, shortcut, down, scale, window)
                self.assertEqual(self.events, want)
                self.assertTrue(summed is mixer and logits is shortcut and latent is down)
                quantized = self.layers[4].mlp.routed_expert_down_proj.took
                self.assertTrue(quantized[0] is down and quantized[1] is scale)
                self.assertEqual(quantized[2:], (torch.float32, (rows, 1), "MXFP8"))
        self.prefetch._shortcut_all_reduce(mixer, shortcut, down, None, window)
        self.assertIs(self.layers[4].mlp.routed_expert_down_proj.took, down)  # not quantized

    def test_mixer_consumes_reduction_while_shortcut_projects(self):
        p = self.prefetch
        p.FUSE_MIXER = p.OVERLAP_SHORTCUT = True
        for rows in (2, 3, 4, 5, 8, 12, 16):
            self.assertTrue(p.fuse_mixer(rows))
            x = torch.zeros(rows, 1)
            for layer in self.layers:
                if not layer.spec.is_moe:
                    continue
                self.events.clear()
                def consume(mixer):
                    p.begin_prefetch(mixer, layer.prefetch_windows[0])
                    self.events.append("wide")
                    return mixer, (x,)

                result, gate, down = p.project_beside(consume, x, layer.mlp, x, x, project_first=rows > 4)
                self.assertIs(result[0], x)
                self.assertIs(gate, x)
                self.assertIs(down, x)
                work = [layer.mlp.gate.name + " on side", layer.mlp.routed_expert_down_proj.name + " on side"]
                work.insert(2 if rows > 4 else 0, "wide")
                self.assertEqual(self.events, ["side waits for main", *work, "main waits for side",
                                               "kept for main", "kept for main"])
        self.assertFalse(p.fuse_mixer(17))
        self.cut = True
        self.assertFalse(p.fuse_mixer(3))
        self.cut = False
        self.context.cudagraph_runtime_mode = "piecewise"
        self.assertFalse(p.fuse_mixer(3))

    def test_shortcut_overlap_in_tight_graphs(self):
        self.prefetch.FUSE_ROCE = True
        window = self.layers[4].prefetch_windows[0]
        for rows in (3, 4, 5, 8, 12, 16):
            for self.cut in (True, False):
                self.events.clear()
                x = torch.zeros(rows, 1)
                self.prefetch._shortcut_all_reduce(x, x, x, None, window)
                if self.cut:
                    self.assertEqual(self.events, ["all-reduce", "4.gate on main", "4.down on main"])
                else:
                    work = ["4.gate on side", "4.down on side"]
                    work.insert(2 if rows > 4 else 0, "all-reduce")
                    self.assertEqual(self.events, ["side waits for main", *work, "main waits for side",
                                                   "kept for main", "kept for main"])

    def test_shortcut_always_joins_the_side_stream_on_failure(self):
        p = self.prefetch
        p.FUSE_ROCE = True
        window = self.layers[4].prefetch_windows[0]
        for rows in (4, 5):
            x = torch.zeros(rows, 1)
            for failed in ("project", "tensor_model_parallel_all_reduce"):
                with (self.subTest(rows=rows, failed=failed),
                      mock.patch.object(p, failed, side_effect=RuntimeError("launch failed"))):
                    self.events.clear()
                    with self.assertRaisesRegex(RuntimeError, "launch failed"):
                        p._shortcut_all_reduce(x, x, x, None, window)
                    self.assertEqual(self.events[0], "side waits for main")
                    self.assertEqual(self.events[-1], "main waits for side")
                    self.assertEqual("all-reduce" in self.events, failed == "project" and rows == 4)
                    self.assertEqual("4.down on side" in self.events, failed != "project" and rows == 5)

    def test_no_read_ahead_in_prefill_or_piecewise_graphs(self):
        self.assertEqual(self.forward(65), ["all-reduce"] * 92)
        self.context.cudagraph_runtime_mode = "piecewise"
        self.assertEqual(self.forward(4), ["all-reduce"] * 92)


if __name__ == "__main__":
    unittest.main()
