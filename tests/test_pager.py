"""The expert pager of one and two Sparks: its own thread, reads, kernels and Python, on a store of random records.

Each expert's record stands for the expert: a layer's output is the sum of checksums of what is in the slots that the
kernels are told to compute with. So an expert that is missing, late, incomplete, in the wrong slot or counted twice
makes the output wrong. What this cannot show is the order in which the GPU sees memory; ml5_pager.cu says what it relies on.
"""

import errno
import json
import mmap
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from cpu_pager import pager

from ml5_spark import experts

GIB = 2**30
# By layer, the bytes of a record's sections. A record of the second one takes three reads, and three blocks to copy.
SECTIONS = {3: [4096, 256, 8192, 512], 4: [35840, 2240, 35840, 2240], 52: [12288, 512, 12288, 512]}
_random = torch.Generator().manual_seed(7)
_factors = torch.randint(1, 1000, (80_000,), generator=_random).double()


def checksums(records: torch.Tensor) -> torch.Tensor:
    """One for each record, and a zero, which slot and expert -1 find."""
    return torch.cat((records.double() @ _factors[: records.shape[1]], torch.zeros(1, dtype=torch.float64)))


def compute(prepared, slots: torch.Tensor, output: torch.Tensor) -> None:
    """What b12x's kernels do, as far as the pager is concerned."""
    records = torch.cat([getattr(prepared, name) for name in experts.SECTIONS], 1)
    output.copy_(checksums(records)[slots.long()].sum(1, keepdim=True))


def slots_of(count: int, layer: int, storage: torch.Tensor | None = None) -> SimpleNamespace:
    sizes = [count * size for size in SECTIONS[layer]]
    storage = torch.zeros(sum(sizes), dtype=torch.uint8) if storage is None else storage[: sum(sizes)]
    return SimpleNamespace(**{name: part.view(count, -1) for name, part in zip(experts.SECTIONS, storage.split(sizes))})


def some_experts(tokens: int, among=range(experts.EXPERTS)) -> torch.Tensor:
    """Ten different experts for each token."""
    among = torch.tensor([*among], dtype=torch.int32)
    return torch.stack([among[torch.randperm(len(among), generator=_random)[:10]] for _ in range(tokens)])


class Store:
    def __init__(self, directory: Path):
        self.path, self.records, layers, offset = directory / "store.bin", {}, [], 0
        with open(self.path, "wb") as file:
            for number, sections in SECTIONS.items():
                size = -(-sum(sections) // experts.BLOCK) * experts.BLOCK
                records = torch.randint(0, 256, (experts.EXPERTS, size), dtype=torch.uint8, generator=_random)
                records.numpy().tofile(file)
                self.records[number] = records[:, : sum(sections)]
                layers.append({"layer": number, "offset": offset, "bytes": size, "sections": sections})
                offset += records.numel()
        self.path.with_suffix(".json").write_text(json.dumps({"layers": layers}))
        self.sums = {number: checksums(records) for number, records in self.records.items()}
        self.stride, self.all_records = max(e["bytes"] for e in layers), sum(e["bytes"] for e in layers)


class Pager(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.store = Store(Path(cls.directory.name))

    def open(self, slots: int = 156, buffers: int = 80) -> pager.Pager:
        store = self.store
        self.budget = (slots * store.all_records + (pager.staging_buffers(buffers) + 2 * pager.WAVE) * store.stride + 4096) / GIB
        # vLLM builds a model with the GPU as the default device. What the drive writes to must not end up there.
        with self.assertLogs("vllm.ml5_spark.pager", "INFO"), torch.device("meta"):
            p = pager.Pager(store.path, self.budget, buffers * store.stride / GIB, torch.device("cpu"))
        self.addCleanup(p.close)
        self.assertEqual((p.slots, p.buffers), (slots, pager.staging_buffers(buffers)))
        for number in SECTIONS:
            for wave in p.waves:
                wave.prepared[number] = slots_of(pager.WAVE, number, wave.storage)
            own = slots_of(p.slots, number)
            with torch.device("meta"):
                pager.Layer(p, number, own, number)
        for layer in p.layers:
            self.check_slots(layer)
        return p

    def check_slots(self, layer: pager.Layer) -> None:
        """The GPU's table and what is really in the slots agree, and every slot is in use."""
        table = layer.table.tolist()
        self.assertEqual(table[-1], -1)
        where = {expert: slot for expert, slot in enumerate(table) if slot >= 0}
        self.assertEqual(sorted(where.values()), [*range(layer.pager.slots)])
        held = torch.cat([getattr(layer.prepared, name) for name in experts.SECTIONS], 1)
        self.assertTrue(torch.equal(held[[*where.values()]], self.store.records[layer.number][[*where]]))

    def check_nothing_is_left(self, p: pager.Pager) -> None:
        self.assertTrue(all(layer.asked is None and layer.prompt is None for layer in p.layers))
        self.assertTrue(all(lane.copied is None or lane.copied.query() for lane in p.lanes))
        self.assertEqual([lane.start for lane in p.lanes], list(range(pager.STEP_BUFFERS, p.buffers, pager.WAVE)))

    def step(self, layer: pager.Layer, ids: torch.Tensor, ahead: bool = False) -> None:
        output = torch.full((len(ids), 1), torch.nan, dtype=torch.float64)
        if ahead:
            layer.ask(ids)
        layer.apply(compute, ids, output)
        self.assertTrue(torch.equal(output, self.store.sums[layer.number][ids.long()].sum(1, keepdim=True)))
        self.check_slots(layer)

    def misses(self, p: pager.Pager) -> tuple[int, int]:
        """Since the last call: experts that were not resident, and bytes read."""
        totals = pager._integers(5, pager.ctypes.c_uint64)
        pager.library().ml5_totals(p.host, totals)
        before, self.before = getattr(self, "before", (0, 0)), (totals[1] + totals[3], totals[4])
        return self.before[0] - before[0], self.before[1] - before[1]

    def absent(self, layer: pager.Layer) -> list[int]:
        return [expert for expert, slot in enumerate(layer.table[:-1].tolist()) if slot < 0]

    def test_decode_steps_compute_with_the_experts_they_need(self):
        p = self.open()
        for tokens in (1, 4, 12, 3, 12):
            for layer in p.layers:
                ids = some_experts(tokens)
                ids[-1, 3:] = ids[0, 3:]  # several tokens may need the same one
                ids[0, 0] = -1  # and a padded token none
                self.step(layer, ids, ahead=layer.number != 52)

    def test_eight_native_rows_fit_the_smaller_tp1_cache(self):
        with mock.patch.object(pager, "STEP_TOKENS", 8):
            p = self.open(slots=80)
            for layer in p.layers:
                ids = torch.tensor(self.absent(layer)[:80], dtype=torch.int32).view(8, 10)
                self.step(layer, ids)
                with self.assertRaisesRegex(ValueError, "too many expert routes"):
                    layer.ask(some_experts(9))

    def test_a_step_can_lack_ten_experts_for_each_of_twelve_tokens(self):
        p = self.open(slots=120)  # then nothing of what was resident stays
        for layer in p.layers:
            lacking = self.absent(layer)[:120]
            self.misses(p)
            self.step(layer, torch.tensor(lacking, dtype=torch.int32).view(12, 10))
            self.assertEqual(self.misses(p)[0], 120)  # of which 16 at a time fit in the buffers for steps
            self.assertFalse({*lacking} & {*self.absent(layer)})

    def test_the_experts_in_use_stay_in_memory(self):
        layer = self.open().layers[0]
        hot = [*range(300, 400)]
        for _ in range(30):
            self.step(layer, torch.cat((some_experts(6, hot), some_experts(2))))
        self.assertFalse({*hot} & {*self.absent(layer)})
        self.misses(layer.pager)
        self.step(layer, some_experts(12, hot))
        self.assertEqual(self.misses(layer.pager), (0, 0))

    def test_prompt_reads_exactly_the_routed_misses_even_after_a_dense_layer(self):
        p = self.open(buffers=150)
        for tokens in (17, 400, 400):
            for layer in p.layers:
                ids = some_experts(tokens)
                ids[::3, 0] = -1
                wanted = set(self.absent(layer)).intersection(ids.flatten().tolist())
                self.misses(p)
                layer.prefetch(ids)
                self.step(layer, ids)
                self.assertEqual(self.misses(p), (len(wanted), len(wanted) * p.entries[layer.number]["bytes"]))
        self.check_nothing_is_left(p)
        for layer in p.layers:
            self.step(layer, some_experts(12))  # the host thread and Python have kept the same books

    def test_no_blind_lookahead_and_no_io_for_padding(self):
        p = self.open()
        self.misses(p)
        self.step(p.layers[0], torch.arange(512, dtype=torch.int32).repeat(5).reshape(-1, 10))
        self.assertEqual(self.misses(p), (512 - p.slots, (512 - p.slots) * p.entries[3]["bytes"]))
        few = self.absent(p.layers[1])[-20:]
        ids = torch.tensor(few, dtype=torch.int32).flip(0).repeat(10).view(-1, 10)
        self.step(p.layers[1], ids)
        self.assertEqual(self.misses(p), (20, 20 * p.entries[4]["bytes"]))
        self.step(p.layers[2], torch.full((128, 10), -1, dtype=torch.int32))
        self.assertEqual(self.misses(p), (0, 0))
        self.check_nothing_is_left(p)

    def test_coalesces_adjacent_records_without_reading_gaps(self):
        p = self.open()
        layer = p.layers[1]  # 19 blocks, the full stride, 64 records per lane
        drive = pager.library()
        self.assertEqual(p.staging.data_ptr() % experts.BLOCK, 0)
        self.assertTrue(p.registered)
        for wanted in (list(range(220, 284)), list(range(300, 428, 2))):
            before = drive.ml5_read_calls(p.host)
            self.misses(p)
            batch = pager.Batches(p, layer.index, wanted)
            for lane, group in batch:
                self.assertEqual(list(group), wanted)
                read = p.staging.view(p.buffers, p.stride)[lane.start:lane.start + len(group)]
                self.assertTrue(torch.equal(read[:, :sum(SECTIONS[4])], self.store.records[4][wanted]))
            calls = drive.ml5_read_calls(p.host) - before
            self.assertEqual(calls, (len(wanted) * p.stride + 262143) // 262144 if wanted[1] == 221 else len(wanted))
            self.assertEqual(self.misses(p), (0, len(wanted) * p.stride))

    def test_latched_direct_io_rejection_retries_in_place(self):
        lib = pager.library()
        p = self.open()
        original = p.staging.data_ptr()
        direct = not lib.ml5_buffered(p.host)
        lib.shim_reject_direct(1)
        self.addCleanup(lib.shim_reject_direct, 0)
        for layer in p.layers:
            self.step(layer, some_experts(12, self.absent(layer)))
            if layer.index == 0:
                rejected = lib.shim_rejections()
                self.assertEqual(rejected > 0, direct)
            self.assertEqual(lib.shim_rejections(), rejected)
            self.assertTrue(lib.ml5_buffered(p.host))
        self.assertEqual(original, p.staging.data_ptr())

    def test_registration_failure_preserves_io_alignment(self):
        with mock.patch.object(pager.library(), "ml5_map", return_value=801), self.assertLogs("vllm.ml5_spark.pager", "WARNING"):
            staging, gpu, registered = pager._staging(3 * 4096, torch.device("cpu"))
        self.assertEqual((gpu, gpu % 4096, registered, staging.nbytes), (staging.data_ptr(), 0, False, 3 * 4096))

    def test_a_fully_resident_step_uses_one_moe_and_never_launches_fill(self):
        p = self.open()
        layer = p.layers[0]
        ids = torch.arange(10, dtype=torch.int32).repeat(4, 1)
        output = torch.empty(4, 1, dtype=torch.float64)
        run = mock.Mock(wraps=compute)
        with mock.patch.object(pager, "_launch", wraps=pager._launch) as launch:
            for _ in range(8):
                layer.apply(run, ids, output)
                self.assertTrue(torch.equal(output, self.store.sums[3][ids.long()].sum(1, keepdim=True)))
            self.assertEqual(run.call_count, 8)
            self.assertEqual([c.args[0] for c in launch.call_args_list], ["ml5_post"] * 8)
            self.step(layer, some_experts(4, self.absent(layer)))
            self.assertEqual(launch.call_args_list[-1].args[0], "ml5_fill")

    def test_capture_is_guarded_by_a_device_predicate_and_fallback_masks_arrivals(self):
        layer = self.open().layers[0]
        graph, ran = mock.Mock(), []
        class Graph:
            @staticmethod
            def get_currently_capturing_graph():
                return graph
        graph.begin_capture_to_if_node.side_effect = lambda t: ran.append((t.data_ptr(), t.item()))
        with (mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
              mock.patch.object(torch.cuda, "CUDAGraph", Graph)):
            self.step(layer, some_experts(3, self.absent(layer)))
            self.step(layer, some_experts(3, range(20)))
            self.assertEqual(ran, [(layer.pager.state.data_ptr() + 12, flag) for flag in (True, False)])
            self.assertEqual(graph.end_capture_to_conditional_node.call_count, 2)
            with mock.patch.object(pager, "CONDITIONAL", False):
                self.step(layer, some_experts(3, range(20)))
                self.assertTrue((layer.pager.arrived[:30] == -1).all())
                self.assertEqual(len(ran), 2)

    def test_singleton_scans_cannot_displace_hot_answers(self):
        p = self.open()
        layer, hot = p.layers[0], list(range(500, 510))
        for _ in range(25):
            self.step(layer, some_experts(2, hot))
        before = layer.table.clone()
        scan = torch.full((512, 10), -1, dtype=torch.int32)
        scan[:, 0] = torch.arange(512)
        self.step(layer, scan)
        self.assertTrue(torch.equal(before, layer.table))
        self.step(layer, some_experts(4096, range(200, 300)))
        self.assertFalse(set(hot).intersection(self.absent(layer)))

    def test_slot_minimum_and_rank_zero_scores_win_over_local_history(self):
        group = SimpleNamespace(world_size=2, ranks=[3, 7], cpu_group=object())
        source = {"3": [2.] * 512, "4": [0.] * 512}
        peer = {"3": [1.] * 512, "4": [3.] * 512}
        def minimum(limit, *, op, group):
            self.assertEqual(op, pager.dist.ReduceOp.MIN)
            limit.fill_(min(330, int(limit)))
        def broadcast(table, *, src, group):
            self.assertEqual((src, table.device.type, table.dtype), (3, "cpu", torch.float64))
            table.copy_(torch.tensor(list(source.values()), dtype=torch.float64))
        with (mock.patch.object(pager.dist, "all_reduce", side_effect=minimum) as reduce,
              mock.patch.object(pager.dist, "broadcast", side_effect=broadcast) as send):
            for limit, scores in ((330, source), (339, peer)):
                self.assertEqual(pager._agree(group, limit, [4, 3], scores), (330, source))
                self.assertIs(reduce.call_args.kwargs["group"], group.cpu_group)
                self.assertIs(send.call_args.kwargs["group"], group.cpu_group)
            self.assertEqual(pager._agree(SimpleNamespace(world_size=1), 121, [3], peer), (121, peer))
            self.assertEqual(reduce.call_count, 2)

    def test_boot_uses_both_lanes_before_waiting_and_does_not_drain_a_stream(self):
        lib, order = pager.library(), []
        submit, wait = lib.ml5_read_batch, lib.ml5_wait
        def issue(*args):
            order.append(("submit", args[-1]))
            submit(*args)
        def block(*args):
            order.append(("wait", args[-1]))
            wait(*args)
        with (mock.patch.object(lib, "ml5_read_batch", side_effect=issue),
              mock.patch.object(lib, "ml5_wait", side_effect=block),
              mock.patch.object(pager.Stream, "synchronize", side_effect=AssertionError)):
            p = self.open(buffers=183)
        self.assertEqual(p.buffers, 144)
        self.assertEqual(order[:3], [("submit", 16), ("submit", 80), ("wait", 16)])
        # Three transactions per layer. Number four must reuse the older lane.
        self.assertEqual([buffer for op, buffer in order if op == "submit"], [16, 80] * 4 + [16])
        self.assertEqual(self.misses(p), (0, p.slots * self.store.all_records))

    def test_benchmark_lengths_charge_a_repeated_sparse_prompt_only_once(self):
        p = self.open(buffers=144)
        for layer, length in zip(p.layers, (6300, 25600, 100000), strict=True):
            routes = torch.tensor(self.absent(layer)[-10:], dtype=torch.int32)
            self.misses(p)
            for first in range(0, length, 16384):
                ids = routes.expand(min(16384, length - first), 10)
                layer.prefetch(ids)
                self.step(layer, ids)
            self.assertEqual(self.misses(p), (10, p.entries[layer.number]["bytes"] * 10))

    def test_two_halves_of_a_prompt_take_turns(self):
        p = self.open(slots=470, buffers=150)  # two lanes
        for layer in p.layers:
            for _ in range(2):
                self.step(layer, some_experts(400))
        self.check_nothing_is_left(p)

    def test_the_second_half_of_a_prompt_finds_experts_that_the_first_has_read(self):
        p = self.open()
        layer, ids = p.layers[-1], some_experts(400)  # after which nothing is read ahead
        self.step(layer, ids)
        lacking = {*self.absent(layer)} & {*ids.flatten().tolist()}
        held = {expert for wave in p.waves for expert in wave.holds(layer.index)} & lacking
        self.misses(p)
        self.step(layer, ids)
        self.assertTrue(held)
        self.assertEqual(self.misses(p)[1], len(lacking - held) * p.entries[layer.number]["bytes"])

    def test_a_prompts_experts_are_resident_when_its_answer_begins(self):
        p = self.open()
        for layer in p.layers:
            often = self.absent(layer)[:60]
            self.step(layer, torch.cat((some_experts(200, often), some_experts(20))))
            self.misses(p)
            self.step(layer, some_experts(12, often))
            self.assertEqual(self.misses(p)[0], 0)

    def test_a_restart_begins_with_the_experts_that_were_used_most(self):
        p, hot = self.open(), {number: self.some_hot(number) for number in SECTIONS}
        for _ in range(3):
            for layer in p.layers:
                self.step(layer, some_experts(100, hot[layer.number]))
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(pager, "PROFILE", Path(directory, "uses.json")):
            for _ in range(3):  # starts at which nothing happens but vLLM's own long prompt of one token
                p.report()
                p = self.open()
                for layer in p.layers:
                    self.assertFalse(hot[layer.number] & {*self.absent(layer)})
                    self.step(layer, torch.arange(10, dtype=torch.int32).expand(16384, 10))

    def test_a_damaged_file_of_uses_does_not_stop_the_start(self):
        """After a power loss it can be empty."""
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(pager, "PROFILE", Path(directory, "uses.json")):
            for content in ("", '{"1": [0.5, 0'):
                pager.PROFILE.write_text(content)
                self.step(self.open().layers[0], some_experts(4))

    def test_profile_discards_malformed_scores_without_losing_valid_layers(self):
        scores = {"3": [0.125] * 512, "4": [0.] * 511, "5": [-1.] * 512, "6": [float("nan")] * 512,
                  "7": ["2"] * 512, "8": [True] * 512}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(pager, "PROFILE", Path(d, "uses.json")):
            pager.PROFILE.write_text(json.dumps(scores))
            self.assertEqual(pager._profile(), {"3": scores["3"]})

    def test_the_log_tells_answers_from_prompts(self):
        """And has a line for a minute with nothing but answers, in whose steps no Python runs."""
        with (
            tempfile.TemporaryDirectory() as directory, mock.patch.multiple(pager, PROFILE=Path(directory, "uses.json"), REPORT_S=0.05),
            self.assertLogs("vllm.ml5_spark.pager", "INFO") as logs,
        ):  # fmt: skip
            layer = self.open().layers[0]
            for kind, hits, misses in (("decode steps", 90, 30), ("prompts", 100, 100)):  # by 12 tokens, and by 20
                logs.output.clear()
                absent = self.absent(layer)
                resident = [*{*range(512)} - {*absent}]
                self.step(layer, torch.tensor(resident[:hits] + absent[:misses], dtype=torch.int32).view(-1, 10))
                until = time.monotonic() + 20
                while not any(kind in log for log in logs.output) and time.monotonic() < until:
                    time.sleep(0.01)
                share = 100 * hits // (hits + misses)
                self.assertRegex(" ".join(logs.output), rf":{share}\.0% of the experts used by {kind} were resident, \d+\.\d\d GiB/s read")
            time.sleep(0.2)
            self.assertEqual(sum("were resident" in log for log in logs.output), 1)  # none for a minute without use

    def test_drive_report_counts_only_completed_reads_since_the_previous_interval(self):
        p = self.open()
        lib = pager.library()
        mode = "buffered" if lib.ml5_buffered(p.host) else "direct"
        size = p.slots * self.store.all_records
        calls = lib.ml5_read_calls(p.host)
        with self.assertLogs("vllm.ml5_spark.pager", "INFO") as logs:
            p.report()
            p.report()
        self.assertEqual(len(logs.output), 1)
        self.assertIn(f"{size} bytes in {calls} reads, current mode {mode}", logs.output[0])

    def test_normal_worker_exit_persists_short_sessions_without_cuda_teardown(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(pager, "PROFILE", Path(directory, "uses.json")):
            p = self.open()
            self.step(p.layers[0], some_experts(1, range(10)))
            p.save_on_exit()
            self.assertEqual(pager._profile()["3"][:10], [1.] * 10)
            self.assertEqual(list(Path(directory).iterdir()), [pager.PROFILE])
            p.close()
            p.close()

    def test_a_full_disk_does_not_stop_it(self):
        p = self.open()
        self.step(p.layers[0], some_experts(4))
        with mock.patch.object(pager, "PROFILE", Path("/nowhere/uses.json")), self.assertLogs("vllm.ml5_spark.pager", "WARNING"):
            p.report()

    def some_hot(self, number: int) -> set[int]:
        return {*some_experts(16, range(200 + number, 500))[:, 0].tolist(), *range(490, 512)}

    def test_all_its_memory_is_within_the_budget(self):
        p = self.open(slots=200, buffers=100)
        slots = sum(getattr(layer.prepared, name).nbytes for layer in p.layers for name in experts.SECTIONS)
        waves = sum(wave.storage.nbytes for wave in p.waves)
        self.assertLessEqual(slots + waves + p.staging.nbytes, self.budget * GIB)
        # 120 slots are the fewest: a step can need as many at once.
        self.open(slots=120, buffers=100)
        less = self.budget - self.store.all_records / GIB
        for budget, staging in ((less, 100 * self.store.stride / GIB), (self.budget, 60 * self.store.stride / GIB)):
            with self.assertRaisesRegex(ValueError, "not enough to run at all"):
                pager.Pager(self.store.path, budget, staging, torch.device("cpu"))

    def test_an_unreadable_expert_ends_the_process(self):
        """The GPU cannot go on without it, and must not go on with something else."""
        script = f"""
import sys; sys.path.insert(0, {str(Path(__file__).parent)!r})
import torch
from cpu_pager import pager
p = pager.Pager(pager.Path(sys.argv[1]), {(156 * self.store.all_records + (80 + 2 * pager.WAVE) * self.store.stride) / GIB + 1e-5},
                {80 * self.store.stride / GIB}, torch.device("cpu"))
pager.library().ml5_add_layer(p.host, 0, 0, 4096, pager._integers(kind=pager.ctypes.c_double), pager._integers())
pager.library().ml5_read(p.host, 0, 0, 20); pager.library().ml5_wait(p.host, 20); print("one", flush=True)
pager.library().ml5_read(p.host, 0, 1, 20); pager.library().ml5_wait(p.host, 20); print("two", flush=True)
"""
        with tempfile.TemporaryDirectory() as directory:
            short = Path(directory, "store.bin")
            short.write_bytes(bytes(4096))
            short.with_suffix(".json").write_text(self.store.path.with_suffix(".json").read_text())
            done = subprocess.run([sys.executable, "-c", script, short], capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout), (-signal.SIGABRT, "one\n"))
        self.assertIn("ml5: the file ends at byte 4096 of the expert store", done.stderr)



class PreadPager(Pager):
    """Every test above again, with the pread readers that a container without io_uring gets."""

    def setUp(self):
        patch = mock.patch.dict(os.environ, {"ML5_PAGER_IO": "pread"})
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_readers_are_threads(self):
        p = self.open()
        depth, peak = io(p)
        self.assertEqual(depth, 0)
        self.assertLessEqual(peak, pager.READERS)
        self.assertIn("16 pread readers (by request)", pager.engine(p.host))


def io(p: pager.Pager) -> tuple[int, int]:
    peak = pager.ctypes.c_uint32()
    return pager.library().ml5_io(p.host, pager.ctypes.byref(peak)), peak.value


class ReadEngines(unittest.TestCase):
    """io_uring where the kernel and seccomp allow it, pread readers where not, and the same bytes either way."""

    setUpClass = Pager.__dict__["setUpClass"]
    open, step, check_slots, absent = Pager.open, Pager.step, Pager.check_slots, Pager.absent

    def environment(self, **values: str) -> None:
        patch = mock.patch.dict(os.environ, values)
        patch.start()
        self.addCleanup(patch.stop)

    def test_io_uring_keeps_more_reads_in_flight_than_the_pread_readers(self):
        self.environment(ML5_PAGER_IO="uring", ML5_PAGER_QD="", ML5_PAGER_RINGS="")  # the defaults, whatever the shell says
        p = self.open()
        depth, _ = io(p)
        self.assertEqual(depth, 2 * 64)
        layer = p.layers[1]
        wanted = list(range(300, 428, 2))  # 64 separate records, one read each
        before = pager.library().ml5_read_calls(p.host)
        for lane, group in pager.Batches(p, layer.index, wanted):
            read = p.staging.view(p.buffers, p.stride)[lane.start:lane.start + len(group)]
            self.assertTrue(torch.equal(read[:, :sum(SECTIONS[4])], self.store.records[4][list(group)]))
        self.assertEqual(pager.library().ml5_read_calls(p.host) - before, len(wanted))
        self.assertGreater(io(p)[1], pager.READERS)
        for layer in p.layers:
            self.step(layer, some_experts(12, self.absent(layer)))
        self.assertRegex(pager.engine(p.host), r"^io_uring, 128 reads in flight at most, \d+ so far$")

    def test_the_queue_depth_and_the_rings_can_be_set(self):
        self.environment(ML5_PAGER_IO="uring", ML5_PAGER_QD="8", ML5_PAGER_RINGS="3")
        p = self.open()
        self.assertEqual(io(p)[0], 3 * 8)
        for layer in p.layers:
            self.step(layer, some_experts(12, self.absent(layer)))
        self.assertLessEqual(io(p)[1], 3 * 8)

    def test_a_refused_io_uring_falls_back_to_the_pread_readers(self):
        for refusal in (errno.EPERM, errno.ENOSYS):  # Docker's default seccomp profile, a kernel before 5.1
            with self.subTest(refusal=refusal):
                self.environment(ML5_PAGER_IO="auto", ML5_SHIM_URING_ERRNO=str(refusal))
                p = self.open()
                self.assertEqual(io(p)[0], -refusal)
                for layer in p.layers:
                    self.step(layer, some_experts(12, self.absent(layer)))
                self.assertLessEqual(io(p)[1], pager.READERS)
                self.assertIn(f"pread readers (io_uring unavailable: {os.strerror(refusal)})", pager.engine(p.host))

    def test_strict_io_uring_and_bad_settings_refuse_to_start(self):
        store = self.store
        budget = (156 * store.all_records + (pager.staging_buffers(80) + 2 * pager.WAVE) * store.stride + 4096) / GIB
        for values, expected in (({"ML5_PAGER_IO": "uring", "ML5_SHIM_URING_ERRNO": str(errno.EPERM)}, errno.EPERM),
                                 ({"ML5_PAGER_IO": "io_uring"}, errno.EINVAL), ({"ML5_PAGER_QD": "0"}, errno.EINVAL),
                                 ({"ML5_PAGER_RINGS": "9"}, errno.EINVAL), ({"ML5_PAGER_QD": "8x"}, errno.EINVAL)):
            with self.subTest(values=values), mock.patch.dict(os.environ, values), torch.device("meta"):
                with self.assertRaises(OSError) as raised:
                    pager.Pager(store.path, budget, 80 * store.stride / GIB, torch.device("cpu"))
                self.assertEqual(raised.exception.errno, expected)

    def test_a_refused_direct_read_latches_buffered_reads_in_the_rings(self):
        self.environment(ML5_PAGER_IO="uring")
        lib = pager.library()
        p = self.open()
        lib.shim_reject_direct(1)
        self.addCleanup(lib.shim_reject_direct, 0)
        direct = not lib.ml5_buffered(p.host)
        for layer in p.layers:
            self.step(layer, some_experts(12, self.absent(layer)))
        self.assertEqual(lib.shim_rejections() > 0, direct)
        self.assertTrue(lib.ml5_buffered(p.host))

    def test_a_build_without_io_uring_reads_with_threads(self):
        """Headers older than Linux 5.6, or ML5_NO_URING: the same library with pread readers only, and ENOSYS as the reason."""
        import cpu_pager

        script = f"""
import ctypes, sys; sys.path.insert(0, {str(Path(__file__).parent)!r})
import torch
from cpu_pager import pager
p = pager.Pager(pager.Path(sys.argv[1]), {(156 * self.store.all_records + (80 + 2 * pager.WAVE) * self.store.stride) / GIB + 1e-5},
                {80 * self.store.stride / GIB}, torch.device("cpu"))
peak = ctypes.c_uint32()
print(pager.library().ml5_io(p.host, ctypes.byref(peak)), peak.value <= pager.READERS, flush=True)
pager.library().ml5_add_layer(p.host, 0, 0, 4096, pager._integers(kind=pager.ctypes.c_double), pager._integers())
pager.library().ml5_read(p.host, 0, 1, 20); pager.library().ml5_wait(p.host, 20)
print(bytes(p.staging[20 * p.stride:20 * p.stride + 4096].numpy()) == open(sys.argv[1], "rb").read(8192)[4096:], flush=True)
"""
        with tempfile.TemporaryDirectory() as directory:
            library = cpu_pager._compile(directory, "-DML5_NO_URING")
            for io in ("auto", "uring"):
                with self.subTest(io=io):
                    done = subprocess.run([sys.executable, "-c", script, self.store.path], capture_output=True, text=True,
                                          env=os.environ | {"ML5_PAGER_LIB": library, "ML5_PAGER_IO": io})
                    if io == "auto":
                        self.assertEqual((done.returncode, done.stdout), (0, f"{-errno.ENOSYS} True\nTrue\n"), done.stderr)
                    else:
                        self.assertNotEqual(done.returncode, 0)
                        self.assertIn("Function not implemented", done.stderr)

    def test_huge_pages_for_the_staging_are_only_a_hint(self):
        memory = mmap.mmap(-1, 4 * 2**20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        self.addCleanup(memory.close)
        self.assertEqual(pager._huge(memory), hasattr(mmap, "MADV_HUGEPAGE"))
        refusing = mock.Mock(**{"madvise.side_effect": OSError(errno.EINVAL, "no transparent huge pages")})
        self.assertEqual(pager._huge(refusing), False)
        refusing.madvise.assert_called_once_with(mmap.MADV_HUGEPAGE)
        staging, _, _ = pager._staging(3 * 4096, torch.device("cpu"))
        self.assertEqual(staging.data_ptr() % 4096, 0)


if __name__ == "__main__":
    unittest.main()
