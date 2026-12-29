"""Every rank fills its models from the checkpoint's files with many threads, and reads no more of them than it has to."""

import copy
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import unittest
import weakref
import zlib
from pathlib import Path
from unittest import mock

import spark
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from vllm.config import set_current_vllm_config
from vllm.model_executor.model_loader import get_model_loader

from ml5_spark import experts, pager, snapshot

PARAMS = copy.deepcopy(spark.PARAMS) | {"dim": 64, "n_layers": 6, "hybrid_layer_pattern": "M-*EME"}
PARAMS["dsa"] |= {"sharing": "off,off,full,off,off,off"}
PARAMS["moe"] |= {"expert_latent_dim": 64, "expert_hidden_dim": 1280}  # three ranks hold 512 neurons each, the last one 256 real ones
PARAMS["vision_encoder"] |= {"num_hidden_layers": 2, "hidden_size": 128}
CHECKPOINT = spark.checkpoint(PARAMS)
DTYPES = {"U8": torch.uint8, "BF16": torch.bfloat16, "F32": torch.float32}
BY_ROWS = re.compile(r"(tok_embeddings|output|layers\.\d+\.(attention\.(wq|wk|wv|wo_gate)|(ffn\.ffn|shared_experts)\.w1))\.weight")
# Of a matrix with so many rows, those of a rank of three: 7 of 20 heads or 11 of 32, or its blocks of 128 neurons or words.
THIRDS = {5120: 1792, 15360: 5376, 7680: 2688, 2560: 896, 8192: 2816, 22528: 7552, 1280: 512, 262144: 87424}
AGREE = snapshot.agree


def tensor(name: str) -> torch.Tensor:
    dtype, shape = CHECKPOINT[name]
    random = torch.Generator().manual_seed(zlib.crc32(name.encode()))
    values = torch.randint(0, 256, shape, dtype=torch.uint8, generator=random)
    return values if dtype == "U8" else (values.to(DTYPES[dtype]) - 128) / 64


def to_read(count: int, rank: int, together: bool) -> int:
    """The bytes of the files that a rank cannot do without."""
    total = 0
    for name, (dtype, shape) in CHECKPOINT.items():
        rows, *row = shape or (1,)
        if ".experts." in name and ".w1." in name:  # its neurons
            rows = (512, 512, 256)[rank] if count == 3 else 320
        elif ".experts." in name and ".w2." in name and together:  # its share, for the columns that it needs of the others'
            rows = rows * (rank + 1) // count - rows * rank // count
        elif BY_ROWS.fullmatch(name) and rows > 256:  # not a block's only key and value head, which every rank has
            share = THIRDS[rows] if count == 3 else rows // 4
            repeated = count * share - rows if rank == count - 1 and re.search(r"\.(wq|wk|wo_gate)\.", name) else 0  # the first head
            rows = min(share, rows - rank * share) + repeated
        total += rows * math.prod(row) * DTYPES[dtype].itemsize
    return total


def one_rank(rank: int, directory: str, meeting: str) -> None:
    """A rank as a process of its own, in a real group of three and then of four. First all have the switch on, then all but one."""
    dist.init_process_group("gloo", init_method=f"file://{meeting}", rank=rank, world_size=4)
    case = Loading()
    case.checkpoint = Path(directory)
    case.setUp()
    with mock.patch.object(snapshot, "agree", AGREE):
        for count, together in ((3, True), (3, False), (4, True), (4, False)):
            group = dist.new_group(range(count), backend="gloo")
            os.environ["ML5_LOAD_EXCHANGE"] = "1" if together or rank != 1 else "0"
            if rank < count:
                case.check(count, rank, group, together)
    dist.destroy_process_group()


class Loading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.checkpoint = Path(directory.name)
        (cls.checkpoint / "params.json").write_text(json.dumps(PARAMS))
        for part in range(3):
            save_file({name: tensor(name) for name in [*CHECKPOINT][part::3]}, cls.checkpoint / f"consolidated-{part}.safetensors")

    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ, ML5_SNAPSHOT_DIR="/none"))
        self.enterContext(mock.patch.object(snapshot, "complete", lambda paths, group: False))
        self.enterContext(mock.patch.object(snapshot, "agree", lambda key, group: False))  # as `complete`: no other rank is there
        snapshot.register()

    def models(self, count: int, rank: int, load) -> dict[str, torch.Tensor]:
        """The weights of the target and the draft model of one rank, each filled by `load(model, its configuration)`."""
        weights = {}
        for draft in (False, True):
            model = spark.build(self.config, self.group, rank, device="cpu", draft=draft)
            for weight in model.parameters():
                weight.data.zero_()
            with set_current_vllm_config(self.config):
                load(model, self.config.speculative_config.draft_model_config if draft else self.config.model_config)
            weights |= {f"draft {name}" if draft else name: weight.data for name, weight in model.named_parameters()}
        return weights

    def check(self, count: int, rank: int, cpu_group=None, together: bool = False) -> None:
        """A rank's weights are those of the whole tensors, and it reads no byte that it can do without."""
        self.group = spark.Group(count)
        self.group.cpu_group = cpu_group
        self.config = spark.engine_config(PARAMS, count, self.checkpoint, enforce_eager=True, mm_encoder_attn_backend="TORCH_SDPA")
        expected = self.models(count, rank, lambda model, _: model.load_weights((name, tensor(name)) for name in CHECKPOINT))
        read, threads, empty = [], set(), torch.empty

        def preadv(fd, buffers, offset, real=os.preadv):
            threads.add(threading.get_ident())
            read.append(real(fd, buffers, offset))
            return read[-1]

        garbage = lambda *shape, **kw: empty(*shape, **kw).fill_(7)  # noqa: E731  # what is not read must not be used
        loader = get_model_loader(self.config.load_config)
        with mock.patch.object(os, "preadv", preadv), mock.patch.object(experts.torch, "empty", garbage):
            got = self.models(count, rank, loader.load_weights)
        self.assertEqual(got.keys(), expected.keys())
        for name, weight in expected.items():
            self.assertTrue(torch.equal(got[name], weight), (count, rank, name))
        self.assertEqual(sum(read), to_read(count, rank, together))
        self.assertGreater(len(threads), 4)

    def test_each_rank_gets_its_weights(self):
        """And of an expert's first matrix it reads its own neurons only. The second one has them as columns. Of the trunk's
        matrices and the vocabulary it reads its own rows."""
        for count in (3, 4):
            for rank in range(count):
                self.check(count, rank)

    def test_ranks_swap_the_columns_of_the_second_matrices(self):
        """Over real gloo, between processes: each reads its share of the rows. With the switch off on one, all read all of them."""
        with (tempfile.TemporaryDirectory() as meeting,
              mock.patch.dict(os.environ, GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo")):
            torch.multiprocessing.spawn(one_rank, (str(self.checkpoint), f"{meeting}/store"), 4)

    def swap(self, checkpoint: experts.Checkpoint, count: int) -> experts.Swap:
        """Of the first rank, whose others are not there."""
        edges = {3: (0, 512, 1024, 1280), 4: (0, 320, 640, 960, 1280)}[count]

        def columns(name: str) -> list[slice] | None:
            width = checkpoint.places[name][2][-1]
            return [slice(a * width // 1280, b * width // 1280) for a, b in zip(edges, edges[1:])] if ".w2." in name else None

        return experts.Swap(None, 0, count, columns)

    def test_what_waits_is_bounded_when_ranks_swap(self):
        """All the memory counts: what is read, what is sent, what arrives, and the matrices that are made of it."""
        self.enterContext(mock.patch.object(dist, "all_reduce"))
        checkpoint, limit, lock, live, most = experts.Checkpoint(str(self.checkpoint)), 1 << 20, threading.RLock(), 0, 0

        class Memory(bytearray):
            """One that can be watched."""

        def take(size: int) -> None:
            nonlocal live, most
            with lock:
                live += size
                most = max(most, live)

        def empty(shape, dtype, device="cpu"):
            size = math.prod([shape] if isinstance(shape, int) else shape) * dtype.itemsize
            memory = Memory(size)
            weakref.finalize(memory, take, -size)
            take(size)
            return torch.frombuffer(memory, dtype=dtype).view(shape)

        for count in (3, 4):
            most, seen = 0, []
            with (
                mock.patch.multiple(experts, AHEAD=limit, SWAP=limit // 4),
                mock.patch.object(experts.torch, "empty", empty),
                mock.patch.object(experts.dist, "all_to_all_single", lambda got, *rest, group: got.zero_()),
            ):
                for name, weight in checkpoint.weights(lambda name: ".experts." in name, lambda name: slice(None), self.swap(checkpoint, count)):
                    self.assertEqual(list(weight.shape), checkpoint.places[name][2])
                    seen.append(name)
                    del weight
                    if len(seen) < 200:
                        time.sleep(0.001)  # the threads get as far ahead as they may
            self.assertEqual(sorted(seen), sorted(name for name in CHECKPOINT if ".experts." in name))
            self.assertGreater(most, limit // 2)
            self.assertLessEqual(most, limit)
            self.assertEqual(live, 0)

    def test_a_swap_that_fails_stops_the_rank(self):
        """And it takes part in no other: that would give the others the wrong matrices."""
        self.enterContext(mock.patch.object(dist, "all_reduce"))
        checkpoint, calls = experts.Checkpoint(str(self.checkpoint)), []

        def cut(got, *rest, group):
            calls.append(len(got))
            if len(calls) == 2:
                raise RuntimeError("Connection closed by peer")

        def load():
            return list(checkpoint.weights(lambda name: ".experts." in name, lambda name: slice(None), self.swap(checkpoint, 4)))

        with mock.patch.object(experts, "SWAP", 1 << 18), mock.patch.object(experts.dist, "all_to_all_single", cut):
            with self.assertRaisesRegex(RuntimeError, "ML5_LOAD_EXCHANGE=0") as raised:
                load()
            self.assertIn("closed by peer", str(raised.exception.__cause__))
            self.assertEqual(len(calls), 2)
            calls.clear()
            with mock.patch.object(experts.Checkpoint, "_fill", side_effect=EOFError("cut off")), self.assertRaises(EOFError):
                load()
            with mock.patch.object(dist, "all_reduce", lambda flag, **kw: flag.fill_(1)), self.assertRaisesRegex(RuntimeError, "another rank"):
                load()
            self.assertEqual(calls, [])

    def test_oversize_vocab_reads_only_this_shard_in_parallel(self):
        cp = experts.Checkpoint(str(self.checkpoint))
        names = {"output.weight", "tok_embeddings.weight"}
        last = slice(2 * 87424, 262144)
        with (mock.patch.object(experts, "AHEAD", 1 << 20),
              mock.patch.object(cp, "_fill", wraps=cp._fill) as read):
            loaded = dict(cp.weights(names.__contains__, lambda _: last, self.swap(cp, 3)))
            self.assertEqual(read.call_count, len(names) * experts.THREADS)
            for name in names:
                self.assertTrue(torch.equal(loaded[name][last], tensor(name)[last]))
                spans = sorted((offset, part.nbytes) for (part, key, offset), _ in read.call_args_list if key == name)
                cursor = last.start * 64 * 2
                for off, size in spans:
                    self.assertEqual(off, cursor)
                    cursor += size
                self.assertEqual(cursor, last.stop * 64 * 2)
            read.side_effect = EOFError("short shard")
            with self.assertRaisesRegex(EOFError, "short shard"):
                list(cp.weights(names.__contains__, lambda _: last, self.swap(cp, 3)))

    def test_paged_vocabulary_stripes_evict_only_consumed_pages_and_trim(self):
        cp = experts.Checkpoint(str(self.checkpoint), paged=True)
        self.addCleanup(cp.close)
        name = "output.weight"
        fd, first, *_ = cp.places[name]
        with (mock.patch.object(experts, "PAGED_AHEAD", 1 << 20), mock.patch.object(experts, "trim") as trim,
              mock.patch.object(os, "posix_fadvise", create=True) as evict,
              mock.patch.object(os, "POSIX_FADV_DONTNEED", 4, create=True)):
            loaded = dict(cp.weights(lambda n: n == name, lambda _: slice(None)))
        self.assertTrue(torch.equal(loaded[name], tensor(name)))
        self.assertEqual(trim.call_count, 2)
        self.assertEqual(evict.call_count, experts.THREADS)
        for file, start, size, mode in sorted(call.args for call in evict.call_args_list):
            self.assertEqual((file, start, mode), (fd, first, 4))
            first += size
        self.assertEqual(first, cp.places[name][1] + cp.nbytes(name))

    def test_the_log_says_how_long_it_took(self):
        """Not how long the machine has been on: vLLM starts its clock in the iterator that we replace."""
        self.group = spark.Group(4)
        self.config = spark.engine_config(PARAMS, 4, self.checkpoint, enforce_eager=True, mm_encoder_attn_backend="TORCH_SDPA")
        began = time.perf_counter()
        with self.assertLogs("vllm.model_executor.model_loader.default_loader", "INFO") as logs:
            self.models(4, 0, get_model_loader(self.config.load_config).load_weights)
        took = [float(seconds) for seconds in re.findall(r"Loading weights took ([\d.]+) seconds", "\n".join(logs.output))]
        self.assertEqual(len(took), 2)  # the model and its drafter
        self.assertLessEqual(sum(took), time.perf_counter() - began)

    def test_what_waits_for_vllm_is_bounded(self):
        checkpoint, waiting, most = experts.Checkpoint(str(self.checkpoint)), 0, 0
        limit, lock, read = 1 << 20, threading.Lock(), experts.Checkpoint.read

        def reading(self, name, rows):
            nonlocal waiting, most
            weight = read(self, name, rows)
            with lock:
                waiting += weight.nbytes
                most = max(most, waiting)
            return weight

        with mock.patch.object(experts, "AHEAD", limit), mock.patch.object(experts.Checkpoint, "read", reading):
            for name, weight in checkpoint.weights(lambda name: ".experts." in name, lambda name: slice(None)):
                self.assertTrue(torch.equal(weight, tensor(name)))
                with lock:
                    waiting -= weight.nbytes
        self.assertGreater(most, limit // 2)
        self.assertLessEqual(most, limit)

    def test_with_experts_on_a_drive_only_the_rest_is_read(self):
        checkpoint = experts.Checkpoint(str(self.checkpoint))
        self.group, names = spark.Group(1), []
        self.config = spark.engine_config(PARAMS, 1, self.checkpoint, enforce_eager=True, mm_encoder_attn_backend="TORCH_SDPA")
        read = experts.Checkpoint.read
        with (
            mock.patch.object(experts.Checkpoint, "read", lambda self, name, rows: names.append(name) or read(self, name, rows)),
            mock.patch.object(pager, "pager", lambda: True),
        ):
            snapshot.register()
            loader = get_model_loader(self.config.load_config)
            source = mock.Mock(model_or_path=str(self.checkpoint))
            loader.draft = False
            got = dict(loader._get_weights_iterator(source))
        self.assertEqual(sorted(got), sorted(names))
        self.assertEqual(set(got), {name for name in checkpoint.places if ".experts." not in name and not name.startswith("mtp_")})


if __name__ == "__main__":
    unittest.main()
