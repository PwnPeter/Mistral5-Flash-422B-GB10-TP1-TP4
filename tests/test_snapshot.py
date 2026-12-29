"""Rank snapshots: written by four gloo processes, read back bit for bit, refused when wrong."""

import errno
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ml5_spark import experts, snapshot  # noqa: E402

CHUNK = 4096  # small, so that tensors span chunks and chunks end mid-tensor


def rank_tensors(rank: int) -> dict[str, torch.Tensor]:
    """The dtypes of the real model: MXFP8, MXFP4 pairs, scales, BF16, FP32; a scalar and an empty one."""
    g = torch.Generator().manual_seed(rank)
    raw = lambda *shape: torch.randint(0, 256, shape, dtype=torch.uint8, generator=g)  # noqa: E731
    return {
        "wqkv_gate.weight": raw(33, 417).view(torch.float8_e4m3fn),
        "wqkv_gate.weight_scale": raw(33, 13),
        "experts.w1": raw(3, 5000 + rank),
        "o_norm.weight": torch.randn(701, generator=g).to(torch.bfloat16),
        "read_logit": torch.randn(3, generator=g),
        "steps": torch.tensor(7 + rank),
        "empty": torch.empty(0, 5),
    }


def worker(rank: int, port: int, directory: str) -> None:
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=4)
    snapshot.CHUNK_BYTES = CHUNK
    paths = [Path(directory, f"model-{r}of4.bin") for r in range(4)]
    interrupted = [Path(directory, f"interrupted-{r}of4.bin") for r in range(4)]
    if rank < 2:  # as if rank 0 had stopped after writing the first two
        interrupted[rank].with_suffix(".json").write_text("{}")
    dist.barrier()
    found = [snapshot.complete(p, dist.group.WORLD) for p in (paths, interrupted)]
    snapshot.create(rank_tensors(rank), paths, dist.group.WORLD)
    late = [Path(directory, "late", p.name) for p in paths] if rank == 3 else paths  # its NFS client does not see them yet
    found += [snapshot.complete(p, dist.group.WORLD) for p in (paths, late)]
    Path(directory, f"found-{rank}.txt").write_text(json.dumps(found))
    dist.destroy_process_group()


class SnapshotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        # By default gloo listens on whatever address the host name resolves to, which may be unreachable.
        env = {**os.environ, "GLOO_SOCKET_IFNAME": "lo0" if sys.platform == "darwin" else "lo"}
        ranks = [
            subprocess.Popen([sys.executable, __file__, "worker", str(r), str(port), cls.tmp.name], env=env)
            for r in range(4)
        ]
        codes = [p.wait(timeout=60) for p in ranks]
        assert codes == [0] * 4, codes
        snapshot.CHUNK_BYTES = CHUNK

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def blank(self, rank: int) -> dict[str, torch.Tensor]:
        return {n: torch.zeros_like(t) for n, t in rank_tensors(rank).items()}

    def path(self, rank: int) -> Path:
        return Path(self.tmp.name, f"model-{rank}of4.bin")

    def test_every_rank_reads_back_its_own_bits(self):
        for rank in range(4):
            got = self.blank(rank)
            read = snapshot.restore(got, self.path(rank))
            self.assertEqual(read, self.path(rank).stat().st_size)
            for name, want in rank_tensors(rank).items():
                self.assertEqual(got[name].dtype, want.dtype)
                self.assertTrue(torch.equal(snapshot._as_bytes(got[name]), snapshot._as_bytes(want)), (rank, name))

    def test_delayed_copies_finish_before_a_slot_is_refilled_or_released(self):
        # Simulate asynchronous H2D. Bytes move only when the reader or the
        # final drain waits on the event, so aliasing a slot corrupts the result.
        output = self.blank(0)
        pending = []
        addresses = set()
        events = []

        class Copy:
            is_cuda, device = True, "cuda"

            def __init__(self, to):
                self.to, self.numel = to, to.numel

            def copy_(self, source, non_blocking):
                assert non_blocking
                addresses.add(source.data_ptr())
                pending.append((self.to, source))

        class Event:
            def __init__(self):
                self.to, self.source = pending.pop()
                self.done = False
                events.append(self)

            def synchronize(self):
                assert not self.done
                self.to.copy_(self.source)
                self.done = True

        chunks = [Copy(t) for t in snapshot._chunks(output)]
        with (mock.patch.object(snapshot, "THREADS", 2),
              mock.patch.object(snapshot, "_chunks", return_value=chunks),
              mock.patch.object(torch.cuda, "current_stream") as stream):
            stream.return_value.record_event.side_effect = Event
            snapshot.restore(output, self.path(0))
        self.assertEqual(len(addresses), 2)
        self.assertEqual(len(events), len(chunks))
        self.assertGreater(len(events), 4)
        self.assertTrue(all(event.done for event in events))
        for name, want in rank_tensors(0).items():
            self.assertTrue(torch.equal(snapshot._as_bytes(output[name]), snapshot._as_bytes(want)), name)

    def test_ranks_agree_on_what_exists(self):
        """Nothing yet; two of four files after an interruption; all four; and all four, but not for rank 3."""
        found = [json.loads(Path(self.tmp.name, f"found-{r}.txt").read_text()) for r in range(4)]
        self.assertEqual(found, [[False, False, True, False]] * 4)

    def test_another_ranks_file_is_refused(self):
        with self.assertRaisesRegex(ValueError, "experts.w1"):
            snapshot.restore(self.blank(1), self.path(0))

    def test_changed_dtype_is_refused(self):
        got = self.blank(2)
        got["o_norm.weight"] = got["o_norm.weight"].half()
        with self.assertRaisesRegex(ValueError, "o_norm.weight"):
            snapshot.restore(got, self.path(2))

    def test_one_flipped_bit_is_caught(self):
        copy = Path(self.tmp.name, "damaged.bin")
        data = bytearray(self.path(3).read_bytes())
        data[len(data) // 2] ^= 1
        copy.write_bytes(data)
        copy.with_suffix(".json").write_text(self.path(3).with_suffix(".json").read_text())
        with self.assertRaisesRegex(ValueError, "corrupt"):
            snapshot.restore(self.blank(3), copy)

    def test_truncated_file_is_caught(self):
        copy = Path(self.tmp.name, "short.bin")
        copy.write_bytes(self.path(3).read_bytes()[:-100])
        copy.with_suffix(".json").write_text(self.path(3).with_suffix(".json").read_text())
        with self.assertRaises(EOFError):
            snapshot.restore(self.blank(3), copy)

    def test_manifest_covers_the_file(self):
        manifest = json.loads(self.path(0).with_suffix(".json").read_text())
        last = manifest["tensors"][-1]
        self.assertEqual(last["offset"] + last["bytes"], self.path(0).stat().st_size)
        self.assertFalse(list(Path(self.tmp.name).glob("*.partial")))

    def test_a_manifest_is_whole_or_absent(self):
        """The drive fills up while it is written, after the tensors. Half of one would stop every start from then on."""
        path, written = Path(self.tmp.name, "full", "alone.bin"), []

        def fsync(file):
            written.append(file)
            if len(written) == 2:
                raise OSError(errno.ENOSPC, "No space left on device")

        alone = {"get_rank": lambda group: 0, "get_global_rank": lambda group, rank: 0, "barrier": lambda group: None}
        alone["all_gather_object"] = lambda every, mine, group: every.__setitem__(0, mine)
        with mock.patch.multiple(snapshot.dist, **alone), mock.patch.object(os, "fsync", fsync), self.assertRaises(OSError):
            snapshot.create(rank_tensors(0), [path], None)
        self.assertFalse(path.with_suffix(".json").exists())

    def test_files_leave_the_page_cache(self):
        """Every file again and again while the block runs, and once more at its end."""
        calls = []
        fake = {
            "posix_fadvise": lambda fd, start, length, advice: calls.append((os.fstat(fd).st_ino, start, length, advice)),
            "POSIX_FADV_DONTNEED": 4,
        }
        files = [self.path(0), self.path(1)]
        with mock.patch.multiple(os, create=True, **fake), mock.patch.object(snapshot, "EVICT_S", 0.01):
            with snapshot.uncached(files):
                deadline = time.monotonic() + 10
                while len(calls) < 6 and time.monotonic() < deadline:
                    time.sleep(0.01)
                during = len(calls)
            self.assertGreaterEqual(during, 6)
            self.assertGreaterEqual(len(calls), during + 2)
        self.assertEqual({*calls}, {(f.stat().st_ino, 0, 0, 4) for f in files})

    def test_paged_loads_trim_the_heap_while_they_run(self):
        """TP1 and TP2: malloc_trim(0) beside every eviction, so the low-water mark of free memory stays higher."""
        trims = []
        files = [self.path(0)]
        with mock.patch.object(snapshot, "EVICT_S", 0.01):
            with snapshot.uncached(files, lambda: trims.append(time.monotonic())):
                deadline = time.monotonic() + 10
                while len(trims) < 3 and time.monotonic() < deadline:
                    time.sleep(0.01)
                during = len(trims)
            self.assertGreaterEqual(during, 3)
            self.assertGreaterEqual(len(trims), during + 1)  # once more at the end
            with snapshot.uncached(files):  # four and three Sparks: no release, as before
                pass

    def test_fingerprint_follows_weights_not_tuning(self):
        with tempfile.TemporaryDirectory() as model:
            Path(model, "consolidated-00001.safetensors").write_bytes(b"x" * 10)
            base = snapshot.fingerprint(model, 4)
            os.environ["VLLM_ML5_L2_PREFETCH_MB"] = "12"
            self.addCleanup(os.environ.pop, "VLLM_ML5_L2_PREFETCH_MB", None)
            self.assertEqual(snapshot.fingerprint(model, 4), base)
            os.environ["VLLM_ML5_TRUNK"] = "mxfp8"
            self.addCleanup(os.environ.pop, "VLLM_ML5_TRUNK", None)
            self.assertNotEqual(snapshot.fingerprint(model, 4), base)
            del os.environ["VLLM_ML5_TRUNK"]
            with mock.patch.dict(os.environ, ML5_EXPERT_STORE="/packs"):  # then the experts are not in it
                self.assertNotEqual(snapshot.fingerprint(model, 4), base)
            self.assertEqual(snapshot.fingerprint(model, 4), base)
            for key in ("VLLM_ML5_LATENT_UP", "VLLM_ML5_LATENT_DOWN"):
                with mock.patch.dict(os.environ, {key: "mxfp8"}):
                    self.assertNotEqual(snapshot.fingerprint(model, 4), base)
            packs = experts.key(model)
            with mock.patch.object(Path, "read_bytes", lambda path: b"code that packs the experts otherwise"):
                self.assertNotEqual(snapshot.fingerprint(model, 4), base)
                self.assertEqual(experts.key(model), packs)  # Only the layout version invalidates a pack.
            with mock.patch.object(experts, "PACK_FORMAT_VERSION", "next-layout"):
                self.assertNotEqual(experts.key(model), packs)
                self.assertEqual(snapshot.fingerprint(model, 4), base)
            self.assertNotEqual(snapshot.fingerprint(model, 2), base)
            Path(model, "consolidated-00002.safetensors").write_bytes(b"y")
            self.assertNotEqual(experts.key(model), packs)
            self.assertNotEqual(snapshot.fingerprint(model, 4), base)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        unittest.main()
