"""The experts on the drive: which layers have any, by the names in Mistral's own files, and the room they take."""

import errno
import gzip
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests/fixtures"
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/sparknet")]
from ml5_spark import experts, launch  # noqa: E402

PARAMS = json.loads((FIXTURES / "params.json").read_text())


class Experts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Mistral's 13 files with their real headers. Where the weights would be, they have holes, which take no disk."""
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.model = Path(directory.name)
        shutil.copy(FIXTURES / "params.json", cls.model)
        for name, header in json.loads(gzip.decompress((FIXTURES / "flash-headers.json.gz").read_bytes())).items():
            text = json.dumps(header).encode()
            header.pop("__metadata__", None)
            with open(cls.model / name, "wb") as file:
                file.write(len(text).to_bytes(8, "little") + text)
                file.truncate(file.tell() + max(entry["data_offsets"][1] for entry in header.values()))
        cls.checkpoint = experts.Checkpoint(str(cls.model))
        cls.addClassCleanup(cls.checkpoint.close)
        cls.layers = experts.moe_layers(cls.checkpoint.places, PARAMS["hybrid_layer_pattern"])

    def test_every_expert_of_the_checkpoint_is_found_and_no_other_is_looked_for(self):
        """The first start of wave 1 stopped at `layers.6.experts.0.w1.weight`, which Mistral's files do not have."""
        wanted = {f"{prefix}experts.{e}.{part}" for _, prefix in self.layers for e in range(experts.EXPERTS) for part in experts.PARTS}
        self.assertEqual(wanted, {name for name in self.checkpoint.places if ".experts." in name})
        self.assertEqual([prefix for _, prefix in self.layers][:4], ["layers.5.", "layers.7.", "layers.9.", "layers.12."])
        self.assertEqual(self.layers[-1], (52, "mtp_layers.0."))
        self.assertEqual(len({number for number, _ in self.layers}), 37)

    def test_a_tensor_is_read_from_its_place(self):
        name = "layers.5.experts.0.w1.weight_scale"
        fd, offset, shape, _ = self.checkpoint.places[name]
        self.assertEqual(shape, [7168, 48])
        path = next(p for p in self.model.glob("*.safetensors") if p.stat().st_ino == experts.os.fstat(fd).st_ino)
        with open(path, "r+b") as file:
            file.seek(offset - 1)
            file.write(b"\xff" + bytes(range(48)) * 7168 + b"\xff")
        self.assertTrue((self.checkpoint.read(name) == experts.torch.arange(48)).all())

    def test_packs_need_room_on_the_disk(self):
        """And are as large as the launcher says. Nothing is written if they do not fit."""
        packs = self.model / "packs"
        for tp in (1, 2):
            planned = tp * launch.WEIGHTS[tp][1]
            free = SimpleNamespace(free=(planned - 2 + experts.DISK_RESERVE_GIB) * 2**30)
            with mock.patch.object(shutil, "disk_usage", lambda path: free):
                with self.assertRaisesRegex(OSError, rf"take (\d+\.\d) GiB, {free.free >> 30}.0 GiB of disk are free") as refused:
                    experts.build(str(self.model), str(packs), tp, "cpu")
            needed = float(refused.exception.args[0].split("take ")[1].split()[0])
            self.assertTrue(planned - tp < needed <= planned, (needed, planned))
        self.assertEqual([*packs.iterdir()], [])

    def test_reuse_depends_on_checkpoint_and_format_only(self):
        packs = self.model / "ready"
        packs.mkdir()
        with self.assertRaisesRegex(FileNotFoundError, r"experts-1of2.json.*launch.sh pack --tp 2"):
            experts.find(str(self.model), str(packs), 2, 1)
        path = experts.store_path(str(packs), 2, 1)
        entry = {"layer": 3, "bytes": 4096, "sections": [256, 16, 256, 16], "offset": 0}
        index = {"format": experts.PACK_FORMAT_VERSION, "key": experts.key(str(self.model)), "layers": [entry], "tp": 2, "rank": 1}
        path.with_suffix(".json").write_text(json.dumps(index))
        path.write_bytes(bytes(4096 * experts.EXPERTS))
        with mock.patch.dict(os.environ, ML5_PATCHES_REVISION="another wave"):
            self.assertEqual(experts.find(str(self.model), str(packs), 2, 1), path)
        with mock.patch.object(experts, "PACK_FORMAT_VERSION", "next-layout"):
            self.assertNotEqual(index["key"], experts.key(str(self.model)))
            with self.assertRaisesRegex(ValueError, "pack format.*launch.sh pack --tp 2"):
                experts.find(str(self.model), str(packs), 2, 1)
        for changes in ({"rank": 0}, {"tp": 1}, {"layers": []}, {"layers": [entry | {"offset": 4096}]},
                        {"layers": [entry | {"sections": [16]}]}, {"key": "other"}):
            path.with_suffix(".json").write_text(json.dumps(index | changes))
            with self.assertRaises(ValueError):
                experts.find(str(self.model), str(packs), 2, 1)
        path.with_suffix(".json").write_text(json.dumps(index))
        path.write_bytes(b"short")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            experts.find(str(self.model), str(packs), 2, 1)

    def test_v1_packs_skip_without_rewrites_and_fail_closed_on_layout_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            for tp in (1, 2, 3):
                files = {}
                for rank in range(tp):
                    path = experts.store_path(directory, tp, rank)
                    entry = {"layer": 3, "bytes": 4096, "sections": [256, 16, 256, 16], "offset": 0}
                    index = {"format": "ml5-b12x-mxfp4-native-v1", "key": experts.key(self.model), "layers": [entry],
                             "tp": tp, "rank": rank}
                    if rank:
                        index["layout_sha256"] = experts.layout_digest(index)
                    path.with_suffix(".json").write_text(json.dumps(index))
                    path.write_bytes(bytes(4096 * experts.EXPERTS))
                    for f in (path, path.with_suffix(".json")):
                        files[f] = f.stat().st_mtime_ns
                with mock.patch.object(experts, "build", side_effect=AssertionError("rebuild")):
                    experts.main([str(self.model), directory, "--tp", str(tp)])
                self.assertEqual({f: f.stat().st_mtime_ns for f in files}, files)
                if tp > 1:
                    entry["layer"] = 4
                    path.with_suffix(".json").write_text(json.dumps(index))
                    with self.assertRaises(ValueError):
                        experts.find(self.model, directory, tp, rank)
                    del index["layout_sha256"]  # valid legacy file, inconsistent across ranks
                    path.with_suffix(".json").write_text(json.dumps(index))
                    with mock.patch.object(experts, "build") as build:
                        experts.main([str(self.model), directory, "--tp", str(tp)])
                        build.assert_called_once()

    def test_replaced_same_length_file_invalidates_the_pack(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "model.safetensors")
            path.write_bytes(b"one")
            stamp, key = path.stat().st_mtime_ns, experts.key(d)
            path.write_bytes(b"two")
            os.utime(path, ns=(stamp, stamp + 10**9))
            self.assertNotEqual(key, experts.key(d))

    def test_a_partial_write_retries_the_remaining_bytes_after_the_copy_event(self):
        t = torch.arange(24, dtype=torch.uint8).view(3, 8)
        ready, writes = mock.Mock(), []
        def short(fd, data, offset):
            ready.synchronize.assert_called_once()
            writes.append((fd, offset, bytes(data[:7])))
            return min(7, len(data))
        with mock.patch.object(os, "pwrite", short):
            experts._write_batch(3, 123, t, ready)
        self.assertEqual(writes, [(3, 123 + i, bytes(range(24))[i:i+7]) for i in range(0, 24, 7)])
        with mock.patch.object(os, "pwrite", return_value=0), self.assertRaisesRegex(OSError, "no progress"):
            experts._write_batch(3, 0, t, None)

    def test_capacity_failures_abort_but_no_fallocate_support_is_ok(self):
        for error in (errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOSPC):
            with mock.patch.object(os, "posix_fallocate", create=True, side_effect=OSError(error, "allocate")):
                if error == errno.ENOSPC:
                    with self.assertRaises(OSError):
                        experts._reserve(3, 512)
                else:
                    experts._reserve(3, 512)

    def test_preallocation_and_one_write_per_rank_per_batch_including_tail(self):
        self.assertEqual(experts.BATCH, 64)
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(experts, EXPERTS=5, BATCH=3, DISK_RESERVE_GIB=0):
            params = {"moe": {"expert_hidden_dim": 512, "expert_latent_dim": 256}, "hybrid_layer_pattern": "ME"}
            Path(d, "params.json").write_text(json.dumps(params))
            data = {f"layers.0.experts.{i}.{part}": torch.full(shape, 8 + i, dtype=torch.uint8)
                    for i in range(5) for part, shape in zip(experts.PARTS, [(512, 128), (512, 8), (256, 256), (256, 16)])}
            save_file(data, Path(d, "tensors.safetensors"))
            with mock.patch.object(experts, "_write_batch", side_effect=OSError("disk")):
                with self.assertRaisesRegex(OSError, "disk"):
                    experts.build(d, d, 2, "cpu")
                self.assertFalse(list(Path(d).glob("experts-*.json")))
            with (mock.patch.object(experts, "_reserve", wraps=experts._reserve) as reserve,
                  mock.patch.object(os, "pwrite", wraps=os.pwrite) as write):
                experts.build(d, d, 2, "cpu")
            self.assertEqual(reserve.call_count, 2)
            self.assertEqual(write.call_count, 4)
            for rank in range(2):
                path = experts.find(d, d, 2, rank)
                self.assertEqual(reserve.call_args_list[rank].args[1], path.stat().st_size)
                record = path.stat().st_size // 5
                self.assertEqual([path.read_bytes()[i * record] for i in range(5)], [8, 9, 10, 11, 12])
            with mock.patch.object(experts, "build", side_effect=AssertionError), mock.patch.dict(os.environ, ML5_PATCHES_REVISION="new"):
                experts.main([d, d, "--tp", "2"])


if __name__ == "__main__":
    unittest.main()
