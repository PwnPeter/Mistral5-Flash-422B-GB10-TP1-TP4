"""The image: does it fit on spark-node-c, does the Dockerfile keep what matters, does it reach the nodes?

tests/fixtures/base-image.json.gz lists the files of the pinned base image with their sizes. It was
read from the registry; small files are summed per directory and GPU generation.
"""

import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from collections import Counter
from pathlib import Path

import fakes
from patched import site_packages
from test_launch import HEAD, RANKS, ROOT, WORKERS, Case, launch

DOCKERFILE = (ROOT / "Dockerfile").read_text()
SITE = re.search(r"^ARG SITE=(\S+)$", DOCKERFILE, re.M)[1]
PRUNE = re.search(r'^ARG PRUNE="(.*?)"$', DOCKERFILE, re.M | re.S)[1].replace("\\\n", "").replace("$SITE", SITE).split()
STAGES = dict(re.findall(r"^FROM \S+ AS (\w+)\n(.*?)(?=^FROM |\Z)", DOCKERFILE, re.M | re.S))
PARTS = [name for name in STAGES if name.startswith("p")]
GIB = 2**30


def copied(stage: str) -> list[str]:
    """What a stage takes from the ones before it, as (source, destination) paths."""
    return [tuple(line.replace("$SITE", SITE).split()[2:]) for line in STAGES[stage].splitlines() if line.startswith("COPY")]


class LayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = json.loads(gzip.decompress((ROOT / "tests/fixtures/base-image.json.gz").read_bytes()))
        with tempfile.TemporaryDirectory() as tmp:  # let bash itself expand the patterns, on the image's file names
            for _, _, path in cls.base["rows"]:
                file = Path(tmp, path)
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            patterns = " ".join(tmp + pattern for pattern in PRUNE)
            expanded = subprocess.run(["bash", "-O", "globstar", "-c", f"printf '%s\\n' {patterns}"], check=True, capture_output=True, text=True)
            cls.pruned = {path.removeprefix(tmp + "/"): Path(path).exists() for path in expanded.stdout.splitlines()}
        cls.layers, cls.removed = Counter(), Counter()
        directories = {part: copied(part)[0][0].lstrip("/") for part in PARTS[1:]}
        for size, count, path in cls.base["rows"]:
            above = {path, *(str(parent) for parent in Path(path).parents)}
            if hit := above & {*cls.pruned}:
                cls.removed[hit.pop()] += size
                continue
            part = next((part for part, directory in directories.items() if directory in above), "p1")
            cls.layers[part] += size + 4095 * count  # at worst, every file wastes almost a disk block

    def test_every_pattern_finds_something(self):
        """An `rm` without a target would end the build."""
        self.assertEqual([path for path, exists in self.pruned.items() if not exists], [])
        self.assertGreater(sum(self.removed.values()), 11 * GIB)

    def test_only_files_for_other_hardware_go(self):
        for path in self.pruned:
            self.assertRegex(Path(path).name, r"(?i)sm(80|89|90a|100a|100f|103a|107a|110a|120f)|cu12|^compat_orin$")
        gone = {path for _, _, path in self.base["rows"] if any(path.startswith(top) for top in self.pruned)}
        kept = {path for _, _, path in self.base["rows"]} - gone
        self.assertNotRegex("\n".join(gone), "(?i)sm121")  # the GB10
        # FlashInfer ships what is built for every SM12x once per GPU. The GB10's copy stays.
        shared = [path for path in gone if "sm12x" in path]
        self.assertTrue(shared and {path.replace("/sm120f/", "/sm121a/") for path in shared} <= kept)

    def test_it_fits_on_gb10_c_worker(self):
        free = fakes.FREE_GIB["spark-node-c"]
        layers = [(part, self.layers[part]) for part in PARTS[:-1]] + [("p8", 32 * 2**20)]
        total = sum(size for _, size in layers) / GIB
        peak = launch.pull_peak(layers, present=(), keeps_packed=False) / GIB
        print(f"\nimage {total:.2f} GiB, {peak:.2f} GiB at most during the copy, {free - total:.2f} GiB left after it")
        self.assertLessEqual(peak + launch.DISK_RESERVE_GIB, free)
        # It is all that is ever stored there: the checkpoint, snapshots and packed experts stay on A or B.
        self.assertLess(total, 14)
        self.assertGreater(self.base["bytes"] / GIB, 24)
        # In a single layer it would need twice its size for a while.
        self.assertGreater(launch.pull_peak([("all", total * GIB)], (), False) / GIB, 1.9 * peak)

    def test_the_parts_make_up_the_whole_image(self):
        self.assertEqual(PARTS, [f"p{i}" for i in range(1, 9)])
        self.assertEqual(re.findall(r"^FROM (\S+) AS p\d$", DOCKERFILE, re.M), ["scratch", *PARTS[:-1]])
        self.assertEqual(copied("p1"), [("/", "/")])
        taken_out = re.search(r"^RUN rm -r (.*)$", STAGES["rest"], re.M)[1].replace("$SITE", SITE).replace('"', "").split()
        put_back = []
        for part in PARTS[1:]:
            ((source, destination),) = copied(part)  # one layer per part: `push` counts on it
            self.assertEqual(source, destination)
            self.assertNotRegex(STAGES[part], r"(?m)^(RUN|ADD|WORKDIR)")
            put_back.append(source)
        self.assertEqual({*taken_out}, {*put_back, "/ml5"})

    def test_settings_of_the_base_image_are_kept(self):
        """`FROM scratch` drops them. What is not repeated must be known not to matter at run time."""
        build_time = r"UV_|VLLM_BUILD_|VLLM_IMAGE_TAG|NV_CUDA_CUDART_VERSION|TORCH_CUDA_ARCH_LIST|DEBIAN_FRONTEND"
        unused = r"NVIDIA_REQUIRE_CUDA|VLLM_USAGE_SOURCE|CRIU_CUDA_PLUGIN_DIR"
        text = STAGES["p8"].replace("\\\n", " ")
        ours = dict(setting.split("=", 1) for setting in re.search(r"^ENV (.*)$", text, re.M)[1].split())
        for setting in self.base["env"]:
            name, value = setting.split("=", 1)
            if not re.match(f"{build_time}|{unused}", name):
                self.assertEqual(ours.get(name), value, name)

    def test_the_base_images_are_pinned(self):
        self.assertIn(self.base["image"], DOCKERFILE)
        self.assertRegex((ROOT / "build_gb10.sh").read_text(), r"registry:2@sha256:[0-9a-f]{64}")


class OfflineTest(unittest.TestCase):
    """`docker build --network=none`: all but the base image is in this repository."""

    def test_nothing_is_fetched(self):
        self.assertNotRegex(DOCKERFILE, r"# *syntax=|\b(curl|wget|git clone|apt-get|apt)\b|https?://")  # a syntax line fetches a frontend
        for install in re.findall(r"pip install .*", DOCKERFILE):
            self.assertIn("--no-index", install)

    def test_the_archives_are_those_the_build_expects(self):
        named = re.sub(r"\$(b12x|wheel)\b", lambda name: re.search(rf"{name[1]}=(\S+);", DOCKERFILE)[1], DOCKERFILE)
        expected = dict((Path(path).name, checksum) for checksum, path in re.findall(r"([0-9a-f]{64})  (\S+)\" \| sha256sum -c", named))
        archives = [file for pattern in ("*.tar.gz", "*.whl", "*/*.tar.gz") for file in (ROOT / "third_party").glob(pattern)]
        self.assertEqual(expected, {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in archives})
        self.assertEqual(len(archives), 3)  # NCCL, TileLang, b12x

    def test_nccl_becomes_the_source_that_was_qualified(self):
        """The commands of the build up to `make`, run here: they end by comparing the checksum of the whole tree."""
        self.assertIn('NVCC_GENCODE="-gencode=arch=compute_121a,code=sm_121a"', STAGES["nccl"])
        commands = re.search(r"^RUN (.*?)make ", STAGES["nccl"], re.M | re.S)[1].replace("\\\n", "")
        self.assertIn("7d17d1e2df5607ebfed5ba4897e6e7aa118a87791715a06079503eaea92e71f9", commands)
        for source, there in re.findall(r"^COPY (\S+) (\S+)$", STAGES["nccl"], re.M):
            commands = commands.replace(there, str(ROOT / source))
        with tempfile.TemporaryDirectory() as tmp:
            done = subprocess.run(["bash", "-euo", "pipefail", "-c", commands], cwd=tmp, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


class CompileTest(unittest.TestCase):
    def test_explicit_sm121a_in_probe_and_shared_kernel(self):
        flag = "-gencode=arch=compute_121a,code=sm_121a"
        commands = [s for s in DOCKERFILE.splitlines() if "-cubin /tmp/convert.cu" in s or any(src in s for src in ("csrc/ml5_sm121.cu", "csrc/ml5_strands.cu"))]
        self.assertEqual(len(commands), 3)
        for command in commands:
            self.assertIn(flag, command)
        self.assertIn("$direct_bf16", commands[2])
        packaged = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]["ml5_spark"]
        for name, line in zip(("sm121", "strands"), commands[1:], strict=True):
            self.assertIn(f"libml5_{name}.so", packaged)
            self.assertIn(f"-o ml5_spark/libml5_{name}.so csrc/ml5_{name}.cu 2>&1 | tee /tmp/{name}.ptxas;", line)
            self.assertIn("-Xptxas=-v,-warn-spills", line)
            self.assertNotIn("||", line)

    def test_build_rejects_spill_stores_loads_and_missing_ptxas_report(self):
        checks = dict((name, code) for code, name in re.findall(r"awk '([^']+)' /tmp/(\w+)\.ptxas;", DOCKERFILE))
        self.assertEqual(set(checks), {"sm121", "strands", "pager", "ring_kernels"})
        self.assertEqual(len(set(checks.values())), 1)
        for name in checks:
            line, = [line for line in DOCKERFILE.splitlines() if f"tee /tmp/{name}.ptxas;" in line]
            self.assertIn("-gencode=arch=compute_121a,code=sm_121a -Xptxas=-v,-warn-spills", line)
        check = checks["sm121"]
        clean = "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        for log, ok in ((clean, True), ("", False), (clean + clean.replace("0 bytes spill stores", "40 bytes spill stores"), False),
                        (clean.replace("0 bytes spill loads", "8 bytes spill loads"), False)):
            self.assertEqual(subprocess.run(["awk", check], text=True, input=log).returncode == 0, ok)

    def test_our_kernels_are_valid_cuda(self):
        """For the tests that run them they are C++, where every function may call every other. Here clang takes them for
        CUDA, with the build's standard, once as the code of the host and once as that of the GPU."""
        standard = re.search(r'nvcc="nvcc .*?(-std=\S+)', DOCKERFILE)[1]
        files = re.findall(r"csrc/\w+\.cu\b", STAGES["full"])
        self.assertEqual({*files}, {str(file.relative_to(ROOT)) for file in (ROOT / "csrc").glob("*.cu")})
        generated = tempfile.TemporaryDirectory()
        self.addCleanup(generated.cleanup)
        header = subprocess.check_output([sys.executable, ROOT / "csrc/sparknet_header.py"])
        Path(generated.name, "sparknet_device.cuh").write_bytes(header)
        for file in files:
            builds = [("host", []), ("device", [])]
            if file.endswith("ml5_strands.cu"):
                builds.append(("device", ["-DML5_DIRECT_BF16"]))
            for side, flags in builds:
                with self.subTest(file, side=side, flags=flags):
                    checked = subprocess.run(
                        ["clang++", "-x", "cuda", f"--cuda-{side}-only", *(["--cuda-gpu-arch=sm_120"] if side == "device" else []),
                          f"--cuda-path={ROOT / 'tests/cuda_decls'}", "-nocudainc", "-nogpulib", standard, *flags,
                         "-fsyntax-only", "-Wall", "-Werror", "-I", ROOT / "tests/cuda_decls", "-I", generated.name, ROOT / file], capture_output=True, text=True,
                    )  # fmt: skip
                    self.assertEqual((checked.returncode, checked.stderr), (0, ""))


class SelfCheckTest(unittest.TestCase):
    def test_the_check_of_the_image_passes_here(self):
        """image_check.py as build_gb10.sh runs it, on vLLM's CPU platform, less what takes the arm64 image."""
        # The image has Triton and a Mac cannot; without it vLLM's CPU platform refuses to speculate.
        run = ("import runpy, sys; from vllm.platforms.cpu import CpuPlatform, CpuArchEnum; "
               "CpuPlatform.get_cpu_architecture = classmethod(lambda cls: CpuArchEnum.ARM); CpuPlatform.uses_standalone_cpu_model_runner = classmethod(lambda cls: False);"
               "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")
        with tempfile.TemporaryDirectory() as tmp:
            installed = Path(tmp, "ml5_spark-0.dist-info")  # what `pip install .` leaves of pyproject.toml
            installed.mkdir()
            (installed / "METADATA").write_text("Metadata-Version: 2.1\nName: ml5-spark\nVersion: 0\n")
            for group, entries in tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["entry-points"].items():
                (installed / "entry_points.txt").write_text(f"[{group}]\n" + "".join(f"{k} = {v}\n" for k, v in entries.items()))
            path = ":".join(map(str, (tmp, site_packages(), ROOT, ROOT / "third_party/sparknet")))
            done = subprocess.run(
                [sys.executable, "-c", run, ROOT / "tests/image_check.py", "Vllm"], capture_output=True, text=True,
                env=os.environ | {"PYTHONPATH": path, "VLLM_TARGET_DEVICE": "cpu", "XDG_CACHE_HOME": tmp, "VLLM_CACHE_ROOT": tmp, "VLLM_NO_USAGE_STATS": "1"},
            )
        self.assertEqual(done.returncode, 0, done.stderr[-4000:])
        self.assertRegex(done.stderr, r"Ran 6 tests[^\n]*\n\nOK\n$")


class CopyTest(Case):
    def build(self, *options: str) -> subprocess.CompletedProcess:
        if options != ("--local",):
            options = ("--push", *options)
        return subprocess.run([ROOT / "build_gb10.sh", *options], env=self.cluster.environment, capture_output=True, text=True)

    def empty(self, *nodes: str) -> None:
        for name in nodes:
            self.cluster.set(name, images={}, tags={})

    def verbs(self, node: str) -> list[str]:
        return [" ".join(entry["args"]) for entry in self.cluster.log() if entry["node"] == node]

    def test_the_image_reaches_every_node(self):
        self.empty(*RANKS)
        done = self.build()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        for name in RANKS:
            state = self.cluster.state(name)
            self.assertEqual(state["tags"], {"ml5-spark:latest": "sha256:p8"}, name)
            self.assertEqual(state["images"]["sha256:p8"]["RootFS"]["Layers"], [*fakes.LAYERS], name)
            self.assertEqual(state["containers"], {"spark-ds41f": "Exited (0) 2 hours ago"}, name)  # the registry is gone
        head = self.verbs(HEAD)
        self.assertEqual([verb.split()[1:4] for verb in head if verb.startswith("build")], [["--network=none", "--target", part] for part in PARTS])
        (registry,) = [verb for verb in head if verb.startswith("run --detach")]
        self.assertIn("--publish 127.0.0.1:15000:5000", registry)  # reachable from this node only
        for name in WORKERS:
            pulls = [verb for verb in self.verbs(name) if verb.startswith("pull")]
            self.assertEqual(pulls, [f"pull --quiet 127.0.0.1:15000/ml5-spark:{part}" for part in PARTS])
        tunnels = [entry["args"] for entry in self.cluster.log("ssh") if "docker pull" in entry["args"][-1]]
        self.assertEqual(len(tunnels), 24)
        for args in tunnels:
            self.assertEqual(args[args.index("-R") + 1], "127.0.0.1:15000:127.0.0.1:15000")
            self.assertIn("ExitOnForwardFailure=yes", args)
        self.assertRegex(done.stdout, r"spark-node-c: 13\.\d GiB at most during the copy, 95\.0 GiB free")

    def test_the_finished_image_is_checked_with_a_gpu(self):
        """A build has none, and without one vLLM refuses to speculate. What fails the check goes to no other node."""
        self.assertNotIn("image_check", DOCKERFILE)
        self.empty(*WORKERS)
        self.cluster.set(HEAD, check_fails=1)
        done = self.build()
        self.assertEqual(done.returncode, 1, done.stderr)
        base, *builds, check = self.verbs(HEAD)
        self.assertTrue(base.startswith("image inspect vllm/vllm-openai@sha256:"))
        self.assertEqual({verb.split()[0] for verb in builds}, {"build"})
        self.assertFalse(any(verb.startswith("tag ") for verb in self.verbs(HEAD)))
        self.assertEqual(
            check, f"run --rm --pull never --gpus all --network none --volume {ROOT}:/ml5:ro --entrypoint python3 127.0.0.1:15000/ml5-spark:p8 /ml5/tests/image_check.py"
        )

    def test_the_copy_waits_for_the_registry(self):
        """Docker opens the port before the registry in the container listens."""
        self.empty(*WORKERS)
        self.cluster.set(HEAD, registry_in=3)
        done = self.build()
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(self.cluster.log("curl")[-1]["args"][-1], "http://127.0.0.1:15000/v2/")

    def test_a_local_build_contacts_no_node(self):
        self.empty(HEAD)
        self.assertEqual(self.build("--local").returncode, 0)
        self.assertEqual(self.cluster.state(HEAD)["tags"]["ml5-spark:latest"], "sha256:p8")
        self.assertEqual(self.cluster.log("ssh"), [])
        self.assertEqual({verb.split()[0] for verb in self.verbs(HEAD)}, {"image", "build", "tag", "run"})

    def test_default_is_local_and_never_fetches_a_missing_base(self):
        def default():
            return subprocess.run([ROOT / "build_gb10.sh"], env=self.cluster.environment, capture_output=True, text=True)
        self.cluster.set(HEAD, missing_base=1)
        self.assertIn("Missing pinned base", default().stderr)
        self.assertEqual(len(self.verbs(HEAD)), 1)
        self.cluster.set(HEAD, missing_base=0)
        self.assertEqual(default().returncode, 0)
        self.assertEqual(self.cluster.log("ssh"), [])
        self.assertEqual(self.verbs(HEAD)[-1], "tag 127.0.0.1:15000/ml5-spark:p8 ml5-spark:latest")

    def test_a_choice_of_nodes_is_copied_to_only(self):
        self.empty(*WORKERS)
        done = self.build("--tp", "3", "--chain", "abd")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual([name for name in RANKS if self.cluster.state(name)["tags"]], [name for name in RANKS if name != "spark-node-c"])
        before = self.verbs(HEAD)
        done = self.build("--tp", "2", "--chain", "abd")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("--chain is for --tp 3", done.stderr)
        self.assertEqual(self.verbs(HEAD), before)  # and nothing was built

    def test_nothing_is_copied_unless_it_fits_everywhere(self):
        """Docker's containerd store keeps the packed layers as well, for which 19 GiB are too little."""
        self.empty(*WORKERS)
        store = {"CgroupDriver": "systemd", "DriverStatus": [["driver-type", "io.containerd.snapshotter.v1"]]}
        self.cluster.set("spark-node-c", docker=store, disk=19 * 2**30)
        self.cluster.set("spark-node-b", off=True)
        _, why = self.launch("push")
        self.assertRegex(why, r"spark-node-b: does not answer.*\nspark-node-c: 2\d\.\d GiB for the image and 3 GiB in reserve do not fit in 19\.0 GiB$")
        for name in WORKERS:
            self.assertFalse([verb for verb in self.verbs(name) if verb.startswith("pull")], name)

    def test_a_new_image_replaces_the_old_one(self):
        old = {"Id": "sha256:old", "Config": {"Env": ["A=0"]}, "RootFS": {"Layers": [*fakes.LAYERS][:7] + ["sha256:older"]}}
        for name in WORKERS[:2]:
            self.cluster.set(name, images={"sha256:old": old}, tags={"ml5-spark:latest": "sha256:old"})
        self.assertEqual(self.build().returncode, 0)
        for name in RANKS:  # spark-node-c had this very image, and keeps it
            state = self.cluster.state(name)
            self.assertEqual((state["tags"], [*state["images"]]), ({"ml5-spark:latest": "sha256:p8"}, ["sha256:p8"]), name)

    def test_layers_already_there_cost_nothing(self):
        layers = [("a", 10), ("b", 6), ("c", 1)]
        self.assertEqual(launch.pull_peak(layers, (), False), 22)  # all of a and b, and b's packed copy
        self.assertEqual(launch.pull_peak(layers, (), True), 34)
        self.assertEqual(launch.pull_peak(layers, {"a", "b"}, False), 2)
        self.assertEqual(launch.pull_peak(layers, {"a", "b", "c"}, True), 0)

    def test_a_failed_copy_is_reported(self):
        self.empty(*WORKERS)
        self.cluster.set("spark-node-d", pull_error="write /var/lib/docker/tmp: input/output error")
        done = self.build()
        self.assertEqual((done.returncode, done.stderr), (1, "spark-node-d: write /var/lib/docker/tmp: input/output error\n"))
        self.assertNotIn("ml5-spark:latest", self.cluster.state("spark-node-d")["tags"])
        self.assertIn("ml5-spark:latest", self.cluster.state("spark-node-c")["tags"])
        self.assertNotIn("ml5-spark-registry", self.cluster.state(HEAD)["containers"])


if __name__ == "__main__":
    unittest.main()
