"""launch.sh's program, run whole against four pretend Sparks (tests/fakes.py)."""

import argparse
import copy
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import fakes

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/sparknet")]
from ml5_spark import launch, pager  # noqa: E402
from sparknet.nccl import profiles  # noqa: E402
from sparknet.topology import render  # noqa: E402

HEAD, WORKERS = "spark-node-a", ["spark-node-b", "spark-node-d", "spark-node-c"]
RANKS = [HEAD, *WORKERS]
WIFI = re.compile(r"198\.51\.100\.|wlP9s9")
NAMES = {name.split("-")[-1]: name for name in RANKS}
# Every choice of nodes: who has which rank, and the address on a cable between them where the others reach it.
LAYOUTS = {
    "--tp 4": {"a": "198.18.180.1", "b": "198.18.182.2", "d": "198.18.184.3", "c": "198.18.186.4"},
    "--tp 3 --chain abd": {"a": "198.18.180.1", "b": "198.18.182.2", "d": "198.18.182.3"},
    "--tp 3 --chain cab": {"c": "198.18.186.4", "a": "198.18.180.1", "b": "198.18.180.2"},
    "--tp 3 --chain bdc": {"b": "198.18.182.2", "d": "198.18.184.3", "c": "198.18.184.4"},
    "--tp 3 --chain dca": {"d": "198.18.184.3", "c": "198.18.186.4", "a": "198.18.186.1"},
    "--tp 2 --pair ab": {"a": "198.18.180.1", "b": "198.18.180.2"},
    "--tp 2 --pair bd": {"b": "198.18.182.2", "d": "198.18.182.3"},
    "--tp 2 --pair dc": {"d": "198.18.184.3", "c": "198.18.184.4"},
    "--tp 2 --pair ac": {"a": "198.18.186.1", "c": "198.18.186.4"},
    "--tp 2 --pair ca": {"c": "198.18.186.4", "a": "198.18.186.1"},
    "--tp 1 --host spark-node-a": {"a": "198.18.180.1"},
    "--tp 1 --host spark-node-b": {"b": "198.18.182.2"},
}
CABLES = {frozenset("ab"): (180, 181), frozenset("bd"): (182, 183), frozenset("dc"): (184, 185), frozenset("ca"): (186, 187)}


def option(command: list[str], name: str) -> str:
    assert command.count(name) == 1, (name, command)
    return command[command.index(name) + 1]


def planned(**given) -> argparse.Namespace:
    """The launcher's options where none is given."""
    options = {"command": "start", "model_dir": "/models/m", "packs": None, "port": 8010, "kv_gib": None, "reference": False, "env": [], "vllm": []}
    return argparse.Namespace(**options | given)


def is_start(entry: dict) -> bool:
    return entry["args"][:2] == ["run", "--detach"]


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cluster = fakes.Cluster(tmp.name)
        for patch in (
            mock.patch.dict(os.environ, self.cluster.environment, MODEL_DIR=fakes.MODEL_DIR),
            mock.patch.object(launch, "is_local", lambda node: node["name"] == HEAD),
            mock.patch.object(launch, "POLL_S", 0),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def launch(self, *argv: str) -> tuple[str, str]:
        """What it printed, and why it gave up (empty: it did not)."""
        out, why = io.StringIO(), ""
        with redirect_stdout(out), redirect_stderr(out):
            try:
                launch.main([*argv])
            except SystemExit as stop:
                why = str(stop.code)
        return out.getvalue(), why

    @contextmanager
    def on_node(self, name: str):
        """What follows runs on this node instead of the head."""
        with mock.patch.dict(os.environ, FAKE_NODE=name), mock.patch.object(launch, "is_local", lambda node: node["name"] == name):
            yield

    def containers(self) -> dict[str, dict]:
        return {name: self.cluster.state(name)["containers"] for name in RANKS}

    def starts(self) -> dict[str, tuple[list[str], dict[str, str]]]:
        """The command and the environment of each rank that was started, by node."""
        started = [entry for entry in self.cluster.log() if is_start(entry)]
        return {entry["node"]: (entry["args"], dict(line.split("=", 1) for line in entry["stdin"].splitlines())) for entry in started}


class RingTest(unittest.TestCase):
    def setUp(self):
        self.nodes = copy.deepcopy(fakes.NODES)

    def test_our_ring_is_valid(self):
        self.assertEqual(launch.ring_problems(self.nodes), [])
        self.assertEqual([node["name"] for node in launch.load_nodes()], RANKS)  # A-B-D-C, the order of the cables

    def test_other_rings_are_refused(self):
        a, b, d, c = self.nodes

        def another_gid():
            c["roce_gid_index"] = 5

        def one_rail():
            for node in self.nodes:
                node["roce_peer_hcas"] = {peer: hcas[:1] for peer, hcas in node["roce_peer_hcas"].items()}

        def over_wifi():
            a["management_ip"] = "198.51.100.230"

        def wrong_order():
            b["rank"], d["rank"] = 2, 1

        def crossed_cable():
            d["roce_subnets"]["rocep1s0f0"] = "198.18.190.0/24"

        def three_nodes():
            self.nodes.remove(c)

        intact = copy.deepcopy(self.nodes)
        for damage, reason in (
            (another_gid, "spark-node-c: roce_gid_index must be 3"), (one_rail, "two rails"),
            (over_wifi, "198.51.100.230 is not on a ConnectX-7 link"), (wrong_order, "."), (crossed_cable, "."), (three_nodes, "."),
        ):  # fmt: skip
            with self.subTest(damage.__name__):
                self.nodes[:] = [a, b, d, c]
                for node, original in zip(self.nodes, copy.deepcopy(intact), strict=True):
                    node.clear()
                    node.update(original)
                damage()
                self.assertRegex("\n".join(launch.ring_problems(self.nodes)), reason)


class CommandTest(Case):
    def ranks(self, command="start", *options):
        """(node, docker command, environment) of each rank."""
        nodes = launch.load_nodes()
        for node in nodes:
            node["management_interface"] = "enp1s0f0np0"
        args = planned(command=command, vllm=[*options])
        return [(node, *launch.rank_command(nodes, node, args)) for node in nodes]

    def test_every_rank_runs_offline_in_the_slice(self):
        for node, command, environment in self.ranks():
            with self.subTest(node["name"]):
                self.assertEqual(option(command, "--cgroup-parent"), "llmcluster.slice")
                self.assertEqual(option(command, "--name"), "ml5-spark")
                self.assertIn("--init", command)
                for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "VLLM_NO_USAGE_STATS"):
                    self.assertEqual(environment[name], "1")
                self.assertNotIn("--privileged", command)

    def test_no_node_but_the_head_stores_weights(self):
        """All a rank can write to is the volume of compiled kernels, and, on the head, the snapshots."""
        for mode in ("start", "snapshot"):
            for node, command, _ in self.ranks(mode):
                with self.subTest(node["name"], mode=mode):
                    volumes = [arg.removeprefix("--volume=") for arg in command if arg.startswith("--volume=")]
                    snapshots = ["/models/m/ml5-ranks:/model/ml5-ranks"] if mode == "snapshot" and node["head"] else []
                    self.assertEqual(volumes, ["/models/m:/model:ro", "ml5-spark-cache:/cache", *snapshots])
                    self.assertFalse({"--mount", "-v", "--volume"} & {*command})

    def test_collectives_use_both_rails_and_leave_the_gid_alone(self):
        for node, command, environment in self.ranks():
            with self.subTest(node["name"]):
                self.assertEqual(profiles.problems(environment, node_count=4), [])
                self.assertEqual(render.environment_problems(environment, "oneshot-ring4", 4), [])
                self.assertEqual({*environment["NCCL_IB_HCA"].removeprefix("=").split(",")}, {*node["roce_subnets"]})
                self.assertEqual(json.loads(environment["SPARKNET_ROCE_PEER_HCAS"]), node["roce_peer_hcas"])
                self.assertEqual(json.loads(environment["SPARKNET_ROCE_SUBNETS"]), node["roce_subnets"])
                self.assertFalse({"NCCL_IB_GID_INDEX", "SPARKNET_ROCE_GID_INDEX"} & {*environment})
                self.assertEqual(environment["NCCL_IB_DISABLE"], "0")

    def test_the_ranks_meet_over_connectx7(self):
        for rank, (node, command, environment) in enumerate(self.ranks()):
            with self.subTest(node["name"]):
                self.assertEqual(option(command, "--master-addr"), "198.18.180.1")
                self.assertEqual(option(command, "--node-rank"), str(rank))
                self.assertEqual((option(command, "--nnodes"), option(command, "--tensor-parallel-size")), ("4", "4"))
                self.assertEqual(environment["VLLM_HOST_IP"], node["management_ip"])
                self.assertEqual(environment["GLOO_SOCKET_IFNAME"], "enp1s0f0np0")
                self.assertEqual(environment["NCCL_SOCKET_IFNAME"], "=enp1s0f0np0")
                self.assertIsNone(WIFI.search(json.dumps([command, environment])))
                self.assertEqual("--headless" in command, rank > 0)
                self.assertEqual("--host" in command, rank == 0)
                if rank == 0:
                    self.assertEqual(option(command, "--host"), "198.18.180.1")

    def test_the_users_settings_win(self):
        for rank in RANKS:
            self.cluster.memory(rank, 119)
        self.launch("start", "--kv-gib", "20", "-e", "VLLM_ML5_L2_PREFETCH_MB=4", "--", "--max-num-seqs", "8", "--max_num_batched_tokens=4096", "--no-enable-dbo")
        starts = [entry for entry in self.cluster.log() if is_start(entry)]
        self.assertEqual(len(starts), 4)
        for entry in starts:
            self.assertEqual(entry["args"][-4:], ["--max-num-seqs", "8", "--max_num_batched_tokens=4096", "--no-enable-dbo"])
            self.assertEqual(entry["args"].count("--max-num-seqs"), 1)  # vLLM would take two for a mistake, or the wrong one
            self.assertFalse({"--max-num-batched-tokens", "16384", "--enable-dbo"} & {*entry["args"]})
            self.assertEqual(option(entry["args"], "--dbo-schedule"), "all-reduce-overlap")  # and nothing else is gone
            self.assertEqual(option(entry["args"], "--kv-cache-memory-bytes"), str(20 * 2**30))
            self.assertIn("VLLM_ML5_L2_PREFETCH_MB=4\n", entry["stdin"])
            self.assertNotIn("VLLM_ML5_L2_PREFETCH_MB=8", entry["stdin"])

    def test_what_each_number_of_nodes_asks_vllm_for(self):
        """Contexts and users as cluster coordinator expects them. Three nodes stay within the 8K b12x arena."""
        for tp, chosen, expected in (
            (4, launch.RING, ("1048576", "16", "16384", 16)), (3, "bdc", ("262144", "8", "8192", 4)),
            (2, "dc", ("131072", "4", "16384", 4)), (1, ["spark-node-b"], ("131072", "4", "16384", 2)),
        ):  # fmt: skip
            nodes = launch.load_nodes(chosen)
            for node in nodes:
                command, env = launch.rank_command(nodes, node, planned())
                for key in ("SP_RESIDUAL", "SP_MXFP8_AG", "SP_MXFP8_GDP_AG", "SP_MXFP8_QKV_AG", "BATCH_SHORT"):
                    name = "VLLM_ML5_" + key
                    default = "2048" if key == "SP_RESIDUAL" else "1"
                    self.assertEqual(env.get(name), default if tp >= 3 else None)
                    if tp >= 3:
                        _, off = launch.rank_command(nodes, node, planned(env=[(name, "0")]))
                        self.assertEqual(off, env | {name: "0"})
                for key in ("STRANDS", "BF12_PROJECTIONS", "FUSE_ROCE"):
                    name = "VLLM_ML5_" + key
                    self.assertEqual(env.get(name), "1" if tp >= 2 else None)
                    if tp >= 2:
                        _, off = launch.rank_command(nodes, node, planned(env=[(name, "0")]))
                        self.assertEqual(off, env | {name: "0"})
                asked = [option(command, name) for name in ("--max-model-len", "--max-num-seqs", "--max-num-batched-tokens")]
                self.assertEqual((*asked, int(option(command, "--kv-cache-memory-bytes")) / 2**30), expected, tp)
                drafts = json.loads(option(command, "--speculative-config"))["num_speculative_tokens_per_batch_size"]
                self.assertEqual([*range(1, int(expected[1]) + 1)], [users for first, last, _ in drafts for users in range(first, last + 1)])
                if tp < 3:  # one step may need an expert of its own for each token's ten, and there are not many more slots
                    self.assertLessEqual(max(last * (depth + 1) for _, last, depth in drafts), 12)

    def test_paged_ranks_explore_draft_depths_and_may_opt_into_io_uring(self):
        """TP1 and TP2 only: four and three Sparks keep every expert resident, and their commands do not change."""
        for chosen in (launch.RING, "bdc", "dc", ["spark-node-b"]):
            nodes = launch.load_nodes(chosen)
            paged = len(nodes) <= 2
            for node in nodes:
                with self.subTest(tp=len(nodes), node=node["name"]):
                    command, env = launch.rank_command(nodes, node, planned())
                    self.assertEqual(env.get("VLLM_ML5_DEPTH_EXPLORE"), "256" if paged else None)
                    self.assertNotIn("--security-opt", command)  # the default profile: a refused io_uring falls back to pread
                    asked, env = launch.rank_command(nodes, node, planned(env=[("ML5_PAGER_IO", "uring")]))
                    self.assertEqual(env["ML5_PAGER_IO"], "uring")
                    if paged:
                        self.assertEqual(option(asked, "--security-opt"), "seccomp=unconfined")
                        self.assertLess(asked.index("--security-opt"), asked.index(launch.IMAGE))
                    else:
                        self.assertEqual(asked, command)
                    for other in (planned(reference=True), planned(env=[("ML5_PAGER_IO", "pread")])):
                        self.assertNotIn("--security-opt", launch.rank_command(nodes, node, other)[0])
                    self.assertNotIn("VLLM_ML5_DEPTH_EXPLORE", launch.rank_command(nodes, node, planned(reference=True))[1])

    def test_the_reference_computes_in_the_checkpoint_s_formats(self):
        """BF16, and MXFP4 experts by vLLM's own kernels: no draft, no overlap, none of our kernels. For comparisons of perplexity."""
        out, why = self.launch("start", "--reference")
        self.assertEqual(why, "", out)
        for command, environment in self.starts().values():
            self.assertEqual(option(command, "--moe-backend"), "humming")
            self.assertFalse({"--speculative-config", "--enable-dbo", "--dbo-schedule"} & {*command})
            ours = {name: value for name, value in environment.items() if name.startswith("VLLM_ML5") and value not in ("", "0")}
            self.assertEqual({*ours} - {"VLLM_ML5_SPARSE_MQA_WARMUP", "VLLM_ML5_SKIP_PLAIN_CHAT_GRAMMAR", "VLLM_ML5_DEPTH_COST"},
                             {"VLLM_ML5_MTP_DRAFT_LMHEAD_BITS", "VLLM_ML5_MTP_DRAFT_LMHEAD_MAX_M"})  # fmt: skip
        self.assertIn("--reference needs all experts in memory", self.launch("start", "--pair", "ab", "--reference")[0])

    def test_nothing_that_is_printed_holds_a_secret(self):
        with mock.patch.dict(os.environ, VLLM_API_KEY="sesame"):
            out, why = self.launch("print", "-e", "HF_TOKEN=hf_1234", "-e", "VLLM_ML5_L2_PREFETCH_MB=4")
        self.assertEqual(why, "")
        self.assertNotRegex(out, "sesame|hf_1234")
        self.assertEqual((out.count("VLLM_API_KEY=<set>"), out.count("HF_TOKEN=<set>"), out.count("VLLM_ML5_L2_PREFETCH_MB=4")), (1, 4, 4))

    def test_mxfp8_default_and_bf16_controls(self):
        for topology in ("--tp 4", "--chain bdc", "--pair ab", "--host a"):
            for options, value in (([], "mxfp8"), (["--pure-bf16-trunk"], "")):
                out, why = self.launch("print", *topology.split(), *options)
                self.assertEqual(why, "", out)
                self.assertNotRegex(out, "(?i)fp6|prune|q3|int4")
                for key in ("TRUNK", "GDP", "LATENT"):
                    self.assertIn(f"VLLM_ML5_{key}={value}\n", out)
                self.assertIn("--speculative-config", out)
                self.assertIn("ml5-spark:latest", out)
        for option in ("--reference", "--pure-bf16-trunk"):
            for key in ("TRUNK", "GDP", "LATENT", "LATENT_DOWN", "LATENT_UP"):
                setting = f"VLLM_ML5_{key}=mxfp8"
                self.assertEqual(self.launch("print", "-e", setting)[1], "")
                self.assertIn("BF16", self.launch("print", option, "-e", setting)[0])

    def test_a_setting_without_a_value_is_refused(self):
        self.assertIn("invalid setting value: 'VLLM_ML5_SM121_WIDE'", self.launch("start", "-e", "VLLM_ML5_SM121_WIDE")[0])
        self.assertEqual(self.cluster.log(), [])

    def test_a_relative_model_directory_is_refused(self):
        """Docker would take it for the name of a volume, and mount that empty."""
        out, _ = self.launch("start", "--model-dir", "models/m")
        self.assertIn("must be an absolute path", out)
        self.assertEqual(self.cluster.log(), [])


class StartTest(Case):
    def test_start(self):
        with mock.patch.dict(os.environ, VLLM_API_KEY="sesame"):
            out, why = self.launch("start")
        self.assertEqual(why, "", out)
        self.assertRegex(out, r"ready after \d+ s: http://198.18.180.1:8010/v1")
        starts = [entry for entry in self.cluster.log() if is_start(entry)]
        self.assertEqual({entry["node"] for entry in starts[:3]}, {*WORKERS})
        self.assertEqual(starts[3]["node"], HEAD)
        for entry in starts:
            self.assertIn(f"--volume={fakes.MODEL_DIR}:/model:ro", entry["args"])  # through ssh and a shell, with its space
            self.assertIn("GLOO_SOCKET_IFNAME=enp1s0f", entry["stdin"])
            self.assertEqual("VLLM_API_KEY=sesame\n" in entry["stdin"], entry["node"] == HEAD)
        everything_else = [entry["args"] for tool in ("ssh", "docker") for entry in self.cluster.log(tool)]
        self.assertNotIn("sesame", json.dumps(everything_else))
        for name, containers in self.containers().items():
            self.assertEqual(containers, {"spark-ds41f": "Exited (0) 2 hours ago", "ml5-spark": "Up 1 second"}, name)

    def test_preflight_on_the_head_at_the_wave_six_limit(self):
        for args in (("--tp", "4"), ("--tp", "3", "--chain", "abd")):
            for gib in (113, 108, 107):
                self.cluster.memory(HEAD, gib)
                out, why = self.launch("check", *args)
                if gib >= 108:
                    self.assertEqual(why, "", out)
                else:
                    self.assertIn("107 GiB of memory available, 108 needed", why)
        self.assertEqual(self.starts(), {})

    def test_exchange_and_prefill_scratch_only_for_resident_ranks(self):
        for chosen in ("a", "ab", *launch.CHAINS, "abdc"):
            nodes = launch.load_nodes(chosen)
            for rank in nodes:
                for key in ("ML5_LOAD_EXCHANGE", "ML5_PREFILL_SCRATCH", "VLLM_ML5_SHORT_PROFILE", "VLLM_ML5_OVERLAP_GATHER",
                            "VLLM_ML5_LANE_DEPTH", "VLLM_ML5_PACKED_VERIFY"):
                    value = "0" if len(nodes) == 3 and key.endswith(("LANE_DEPTH", "PACKED_VERIFY")) else "1"
                    if key == "VLLM_ML5_OVERLAP_GATHER":
                        value = "2"
                    self.assertEqual(launch.node_environment(nodes, rank).get(key), value if len(nodes) >= 3 else None)
                    self.assertNotIn(key, launch.node_environment(nodes, rank, reference=True))
                self.assertEqual(launch.node_environment(nodes, rank).get("VLLM_ML5_FUSE_MIXER"), "1" if len(nodes) >= 2 else None)
                self.assertNotIn("VLLM_ML5_FUSE_MIXER", launch.node_environment(nodes, rank, reference=True))

    def test_mixed_strands_cannot_spend_the_preflight_floor(self):
        for chosen in ("abd", "abdc"):
            nodes = launch.load_nodes(chosen)
            for gib, mib in ((108, 0), (108.0625, 64), (108.125, 128), (110, 128)):
                if chosen == "abd":
                    mib = 0
                rank = nodes[0] | {"memory_gib": gib}
                self.assertEqual(launch.node_environment(nodes, rank)["ML5_STRANDS_MIB"], str(mib))
                args = planned(kv_gib=launch.KV_GIB[len(nodes)] + 2)
                self.assertEqual(launch.rank_command(nodes, rank, args)[1]["ML5_STRANDS_MIB"], "0")

    def test_nothing_starts_unless_every_node_is_ready(self):
        cluster, (a, b, d, c) = self.cluster, fakes.NODES
        link = lambda node, hca: cluster.home / node["name"] / "sys/class/infiniband" / hca / "ports/1/state"  # noqa: E731
        files = lambda node: cluster.model(node["name"])  # noqa: E731
        good = {name: cluster.state(name) for name in RANKS}
        other_image = {"sha256:p8": {"Id": "sha256:p8", "Config": {"Env": ["A=2"]}, "RootFS": {"Layers": [*fakes.LAYERS]}}}
        ds41f = {"spark-ds41f": "Up 3 days"}
        cases = {
            "GID moved": (lambda: cluster.gid(d, "rocep1s0f1", 5), lambda: cluster.gid(d, "rocep1s0f1", 3),
                          "spark-node-d: rocep1s0f1: the GID is at index 5 instead of 3"),
            "link down": (lambda: link(b, "roceP2p1s0f0").write_text("1: DOWN\n"), lambda: link(b, "roceP2p1s0f0").write_text("4: ACTIVE\n"),
                          "spark-node-b: roceP2p1s0f0 is not active: 1: DOWN"),
            "production is running": (lambda: cluster.set(a["name"], gpu="4242, VLLM::Worker", containers=ds41f), None,
                                      "spark-node-a: the GPU is in use: 4242, VLLM::Worker"),
            "no GPU driver": (lambda: cluster.set(c["name"], gpu=None), None, "spark-node-c: nvidia-smi does not answer"),
            "memory": (lambda: cluster.memory(b["name"], 90), lambda: cluster.memory(b["name"], 116), "spark-node-b: 90 GiB of memory available, 108 needed"),
            "already there": (lambda: cluster.set(d["name"], containers={"ml5-spark": "Up 2 hours"}), None, r"spark-node-d: container ml5-spark is already there \(Up 2 hours\)"),
            "no image": (lambda: cluster.set(c["name"], images={}, tags={}), None, "spark-node-c: no image ml5-spark"),
            "another image": (lambda: cluster.set(c["name"], images=other_image), None, "spark-node-c: its image ml5-spark:latest is not the one on spark-node-a"),
            "Internet": (lambda: cluster.set(c["name"], egress="open"), None, r"spark-node-c: a container in llmcluster.slice is not cut off from the Internet \(test result: open\)"),
            "Wi-Fi": (lambda: cluster.set(b["name"], routes={n["management_ip"]: "198.51.100.231" for n in fakes.NODES}), None,
                      "spark-node-b: packets to 198.18.180.1 would leave from 198.51.100.231, not over a ConnectX-7 cable"),
            "no NFS mount": (lambda: files(c).rename(files(c).with_name("away")), lambda: files(c).with_name("away").rename(files(c)),
                             r"spark-node-c: /models/NemoChonk Flash is not the complete checkpoint \(0 of 13 weight files\), or its mount does not answer"),
            "cgroupfs": (lambda: cluster.set(b["name"], docker={"CgroupDriver": "cgroupfs"}), None, "spark-node-b: docker's cgroup driver is cgroupfs"),
            "off": (lambda: cluster.set(d["name"], off=True), None, "spark-node-d: does not answer: ssh: .*No route to host"),
        }  # fmt: skip
        for name, (damage, repair, reason) in cases.items():
            with self.subTest(name):
                damage()
                out, why = self.launch("start")
                if repair:
                    repair()
                for node, state in good.items():
                    cluster.set(node, off=False, **state)
                self.assertRegex(why, reason)
                self.assertEqual(len(why.splitlines()), 1 if name != "Wi-Fi" else 3, why)  # and nothing else is wrong
                self.assertNotIn("ready", out)
        self.assertEqual({entry["args"][0] for entry in cluster.log()}, {"info", "image", "ps", "run", "volume"})
        self.assertFalse(any(is_start(entry) for entry in cluster.log()))
        self.assertEqual(self.launch("check")[1], "")  # the cluster was whole again after each case

    def test_a_mount_whose_server_is_off_does_not_block_the_check(self):
        """It blocks whoever touches it, for as long as the server is off. So the probe leaves that to a command, with a time limit."""

        def out_of_time(argv, timeout, **settings):
            raise subprocess.TimeoutExpired(argv, timeout)

        want = {"hcas": [], "peers": [], "image": "", "sircl": ["", ""], "model": fakes.MODEL_DIR, "packs": "", "egress": False}
        self.assertEqual(len(launch.probe.facts(want, self.cluster.home / HEAD)["model"]), len(fakes.CHECKPOINT))
        with mock.patch.object(subprocess, "run", out_of_time):
            self.assertEqual(launch.probe.facts(want, self.cluster.home / HEAD)["model"], [])

    def test_a_rank_that_dies_stops_all(self):
        self.cluster.set("spark-node-d", dies=True, logs="torch.OutOfMemoryError: CUDA out of memory")
        out, why = self.launch("start")
        self.assertIn("spark-node-d:\ntorch.OutOfMemoryError", why)
        self.assertNotIn("ready after", out)
        for name, containers in self.containers().items():
            self.assertEqual(containers, {"spark-ds41f": "Exited (0) 2 hours ago", "ml5-spark": "Exited (137)"}, name)

    def test_a_start_removes_what_a_crash_or_a_power_loss_has_left(self):
        """cluster coordinator has nobody at hand who would do that first. A container that runs is another matter."""
        for name in ("spark-node-b", HEAD):
            self.cluster.set(name, containers={"spark-ds41f": "Exited (0) 2 hours ago", "ml5-spark": "Exited (255) 9 hours ago"})
        out, why = self.launch("start")
        self.assertEqual(why, "", out)
        for name, containers in self.containers().items():
            self.assertEqual(containers, {"spark-ds41f": "Exited (0) 2 hours ago", "ml5-spark": "Up 1 second"}, name)
        self.assertRegex(self.launch("start")[1], r"spark-node-b: container ml5-spark is already there \(Up 1 second\); stop it first")

    def test_a_stop_during_a_start_ends_it(self):
        """The image has the container's name, and `docker inspect` would find that instead."""
        nodes = launch.load_nodes()
        with mock.patch.object(launch, "READY_S", 5):
            self.assertEqual({*launch.wait_until_ready(nodes, "http://198.18.180.1:8010", launch.time.monotonic())}, {*RANKS})

    def test_the_head_waits_for_the_workers_to_start(self):
        self.cluster.set("spark-node-c", run_error="docker: no space left on device")
        _, why = self.launch("start")
        self.assertIn("spark-node-c:\ndocker: no space left on device", why)
        self.assertNotIn(HEAD, [entry["node"] for entry in self.cluster.log() if is_start(entry)])
        self.assertNotIn("Up", json.dumps(self.containers()))

    def test_stop_removes_our_containers_only(self):
        self.launch("start")
        before = len(self.cluster.log())
        for again in ("stopped", "stopped"):
            out, why = self.launch("stop")
            self.assertEqual((out.count(again), why), (4, ""))
        self.assertEqual({tuple(entry["args"]) for entry in self.cluster.log()[before:]}, {("rm", "--force", "ml5-spark")})
        for name, containers in self.containers().items():
            self.assertEqual(containers, {"spark-ds41f": "Exited (0) 2 hours ago"}, name)

    def test_status(self):
        self.cluster.set("spark-node-b", gpu="4242, VLLM::Worker", containers={"ml5-spark": "Up 2 hours"})
        self.cluster.set("spark-node-d", off=True)
        self.cluster.set("spark-node-c", gpu=None)
        lines = self.launch("status")[0].splitlines()
        self.assertRegex(lines[0], "spark-node-a: ml5-spark absent; 116 GiB of memory and 916 GiB of disk free; GPU: idle")
        self.assertRegex(lines[1], "spark-node-b: ml5-spark Up 2 hours; .*GPU: 4242, VLLM::Worker")
        self.assertRegex(lines[2], "spark-node-d: does not answer")
        self.assertRegex(lines[3], "spark-node-c: .*GPU: nvidia-smi does not answer")

    def test_snapshots_need_room_on_the_head(self):
        self.cluster.set(HEAD, disk=200 * 2**30)
        self.assertRegex(self.launch("snapshot")[1], "^spark-node-a: 200 GiB free for the snapshots, 236 needed$")
        self.assertEqual(self.launch("start")[1], "")
        self.launch("stop")
        self.cluster.set(HEAD, disk=916 * 2**30, health_in=3)
        self.assertEqual(self.launch("snapshot")[1], "")
        for entry in [entry for entry in self.cluster.log() if is_start(entry)][-4:]:
            self.assertIn("ML5_SNAPSHOT_CREATE=1\n", entry["stdin"])


class MemoryTest(unittest.TestCase):
    def test_standalone_leaves_room_for_the_head_and_watchdog(self):
        """49 GiB booted on the first try in Wave 1, 58 did not. Whatever is free, one Spark gives its experts 50 at most."""
        for available, expected, more_kv in ((114, 49, 47), (116, 50, 49), (117, 50, 50), (121, 50, 50)):
            plan = launch.memory_plan(1, planned(), available)
            self.assertEqual((plan["experts"], plan["load peak"], plan["guard"]), (expected, 7, 12))
            self.assertLessEqual(sum(plan.values()), available)
            steady = available - sum(v for k, v in plan.items() if k not in ("guard", "load peak"))
            self.assertGreaterEqual(steady - 7, 12)  # the whole allowance for the load's peak stays above the watchdog
            self.assertGreaterEqual(steady - 2.45, 16)  # the single-rank lm_head peak measured on GB10 leaves more than 14 free
            self.assertEqual(launch.memory_plan(1, planned(kv_gib=4), available)["experts"], more_kv)
        self.assertEqual(launch.memory_plan(1, planned(env=[("ML5_EXPERT_GIB", "52")]), 117)["experts"], 52)  # an operator's choice
        self.assertNotIn("load peak", launch.memory_plan(2, planned()))

    def test_disconnected_standalone_ignores_stale_bindable_fabric_address(self):
        with mock.patch.object(launch.socket, "gethostname", return_value=HEAD), mock.patch.object(launch, "is_local", return_value=True):
            for state, expected in (("", "127.0.0.1"), ("1: DOWN", "127.0.0.1"), ("4: ACTIVE", "198.18.180.1")):
                with mock.patch.object(launch.probe, "read", return_value=state):
                    nodes = launch.load_nodes("a")
                    command, env = launch.rank_command(nodes, nodes[0], planned(port=8000))
                    self.assertEqual([command[command.index(flag) + 1] for flag in ("--master-addr", "--host")], [expected] * 2)
                    self.assertEqual(env["VLLM_HOST_IP"], expected)
                    self.assertEqual(command[command.index("--port") + 1], "8000")
                    self.assertEqual(launch.load_nodes("ac")[0]["management_ip"], "198.18.186.1")

    def test_it_all_fits_in_memory(self):
        """An idle node has 116 GiB available, a drive profile reserves at least 12 GiB."""
        for tp, least in ((4, 19), (3, 10), (2, 12), (1, 12)):  # GiB that stay free: with one or two, the experts take what is left
            with self.subTest(tp):
                plan = launch.memory_plan(tp, planned())
                actual = launch.memory_plan(tp, planned(), available=116)
                self.assertGreaterEqual(116 - (sum(actual.values()) - actual["guard"]), least)
                self.assertEqual(plan["guard"], {4: 14, 3: 6, 2: 12, 1: 12}[tp])
                self.assertGreaterEqual(plan["KV cache"], {4: 16, 3: 4}.get(tp, 2))
                if tp < 3:  # the experts get whatever is left, up to one Spark's cap, and no more than there are
                    left = launch.USABLE_GIB + launch.DRIVE_GUARD_GIB - sum(plan.values()) + plan["experts"]
                    self.assertEqual(plan["experts"], min(left, launch.EXPERT_CAP_GIB.get(tp, left)))
                    # Below the cap, each GiB that is not free is a GiB less for the experts.
                    less = launch.memory_plan(tp, planned(), available=sum(plan.values()) - plan["experts"] + left - 4)
                    self.assertEqual(less["experts"], left - 4)
                    self.assertEqual(launch.memory_plan(tp, planned(), available=121), plan)
                    self.assertEqual(launch.memory_plan(tp, planned(env=[("ML5_EXPERT_GIB", "50.5")]))["experts"], 50.5)

    def test_the_plan_for_experts_is_enough_for_the_pager(self):
        """Its slots and buffers, from the sizes of the records. A step of 12 tokens may need 120 experts, and the pager wants as many slots."""
        for tp, expected in ((2, 330), (1, 116)):
            record = -(-2 * 7168 / tp * 1536 * 17 / 32 // 4096) * 4096
            for available in (60, launch.USABLE_GIB + launch.DRIVE_GUARD_GIB):  # the least it plans with, and what a free node has
                budget = launch.memory_plan(tp, planned(), available)["experts"]
                buffers = pager.staging_buffers(int(launch.STAGING_GIB[tp] * 2**30 // record))
                slots = int((budget * 2**30 - (buffers + 2 * pager.WAVE) * record) / (37 * record))
                self.assertGreaterEqual(slots, launch.STEP_TOKENS[tp] * 10, (tp, available))
                self.assertGreater(launch.STAGING_GIB[tp] * 2**30 // record, pager.STEP_BUFFERS + pager.WAVE)
            print(f"{tp} Sparks: {budget:.0f} GiB for experts, {slots} of 512 in each layer")
            self.assertEqual(slots, expected)
            # Retain the original TP2 capacity check on the explicit 71 GiB control.
            if tp == 2:
                control = launch.memory_plan(2, planned(env=[("ML5_EXPERT_GIB", "71")]))["experts"]
                self.assertEqual((control * 2**30 // record - buffers - 2 * pager.WAVE) // 37, 344)

    def test_the_plan_covers_the_weights_of_this_model(self):
        """GiB of weights per rank of four, from the model's own dimensions and the formats the launcher selects."""
        p = json.loads((ROOT / "tests/fixtures/params.json").read_text())
        moe, gdp, dim, vocab = p["moe"], p["gdp"], p["dim"], p["vocab_size"]
        pattern = p["hybrid_layer_pattern"]
        mxfp4, mxfp8 = 4.25 / 8, 8.25 / 8  # bytes per weight, with the block scales
        latent, hidden = moe["expert_latent_dim"], moe["expert_hidden_dim"]
        block_moe = moe["num_experts"] * 2 * latent * hidden * mxfp4 / 4  # each rank holds a quarter of every expert
        block_moe += 2 * latent * dim * mxfp8 + moe["num_experts"] * dim * 2  # projections and the router, on each rank
        block_moe += 2 * dim * hidden * moe["num_shared_experts"] * mxfp8 / 4
        qk, v = gdp["n_qk_heads"] * gdp["qk_head_dim"], gdp["n_v_heads"] * gdp["v_head_dim"]
        block_gdp = (2 * qk + 2 * v + v) * dim * mxfp8 / 4
        block_mqa = (p["n_heads"] * p["head_dim"] * 2 + 2 * p["head_dim"] * 4) * dim * mxfp8 / 4
        block_dense = 2 * dim * p["hidden_dim"] * mxfp8 / 4
        total = (pattern.count("E") + p["mtp"]["n_layers"]) * block_moe + pattern.count("M") * block_gdp
        total += (pattern.count("*") + p["mtp"]["n_layers"]) * block_mqa + pattern.count("-") * block_dense
        total += vocab * dim / 4 * (2 + 1.51 + 4.25 / 8)  # embeddings in BF16, BF12 head, the draft head in NVFP4
        vision = p["vision_encoder"]
        total += vision["num_hidden_layers"] * (4 * vision["hidden_size"] ** 2 + 3 * vision["hidden_size"] * vision["intermediate_size"]) * 2 / 4
        weights = total / 2**30
        plan = launch.memory_plan(4, planned())
        self.assertTrue(plan["weights"] + plan["experts"] - 4 < weights <= plan["weights"] + plan["experts"], weights)

    def test_the_guard_kills_vllm_before_the_node_is_out_of_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "patches.sha256").write_text("0123abcd  -\n")
            script = (ROOT / "entrypoint.sh").read_text()
            for path in ("/proc/meminfo", "/opt/ml5/patches.sha256"):
                self.assertEqual(script.count(path), 1)
                script = script.replace(path, str(home / Path(path).name))
            (home / "entrypoint.sh").write_text(script.replace("sleep 1", "sleep 0.05"))
            (home / "vllm").write_text('#!/bin/bash\necho "$ML5_PATCHES_REVISION $*"\nexec sleep 0.6\n')
            (home / "vllm").chmod(0o755)
            for free, expected in ((11, 0), (9, -9)):
                with self.subTest(free=free):
                    (home / "meminfo").write_text(f"MemTotal: 127535000 kB\nMemAvailable: {free * 2**20} kB\nBuffers: 1 kB\n")
                    with open(home / "out", "w") as out, open(home / "err", "w") as err:  # a pipe would wait for the guard too
                        done = subprocess.run(
                            ["bash", home / "entrypoint.sh", "/model", "--node-rank", "2"], stdout=out, stderr=err, timeout=30,
                            env={**os.environ, "PATH": f"{home}:{os.environ['PATH']}", "ML5_MIN_FREE_GIB": "10"},
                        )  # fmt: skip
                    self.assertEqual(done.returncode, expected)
                    self.assertEqual((home / "out").read_text(), "0123abcd serve /model --node-rank 2\n")
                    self.assertEqual("only 9216 MiB of memory left" in (home / "err").read_text(), free == 9)
            (home / "python3").write_text('#!/bin/bash\necho "$ML5_PATCHES_REVISION $*"\n')  # the packs carry the same revision
            (home / "python3").chmod(0o755)
            (home / "meminfo").write_text(f"MemAvailable: {11 * 2**20} kB\n")
            with open(home / "out", "w") as out:
                subprocess.run(["bash", home / "entrypoint.sh", "pack", "/model", "/packs", "--tp", "2"], stdout=out, stderr=subprocess.DEVNULL, timeout=30,
                               env={**os.environ, "PATH": f"{home}:{os.environ['PATH']}"})  # fmt: skip
            self.assertEqual((home / "out").read_text(), "0123abcd -m ml5_spark.experts /model /packs --tp 2\n")


if __name__ == "__main__":
    unittest.main()
