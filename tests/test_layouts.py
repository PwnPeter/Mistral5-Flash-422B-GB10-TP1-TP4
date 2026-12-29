"""Every choice of nodes that launch.sh has, started on the pretend Sparks of nodes-ring4.example.json."""

import json
import shlex
import socket
import unittest
from unittest import mock

import fakes
from test_launch import CABLES, HEAD, LAYOUTS, NAMES, WIFI, Case, launch, option

from sparknet.nccl import profiles
from sparknet.topology import render

TRANSPORT = {4: "oneshot-ring4", 3: "oneshot-chain3", 2: "oneshot-direct"}
DS41F = {"spark-ds41f": "Exited (0) 2 hours ago"}


def cables(letters: str) -> dict[str, dict[str, tuple[int, int]]]:
    """Whom each node reaches directly, and the networks of that cable's two rails."""
    return {a: {b: nets for pair, nets in CABLES.items() for b in pair - {a} if a in pair and b in letters} for a in letters}


class LayoutTest(Case):
    """One test per layout: they take their time, with every command of the launcher run for real."""

    def check_layout(self, options: str) -> None:
        ranks = LAYOUTS[options]
        letters, names, tp = [*ranks], [NAMES[letter] for letter in ranks], len(ranks)
        if tp == 3:
            self.cluster.cabled(*names)
        if tp < 3:
            self.cluster.packed(tp, *names)
        out, why = self.launch("start", *options.split())
        self.assertEqual(why, "", out)
        self.assertIn(f"http://{ranks[letters[0]]}:8010/v1", out)

        # The chosen nodes run it, and nobody has asked the others for anything.
        for name, containers in self.containers().items():
            self.assertEqual(containers, DS41F | ({"ml5-spark": "Up 1 second"} if name in names else {}), name)
        self.assertLessEqual({entry["node"] for entry in self.cluster.log()}, {*names})
        logins = {entry["args"][-2] for entry in self.cluster.log("ssh")}
        self.assertEqual(logins, {f"spark@spark-{letter}-fabric" for letter in letters if NAMES[letter] != HEAD})

        starts, reach = self.starts(), cables("".join(letters))
        absent = {fakes.address(node, hca) for node in fakes.NODES if node["name"] not in names for hca in node["roce_subnets"]}
        for rank, letter in enumerate(letters):
            (node,) = (node for node in fakes.NODES if node["name"] == NAMES[letter])
            command, environment = starts[NAMES[letter]]
            with self.subTest(options, rank=rank):
                self.assertEqual([option(command, f"--{name}") for name in ("tensor-parallel-size", "nnodes", "node-rank")], [str(tp), str(tp), str(rank)])
                self.assertEqual((option(command, "--master-addr"), environment["VLLM_HOST_IP"]), (ranks[letters[0]], ranks[letter]))
                self.assertEqual(("--headless" in command, "--host" in command), (rank > 0, rank == 0))
                text = json.dumps([command, environment])
                self.assertIsNone(WIFI.search(text))
                self.assertEqual({address for address in absent if address in text}, set())
                # Only the ports of its cables to the others, each with both rails.
                hcas = {hca: net for hca, net in node["roce_subnets"].items() if int(net.split(".")[2]) in {n for nets in reach[letter].values() for n in nets}}
                self.assertEqual(len(hcas), 2 * min(tp - 1, len(reach[letter])))
                if tp == 1:
                    self.assertEqual([name for name in environment if name.startswith(("SPARKNET", "NCCL", "NET_SIRCL", "GLOO"))], [])
                    continue
                self.assertEqual(json.loads(environment["SPARKNET_ROCE_SUBNETS"]), hcas)
                neighbours = json.loads(environment["SPARKNET_ROCE_PEER_HCAS"])
                self.assertEqual({letters[int(peer)]: {int(hcas[hca].split(".")[2]) for hca in rails} for peer, rails in neighbours.items()},
                                 {other: {*nets} for other, nets in reach[letter].items()})  # fmt: skip
                self.assertEqual(render.environment_problems(environment, TRANSPORT[tp], tp), [])
                self.assertEqual(profiles.problems(environment, node_count=tp), [])
                self.assertFalse({"NCCL_IB_GID_INDEX", "SPARKNET_ROCE_GID_INDEX"} & {*environment})
                (hca,) = (hca for hca in hcas if fakes.address(node, hca) == ranks[letter])
                interface = hca.replace("roce", "en").replace("f0", "f0np0").replace("f1", "f1np1")
                self.assertEqual((environment["GLOO_SOCKET_IFNAME"], environment["NCCL_SOCKET_IFNAME"]), (interface, f"={interface}"))
                devices = environment["NET_SIRCL_HCA" if tp == 3 else "NCCL_IB_HCA"].removeprefix("=").split(",")
                self.assertEqual({*devices}, {*hcas})

        self.assertEqual(self.launch("stop", *options.split()), ("".join(f"{name}: stopped\n" for name in names), ""))
        self.assertEqual({*map(json.dumps, self.containers().values())}, {json.dumps(DS41F)})

    def test_the_layouts_are_those_of_the_cables(self):
        """All rings, chains and pairs that the four cables allow, and a node with enough disk for all experts."""
        chains = {option.split()[-1]: "".join(ranks) for option, ranks in LAYOUTS.items() if "--chain" in option}
        self.assertEqual(chains, {name: name for name in launch.CHAINS})
        for name in launch.CHAINS:
            reach = cables(name)
            self.assertEqual([len(reach[letter]) for letter in name], [1, 2, 1])  # and no cable joins the ends
        self.assertEqual({frozenset(pair) for pair in launch.PAIRS}, {*CABLES})
        for pair in launch.PAIRS:
            self.assertEqual("".join(LAYOUTS[f"--tp 2 --pair {pair}"]), pair)  # as with a chain, the first has rank 0 and the API

    def test_one_choice_implies_the_other(self):
        for options, ranks in LAYOUTS.items():
            for words in {options, options.split(" ", 2)[-1]} - {"4"}:
                nodes = mock.Mock()
                with mock.patch.object(launch, "status", nodes):
                    self.assertEqual(self.launch("status", *words.split()), ("", ""))
                self.assertEqual([node["name"] for node in nodes.call_args[0][0]], [NAMES[letter] for letter in ranks], words)
        for wrong in ("--tp 4 --chain abd", "--tp 3 --pair ab", "--tp 2 --host spark-node-a", "--chain abd --pair ab"):
            self.assertIn("--chain is for --tp 3, --pair for --tp 2 and --host for --tp 1", self.launch("status", *wrong.split())[0])
        self.assertIn("invalid choice: 'adb'", self.launch("status", "--chain", "adb")[0])  # there is no cable from A to D
        self.assertRegex(self.launch("status", "--host", "spark-node-e")[1], "nodes-ring4.example.json has no node spark-node-e")
        with mock.patch.object(launch, "start") as start:
            self.assertIn("usage: launch.sh", self.launch()[0])
            start.assert_not_called()
            self.launch("--tp", "3", "--chain", "bdc")  # a choice of nodes alone starts them
            start.assert_called_once()


for _options in LAYOUTS:
    setattr(LayoutTest, f"test_{_options.replace('--', '').replace(' ', '_').replace('-', '_')}", lambda self, options=_options: self.check_layout(options))


class ChainTest(Case):
    chain = "--tp", "3", "--chain", "abd"
    names = tuple(NAMES[letter] for letter in "abd")

    def test_nccl_gets_net_sircl(self):
        self.cluster.cabled(*self.names)
        out, why = self.launch("fabric", *self.chain)
        self.assertEqual(why, "", out)
        self.assertEqual(self.launch("start", *self.chain)[1], "")
        tested = {entry["node"]: entry["args"] for entry in self.cluster.log() if "sparknet.probe.collectives" in entry["args"]}
        for position, name in enumerate(self.names):
            command, environment = self.starts()[name]
            self.assertEqual(option(tested[name], "--transport"), "oneshot-chain3")
            self.assertEqual(environment["NCCL_NET_PLUGIN"], "/opt/net-sircl/lib/libnccl-net-sircl.so")
            self.assertEqual((environment["NCCL_NET"], environment["NCCL_ALGO"]), ("sircl", "Ring"))
            self.assertEqual((environment["NET_SIRCL_POSITION"], environment["NET_SIRCL_OOB_ADDR"]), (str(position), environment["VLLM_HOST_IP"]))
            for path in ("/opt/net-sircl", environment["NET_SIRCL_TOPOLOGY"]):
                mount = f"--mount=type=bind,src={path},dst={path},readonly"
                self.assertIn(mount, command)
                self.assertIn(mount, tested[name])
            for setting in ("NCCL_NET=sircl", f"NET_SIRCL_POSITION={position}", f"NET_SIRCL_OOB_ADDR={environment['VLLM_HOST_IP']}"):
                self.assertIn(setting, tested[name])

    def test_without_relays_nccl_uses_tcp(self):
        """On all three, whichever has none. The sums of a decode step do not notice: the middle node's CPU relays those."""
        for broken in self.names:
            with self.subTest(broken):
                self.cluster.cabled(*self.names)
                self.cluster.write(broken, "run/fabric-table/relay-state.json", "")  # as after a reboot
                out, why = self.launch("start", *self.chain)
                self.assertEqual(why, "", out)
                self.assertRegex(out, f"(?m)^{broken}: net-sircl has no relays here\nNCCL uses TCP on all three nodes instead")
                for command, environment in self.starts().values():
                    self.assertEqual((environment["NCCL_NET"], environment["NCCL_NET_PLUGIN"]), ("Socket", "none"))
                    self.assertEqual(environment["SPARKNET_ROCE_TOPOLOGY"], "chain3")
                    self.assertNotIn("--mount", " ".join(command))
                self.launch("stop", *self.chain)

    def test_a_node_that_starts_alone_decides_for_itself(self):
        """The ranks then agree before NCCL starts: tests/test_agreement.py."""
        self.cluster.cabled(*self.names)
        self.cluster.write(self.names[2], "run/fabric-table/relay-state.json", "")
        for name in self.names:
            with self.on_node(name):
                self.assertEqual(self.launch("start", "--local", *self.chain)[1], "")
        self.assertEqual([self.starts()[name][1]["NCCL_NET"] for name in self.names], ["sircl", "sircl", "Socket"])

    def test_what_a_chain_needs(self):
        """With `-e NCCL_NET=sircl` that includes the relays: a benchmark should not run without them unnoticed."""
        (a, b, d), write = self.names, self.cluster.write
        cases = {
            "no plugin": (lambda: (self.cluster.home / a / "opt/net-sircl/lib/libnccl-net-sircl.so").unlink(),
                          f"^{a}: no /opt/net-sircl/lib/libnccl-net-sircl.so$"),
            "no cabling file": (lambda: write(b, "etc/net-sircl.topology", ""),
                                f"^{b}: /etc/net-sircl.topology does not say `hosts {a} {b} {d}` and `cabling path`$"),
            "a third cable": (lambda: write(b, "etc/net-sircl.topology", f"hosts {a} {b} {d}\ncabling ring\n"), f"^{b}: .* does not say .* `cabling path`$"),
            "another chain": (lambda: self.cluster.cabled(NAMES["c"], a, b),
                              f"^{a}: /etc/net-sircl.topology is for {NAMES['c']} {a} {b}, not {a} {b} {d}\n"
                              f"{a}: net-sircl's relays are installed for position 1 of path:0-1-2, not 0 of path:0-1-2\n"
                              f"{b}: /etc/net-sircl.topology is for .*\n{b}: net-sircl's relays are installed for position 2 .*$"),
            "no relays": (lambda: write(b, "run/fabric-table/relay-state.json", ""),  # as after a reboot
                          f"^{b}: net-sircl has no relays here$"),
            "a closed ring": (lambda: write(d, "run/fabric-table/relay-state.json", '{"position": 2, "group": "ring:0-1-2-3"}'),
                              f"^{d}: net-sircl's relays are installed for position 2 of ring:0-1-2-3, not 2 of path:0-1-2$"),
            "no forwarding": (lambda: write(b, "proc/sys/net/ipv4/ip_forward", "0\n"),
                              f"^{b}: net.ipv4.ip_forward is off, and the other two reach each other only through this node$"),
            "a detour": (lambda: self.cluster.set(d, routes=self.cluster.state(d)["routes"] | {"198.18.180.1": "198.18.184.3"}),
                         f"^{d}: packets to 198.18.180.1 would leave from 198.18.184.3, not over a ConnectX-7 cable between these nodes$"),
        }  # fmt: skip
        good = {name: self.cluster.state(name) for name in self.names}
        for name, (damage, reason) in cases.items():
            with self.subTest(name):
                self.cluster.cabled(*self.names)
                damage()
                self.assertRegex(self.launch("start", *self.chain, "-e", "NCCL_NET=sircl")[1], reason)
                for node, state in good.items():
                    self.cluster.set(node, **state)
                    write(node, "proc/sys/net/ipv4/ip_forward", "1\n")
                    write(node, "opt/net-sircl/lib/libnccl-net-sircl.so", "")
        self.assertEqual(self.starts(), {})

    def test_nodes_may_have_other_names_in_the_cabling_file(self):
        self.cluster.cabled(*self.names)
        for name in self.names:
            self.cluster.write(name, "etc/net-sircl.topology", "hosts spark-1 spark-2 spark-3  # as `hostname` says\ncabling path\n")
        self.assertEqual(self.launch("check", *self.chain)[1], "")

    def test_nccl_can_do_without_net_sircl(self):
        """Over TCP, through the middle node: slow, but it needs no relays."""
        for name in self.names:
            (self.cluster.home / name / "opt/net-sircl/lib/libnccl-net-sircl.so").unlink()
        out, why = self.launch("start", *self.chain, "-e", "NCCL_NET=Socket", "-e", "NCCL_NET_PLUGIN=none")
        self.assertEqual(why, "", out)
        for command, environment in self.starts().values():
            self.assertEqual((environment["NCCL_NET"], environment["NCCL_NET_PLUGIN"]), ("Socket", "none"))
            self.assertNotIn("--mount", " ".join(command))


class DriveTest(Case):
    """One and two nodes, with their experts on a drive."""

    def test_print_exposes_only_step_counts(self):
        for choice, count in (("--tp 1 --host a", 8), ("--tp 2 --pair ab", 12)):
            out, why = self.launch("print", *choice.split(), "-e", "TEST_STEP_TOKENS=3",
                                   "-e", "API_TOKEN_STEP_TOKENS=private", "-e", "REFRESH_TOKEN=private")
            self.assertEqual(why, "", out)
            self.assertIn(f"ML5_PAGER_STEP_TOKENS={count}\n", out)
            self.assertIn("TEST_STEP_TOKENS=3\n", out)
            self.assertNotIn("private", out)
        self.assertIn("8-token pager", self.launch("--print", "--host", "a", "--mtp", "2")[1])

    def test_the_experts_get_the_memory_that_is_left(self):
        d, c = NAMES["d"], NAMES["c"]
        self.cluster.packed(2, d, c)
        # Both ranks pay the additional prefill reserve on the less free node.
        for free, budget in ((112, 64), (114, 66), (116, 68)):
            self.cluster.memory(c, free)
            out, why = self.launch("start", "--pair", "dc")
            self.assertEqual(why, "", out)
            self.assertIn(f"{d}: ready, 116 GiB of memory, control on enp1s0f0np0, {budget} GiB of it for experts, no Internet", out)
            for name in (d, c):
                gib = f"{budget}.0"
                command, environment = self.starts()[name]
                volumes = [arg.removeprefix("--volume=") for arg in command if arg.startswith("--volume=")]
                self.assertEqual(volumes, [f"{fakes.MODEL_DIR}:/model:ro", "ml5-spark-cache:/cache", f"{fakes.MODEL_DIR}/ml5-ranks:/packs:ro"])  # nothing heavy is stored here
                self.assertEqual({key: environment[key] for key in environment if key.startswith("ML5_EXPERT")},
                                 {"ML5_EXPERT_STORE": "/packs", "ML5_EXPERT_GIB": gib, "ML5_EXPERT_STAGING_GIB": "1"})  # fmt: skip
            self.assertEqual(self.launch("stop", "--pair", "dc")[1], "")

    def test_a_start_needs_the_packs(self):
        """Of its own rank and its own number of nodes."""
        c, a = NAMES["c"], NAMES["a"]
        self.cluster.packed(1, c, a)
        lacks = "no packed experts for --tp 2 in {}: write them once with `launch.sh pack --tp 2`, on the node that has this directory on its own drive"
        self.assertEqual(self.launch("start", "--pair", "ca")[1].splitlines(), [f"{name}: {lacks.format(f'{fakes.MODEL_DIR}/ml5-ranks')}" for name in (c, a)])
        self.cluster.packed(2, c, a, directory="/fast/packs")
        self.assertEqual(self.launch("check", "--pair", "ca", "--packs", "/fast/packs")[1], "")
        self.cluster.memory(a, 90)
        self.assertRegex(self.launch("start", "--host", a)[1], f"^{a}: 90 GiB of memory available, 103 needed: ")
        self.assertEqual(self.starts(), {})

    def test_small_drives_only_read_packs(self):
        for letter in "cd":
            with self.on_node(NAMES[letter]):
                self.assertIn("on A or B only", self.launch("pack", "--pair", "dc")[1])
                self.assertIn("on A or B only", self.launch("snapshot", "--pair", "dc")[0])
                self.assertIn("TP1 requires A or B", self.launch("start", "--host", NAMES[letter])[0])
        self.assertEqual(self.cluster.log(), [])

    def test_v2_common_checkpoint_is_read_only_on_both_profiles(self):
        for tp in (1, 2):
            for rank, name in enumerate((HEAD, NAMES["b"])[:tp]):
                model = self.cluster.model(name)
                for f in model.glob("consolidated*.safetensors"):
                    f.unlink()
                for file in ("experts.json", "consolidated.safetensors", f"experts-{rank}.bin"):
                    (model / file).touch()
                with self.on_node(name):
                    self.assertEqual(self.launch("--local", "--tp", str(tp), "--port", "8000")[1], "")
                    cmd, env = self.starts()[name]
                    self.assertIn("--enforce-eager", cmd)
                    self.assertIn(f"--volume={fakes.MODEL_DIR}:/model:ro", cmd)
                    self.assertNotIn("--enable-dbo", cmd)
                    self.assertEqual((env["ML5_MIN_FREE_GIB"], env["ASTRA_STREAM_DIR"]), ("12", "/model"))
                    self.assertNotIn("ML5_EXPERT_STORE", env)
                    self.assertNotIn("ML5_SNAPSHOT_DIR", env)
                    self.assertNotIn("ASTRA_STREAM_COMPACT", env)
                    self.assertEqual(option(cmd, "--max-num-batched-tokens"), "8192")
                    self.launch("stop", "--local", "--tp", str(tp))
                    self.cluster.memory(name, 108)
                    self.assertEqual(self.launch("--local", "--tp", str(tp), "--port", "8000")[1], "")
                    self.assertEqual(self.starts()[name][1]["ASTRA_STREAM_COMPACT"], "1")
                    self.launch("stop", "--local", "--tp", str(tp))
                    self.cluster.memory(name, 116)
        self.assertEqual(self.cluster.log("ssh"), [])

    def test_packing(self):
        """In a container without a network, that can write to the packs and to nothing else."""
        self.assertEqual(self.launch("pack", "--tp", "2")[1], "")
        self.assertEqual(self.launch("pack", "--tp", "1", "--packs", "/fast/packs")[1], "")
        both, one = [entry["args"] for entry in self.cluster.log() if "pack" in entry["args"]]
        for command, volume, tp in ((both, f"{fakes.MODEL_DIR}/ml5-ranks:/packs", "2"), (one, "/fast/packs:/packs", "1")):
            self.assertEqual(command[-6:], ["ml5-spark:latest", "pack", "/model", "/packs", "--tp", tp])
            self.assertEqual([arg.removeprefix("--volume=") for arg in command if arg.startswith("--volume=")], [f"{fakes.MODEL_DIR}:/model:ro", volume])
            self.assertEqual((option(command, "--network"), option(command, "--cgroup-parent")), ("none", "llmcluster.slice"))
            self.assertIn("--rm", command)
        self.assertEqual(self.cluster.log("ssh"), [])
        self.cluster.set(HEAD, pack_fails=1)
        self.assertEqual(self.launch("pack", "--tp", "2")[1], "1")
        self.cluster.set(HEAD, gpu="4242, VLLM::Worker")
        self.assertEqual(self.launch("pack", "--tp", "2")[1], f"{HEAD}: the GPU is in use: 4242, VLLM::Worker")
        self.assertIn("four and three nodes hold all experts in memory", self.launch("pack", "--tp", "4")[0])
        with self.on_node(NAMES["c"]):
            self.assertIn("this node is not one of spark-node-a, spark-node-b", self.launch("pack", "--tp", "2")[1])

    def test_only_a_node_with_the_checkpoint_on_its_drive_saves_snapshots(self):
        self.cluster.packed(2, *(NAMES[letter] for letter in "abd"))
        _, why = self.launch("snapshot", "--pair", "bd")
        self.assertRegex(why, f"^{NAMES['b']}: cannot write to {fakes.MODEL_DIR}: save the snapshots from a node that has it on its own drive")
        self.assertEqual(self.launch("snapshot", "--pair", "ab")[1], "")
        self.assertEqual({environment.get("ML5_SNAPSHOT_CREATE") for _, environment in self.starts().values()}, {"1"})

    def test_a_node_without_cables(self):
        """Its port may have lost the address with the cable. The API is then on the loopback address."""
        self.cluster.packed(1, HEAD)
        with mock.patch.object(socket, "gethostname", lambda: HEAD), mock.patch.object(launch, "is_local", lambda node: node["management_ip"] == "127.0.0.1"):
            out, why = self.launch("start", "--host", HEAD)
        self.assertEqual(why, "", out)
        self.assertIn("http://127.0.0.1:8010/v1", out)
        command, environment = self.starts()[HEAD]
        self.assertEqual((option(command, "--host"), environment["VLLM_HOST_IP"]), ("127.0.0.1", "127.0.0.1"))
        self.assertEqual(self.launch("fabric", "--host", HEAD)[1], "one node has no cables to test")


class LocalTest(Case):
    """How cluster coordinator starts the ranks: with the same line on every node, and no ssh between them."""

    def test_the_same_line_on_every_node_starts_what_a_start_from_the_head_does(self):
        for options in ("--tp 4", "--tp 3 --chain bdc", "--tp 2 --pair dc", "--tp 1 --host spark-node-b"):
            letters = LAYOUTS[options]
            names, line = [NAMES[letter] for letter in letters], ("--port", "8000", *options.split())
            self.cluster.cabled(*names)
            self.cluster.packed(len(names), *names)
            with self.subTest(options):
                with mock.patch.dict(launch.os.environ, VLLM_API_KEY="sesame"):
                    self.assertEqual(self.launch("start", *line)[1], "")
                    from_the_head = self.starts()
                    self.launch("stop", *line)
                    logged = len(self.cluster.log("ssh"))
                    for rank, (letter, address) in reversed([*enumerate(letters.items())]):  # in any order
                        with self.on_node(NAMES[letter]):
                            out, why = self.launch("start", "--local", *line)
                            self.assertEqual(why, "", out)
                            self.assertIn(f"rank {rank} of {len(letters)} has started; the API will be at http://{letters[names[0].split('-')[-1]]}:8000/v1", out)
                self.assertEqual(self.starts(), from_the_head)
                self.assertEqual(len(self.cluster.log("ssh")), logged)
                self.assertEqual(option(self.starts()[names[0]][0], "--port"), "8000")
                for name in names:
                    with self.on_node(name):
                        self.assertRegex(self.launch("status", "--local", *line)[0], f"^{name}: ml5-spark Up 1 second; .*\n$")
                        self.assertEqual(self.launch("stop", "--local", *line), (f"{name}: stopped\n", ""))
                self.assertEqual(len(self.cluster.log("ssh")), logged)

    def test_print_shows_what_a_start_would_run_here_and_now(self):
        """If cluster coordinator runs Docker itself: with the network interface, the way NCCL takes, and the memory for experts."""
        self.cluster.cabled(*(NAMES[letter] for letter in "bdc"))
        self.cluster.write(NAMES["d"], "run/fabric-table/relay-state.json", "")
        self.cluster.packed(2, NAMES["d"], NAMES["c"])
        self.cluster.memory(NAMES["c"], 114)
        with mock.patch.dict(launch.os.environ, VLLM_API_KEY="sesame"):
            for options in ("--tp 4", "--tp 3 --chain bdc", "--tp 2 --pair dc"):
                line = ("--local", "--port", "8000", *options.split())
                for letter in LAYOUTS[options]:
                    with self.subTest(options, node=letter), self.on_node(NAMES[letter]):
                        shown, why = self.launch("print", *line)
                        self.assertEqual(why, "", shown)
                        self.assertEqual(self.launch("start", *line)[1], "")
                        command, environment = self.starts()[NAMES[letter]]
                        *settings, last = [text for text in shown.splitlines() if text and not text.startswith("#")][-1 - len(environment):]
                        self.assertEqual(shlex.split(last), ["docker", *command])
                        self.assertEqual(dict(text.split("=", 1) for text in settings), environment | {key: "<set>" for key in environment if key == "VLLM_API_KEY"})
                        self.launch("stop", *line)
        self.assertEqual(self.cluster.log("ssh"), [])

    def test_what_takes_all_nodes_is_not_for_one_alone(self):
        for command in ("fabric", "push"):
            self.assertIn(f"{command} reaches the other nodes over ssh", self.launch(command, "--local", "--tp", "4")[0])
        self.assertEqual(self.cluster.log("ssh"), [])

    def test_a_node_that_is_not_chosen_starts_nothing(self):
        with self.on_node(NAMES["a"]):
            self.assertIn("this node is not one of spark-node-b, spark-node-d, spark-node-c", self.launch("start", "--local", "--chain", "bdc")[1])
        self.assertEqual(self.starts(), {})

    def test_a_node_checks_itself_only(self):
        """The others may not even be there yet."""
        self.cluster.set(NAMES["d"], off=True)
        with self.on_node(NAMES["b"]):
            self.assertEqual(self.launch("check", "--local", "--tp", "4")[1], "")
            self.cluster.memory(NAMES["b"], 90)
            self.assertRegex(self.launch("start", "--local", "--tp", "4")[1], "^spark-node-b: 90 GiB of memory available")
        self.assertEqual({entry["node"] for entry in self.cluster.log()}, {NAMES["b"]})


class CopyTest(Case):
    def test_the_image_goes_from_this_node_to_the_chosen_ones(self):
        image = self.cluster.state(HEAD)["images"]["sha256:p8"]
        self.cluster.write("", "registry.json", json.dumps({f"127.0.0.1:15000/ml5-spark:p{i}": image for i in range(1, 9)}))
        for options, others in (("--chain cab", "cb"), ("--chain bdc", "bdc"), ("--pair ab", "b"), ("--host spark-node-a", "")):
            before = len(self.cluster.log())
            self.assertEqual(self.launch("push", *options.split())[1], "", options)
            pulls = [entry["node"] for entry in self.cluster.log()[before:] if entry["args"][0] == "pull"]
            self.assertEqual({*pulls}, {NAMES[letter] for letter in others}, options)


if __name__ == "__main__":
    unittest.main()
