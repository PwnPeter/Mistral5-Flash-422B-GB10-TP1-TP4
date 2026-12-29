"""TP3's collectives on three nodes and two cables, by the production sources, as in test_ring4.py:
does the middle node relay everything the two ends have for each other, and do all ranks agree?
"""

import ctypes
import json
import re
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

import torch
from test_ring4 import BF16, SLOT, SPARKNET, address, build_rank, received, simulate, updates

from sparknet.nccl import profiles
from sparknet.oneshot.runtime import _resolve_hca_topology
from sparknet.topology.nodes import problems, subset
from sparknet.topology.render import environment_problems, node_environment
from sparknet.transport.base import Geometry

CHAIN = "oneshot-chain3"
RANKS = range(3)
RING = json.loads((SPARKNET.parent.parent / "nodes-ring4.example.json").read_text())
A, B, C, D = (next(n["name"] for n in RING["nodes"] if n["name"].startswith(f"gb10-{x}-")) for x in "abcd")
CHAINS = {"abd": (A, B, D), "cab": (C, A, B), "bdc": (B, D, C), "dca": (D, C, A)}


class Chain3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        with ThreadPoolExecutor() as pool:
            cls.ranks = list(pool.map(lambda r: build_rank(r, cls.tmp.name, world=3), RANKS))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_all_ranks_hold_the_same_bits(self):
        """And they are those of a float32 sum in rank order, rounded once: what the middle node alone
        would compute and send back, without waiting for its GPU."""
        for seq in (6, 7):
            inputs = updates(4, seq, world=3)
            want = (inputs[0].float() + inputs[1].float() + inputs[2].float()).to(BF16)
            for rank, code in enumerate(self.ranks):
                region, out = received(inputs, seq), torch.zeros_like(inputs[rank])
                region[rank] = 0xFF  # its own data comes from its input, never from here
                code.all_reduce(address(inputs[rank]), address(region), ctypes.c_longlong(SLOT), seq, address(out), out.numel() // 8)
                self.assertTrue(torch.equal(out.view(torch.int16), want.view(torch.int16)), (seq, rank))

    def test_gather_concatenates_in_rank_order(self):
        g = torch.Generator().manual_seed(3)
        shards = [torch.randint(-(2**31), 2**31, (3, 64), generator=g, dtype=torch.int64).to(torch.int32) for _ in RANKS]
        for seq in (2, 3):
            for rank, code in enumerate(self.ranks):
                out, send = torch.zeros(3, 192, dtype=torch.int32), torch.zeros(3, 64, dtype=torch.int32)
                code.all_gather(
                    address(shards[rank]), address(send), address(received(shards, seq)), ctypes.c_longlong(SLOT), seq,
                    address(out), 3 * 16, 16,
                )  # fmt: skip
                self.assertTrue(torch.equal(out, torch.cat(shards, 1)))

    def test_no_message_between_the_ends(self):
        """The proxy's simulation on a chain: every collective completes with the right bytes, ranks 0
        and 2 have no queue pair, and nothing is ever sent between them."""
        done = simulate(self.tmp.name, "chain3")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stdout, "^PASS: chain3, 0 messages between ranks 0 and 2; ")
        cables = [int(n) for n in re.search(r"; (\d+), (\d+), (\d+), (\d+) over the cables", done.stdout).groups()]
        self.assertTrue(all(n > 10_000 for n in cables), cables)

    def test_routes_follow_the_two_cables(self):
        for name, nodes in CHAINS.items():
            chain = subset(RING, list(nodes), CHAIN)
            self.assertEqual([n["name"] for n in chain["nodes"]], list(nodes))
            self.assertEqual([sorted(n["roce_peer_hcas"]) for n in chain["nodes"]], [["1"], ["0", "2"], ["1"]], name)
            for node in chain["nodes"]:
                routes = {int(p): hcas for p, hcas in node["roce_peer_hcas"].items()}
                hcas, by_peer, stripes = _resolve_hca_topology(
                    world_size=3, rank=node["rank"], hca_names=None, peer_hca_names=routes, topology="chain3")  # fmt: skip
                self.assertEqual((len(hcas), stripes), (4 if node["rank"] == 1 else 2, 2))
                self.assertEqual(len(by_peer[2 - node["rank"]]), 0)  # no route between the ends
                env = profiles.environment("tp3-chain") | node_environment(chain, node, transport=CHAIN)
                self.assertEqual(environment_problems(env, CHAIN, 3) + profiles.problems(env, node_count=3), [])
                self.assertEqual((env["SPARKNET_ROCE_TOPOLOGY"], env["NET_SIRCL_POSITION"]), ("chain3", str(node["rank"])))
                self.assertFalse([key for key in env if key.startswith("NCCL_IB_")])

    def test_what_is_not_a_chain_is_refused(self):
        for order in ((A, D, B), (B, A, D), (A, B, A)):  # A and D share no cable
            with self.assertRaises(ValueError):
                subset(RING, list(order), CHAIN)
        with self.assertRaises(ValueError):  # three nodes of a ring of four are no triangle
            subset(RING, [A, B, D])
        chain = subset(RING, [A, B, D], CHAIN)
        self.assertTrue(problems(chain, "oneshot-direct"))
        pair = {1: ["rocep1s0f0", "roceP2p1s0f0"]}
        with self.assertRaisesRegex(ValueError, "extra=.2."):
            _resolve_hca_topology(world_size=3, rank=0, hca_names=None, peer_hca_names=pair | {2: ["x", "y"]}, topology="chain3")
        with self.assertRaises(ValueError):
            _resolve_hca_topology(world_size=4, rank=0, hca_names=None, peer_hca_names=pair, topology="chain3")
        shape = dict(rank=0, topology="chain3", hca_names=("x",), stripe_count=1, gid_networks=("198.18.0.0/24",),
                     slot_bytes=4096, region_ptr=0, region_bytes=0)  # fmt: skip
        self.assertEqual(Geometry(world_size=3, peer_hca_indices=((), (0,), ()), **shape).validate(), [])
        self.assertTrue(Geometry(world_size=4, peer_hca_indices=((), (0,), (), ()), **shape).validate())


if __name__ == "__main__":
    unittest.main()
