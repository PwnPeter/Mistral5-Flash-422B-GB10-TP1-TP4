"""The ring4 collectives, by the production sources: does the relay deliver, and do all ranks agree?

The relay is host code (sparknet's C proxy), run here against simulated verbs. The sum is GPU
code, generated for each rank as the image does it; only its PTX loads, stores and conversions
are replaced with C++. Latency and memory ordering between NIC and GPU need the real ring.
"""

import ctypes
import re
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

SPARKNET = Path(__file__).resolve().parent.parent / "third_party/sparknet"
sys.path.insert(0, str(SPARKNET))
from sparknet.oneshot._device import default_single_lane_max_bytes, render_source  # noqa: E402

BF16 = torch.bfloat16
SLOT = 65536  # bytes of one receive slot; each source has two, used in turn
RANKS = range(4)

HOST = """
#include <cstdlib>
#include <cstring>
#define __device__
#define __forceinline__ inline
static inline float __uint_as_float(unsigned w) { float f; memcpy(&f, &w, 4); return f; }
static inline unsigned __float_as_uint(float f) { unsigned w; memcpy(&w, &f, 4); return w; }
static inline unsigned nearest_even_bf16(float f) { unsigned w = __float_as_uint(f); return (w + 0x7fff + (w >> 16 & 1)) >> 16; }
"""
PTX_IN_CPP = {
    "roce_ld_global_pack": "roce_pack p; memcpy(&p, src, 16); return p;",
    "roce_ld_relaxed_sys_pack": "roce_pack p; memcpy(&p, src, 16); return p;",
    "roce_st_global_pack": "memcpy(dst, &p, 16);",
    "roce_unpack_bf16x2": "lo = __uint_as_float(w << 16); hi = __uint_as_float(w & 0xffff0000u);",
    "roce_pack_f32x2_to_bf16x2": "return nearest_even_bf16(lo) | nearest_even_bf16(hi) << 16;",
}
ENTRY = """
extern "C" void all_reduce(const void *in, const void *recv, long long slot, unsigned seq, void *out, int packs) {
    for (int i = 0; i < packs; i++) roce_reduce_pack_bf16(in, recv, slot, seq, out, 16ll * i);
}
extern "C" void all_gather(const void *in, void *send, const void *recv, long long slot, unsigned seq, void *out,
                           int packs, int row) {
    for (int i = 0; i < packs; i++) roce_stage_gather_pack(in, send, i, row, out);
    for (int i = 0; i < packs; i++) roce_gather_pack(recv, slot, seq, i, row, out);
}
"""


def build_rank(rank: int, directory: str, world: int = 4) -> ctypes.CDLL:
    ring = world == 4
    source = render_source(
        world_size=world, rank=rank, slots=2, flag_stride=128, hca_count=4 if ring else 2, neighbor_lanes=2, ring4=ring,
        single_lane_max_bytes=default_single_lane_max_bytes(2, ring),
    )  # fmt: skip
    for name, body in PTX_IN_CPP.items():
        source, n = re.subn(rf"(__forceinline__ \w+ {name}\([^)]*\)) \{{.*?\n\}}", rf"\1 {{ {body} }}", source, flags=re.S)
        assert n == 1, name
    # Whatever else is PTX must not be reached by the sum or the gather.
    source = re.sub(r'asm(?: volatile)?\((?:"(?:[^"\\]|\\.)*"|[^"])*?\);', "abort();", source)
    path = Path(directory, f"rank{rank}.cpp")
    path.write_text(HOST + source + ENTRY)
    command = ["clang++", "-std=c++17", "-O2", "-ffp-contract=off", "-w", "-shared", "-fPIC", path, "-o", path.with_suffix(".so")]
    subprocess.run(command, check=True)
    return ctypes.CDLL(str(path.with_suffix(".so")))


def simulate(directory: str, *arguments: str) -> subprocess.CompletedProcess:
    """sparknet's own simulation of its proxy, under the address and UB sanitizers."""
    program = f"{directory}/simulate"
    subprocess.run(
        ["cc", "-O1", "-g", "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-pthread",
         "-Iinclude", "-Itests/oneshot_sim", "tests/oneshot_sim/simulate.c", "sparknet/oneshot/_roce_config.c", "-o", program],
        cwd=SPARKNET, check=True,
    )  # fmt: skip
    return subprocess.run([program, *arguments], capture_output=True, text=True)


def address(t: torch.Tensor) -> ctypes.c_void_p:
    pointer = ctypes.c_void_p(t.data_ptr())
    pointer.owner = t  # Keep temporary receive regions alive until ctypes returns.
    return pointer


def received(inputs: list[torch.Tensor], seq: int) -> torch.Tensor:
    """A rank's receive region once the relay has delivered ``seq``: every source in its slot of this
    turn, and in the slot of the other turn something that must not be read."""
    region = torch.full((len(inputs), 2, SLOT), 0x5A, dtype=torch.uint8)
    for source, x in enumerate(inputs):
        data = x.reshape(-1).view(torch.uint8)
        region[source, seq & 1, : len(data)] = data
    return region


def updates(rows: int, seed: int, world: int = 4) -> list[torch.Tensor]:
    """Partial sums as wide as the trunk's, made so that the order of the additions shows: over 30
    binades, and with large parts that cancel in every fourth value."""
    g = torch.Generator().manual_seed(seed)
    parts = [(torch.randn(rows, 5632, generator=g) * 2 ** (30 * torch.rand(rows, 5632, generator=g))).to(BF16) for _ in range(world)]
    parts[1][:, ::4] = -parts[0][:, ::4]
    return parts


class Ring4Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        with ThreadPoolExecutor() as pool:
            cls.ranks = list(pool.map(lambda r: build_rank(r, cls.tmp.name), RANKS))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def reduce_on_all(self, inputs, seq):
        outputs = []
        for rank, code in enumerate(self.ranks):
            region, out = received(inputs, seq), torch.zeros_like(inputs[rank])
            region[rank] = 0xFF  # its own data comes from its input, never from here
            code.all_reduce(address(inputs[rank]), address(region), ctypes.c_longlong(SLOT), seq, address(out), out.numel() // 8)
            outputs.append(out)
        return outputs

    def test_all_ranks_hold_the_same_bits(self):
        """And they are those of a float32 sum in rank order, rounded once."""
        for seq in (6, 7):
            inputs = updates(4, seq)
            want = inputs[0].float()
            for x in inputs[1:]:
                want = want + x.float()
            for rank, got in enumerate(self.reduce_on_all(inputs, seq)):
                self.assertTrue(torch.equal(got.view(torch.int16), want.to(BF16).view(torch.int16)), (seq, rank))

    def test_order_matters(self):
        """The property is not free: when each rank starts from its own part, ranks disagree."""
        inputs = updates(4, 1)
        sums = []
        for rank in RANKS:
            total = inputs[rank].float()
            for step in (1, 2, 3):
                total = total + inputs[(rank + step) % 4].float()
            sums.append(total.to(BF16))
        self.assertGreater(sum((s != sums[0]).sum().item() for s in sums[1:]), 0)

    def test_gather_concatenates_in_rank_order(self):
        g = torch.Generator().manual_seed(3)
        shards = [torch.randint(-(2**31), 2**31, (3, 64), generator=g, dtype=torch.int64).to(torch.int32) for _ in RANKS]
        for seq in (2, 3):
            for rank, code in enumerate(self.ranks):
                out, send = torch.zeros(3, 256, dtype=torch.int32), torch.zeros(3, 64, dtype=torch.int32)
                code.all_gather(
                    address(shards[rank]), address(send), address(received(shards, seq)), ctypes.c_longlong(SLOT), seq,
                    address(out), 3 * 16, 16,
                )  # fmt: skip
                self.assertTrue(torch.equal(send, shards[rank]))
                self.assertTrue(torch.equal(out, torch.cat(shards, 1)))

    def test_relay_protocol(self):
        """26,000 collectives over 3 and 4 nodes, with late DMA, lost doorbells, wrap-around, timeouts and
        moved GIDs."""
        done = simulate(self.tmp.name)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stdout, "^PASS: direct3/ring4/mesh4")


if __name__ == "__main__":
    unittest.main()
