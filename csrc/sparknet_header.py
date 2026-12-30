# SPDX-License-Identifier: Apache-2.0
"""Emit Sparknet's own flag waits for the nine cluster coordinator rank positions (TP2/TP3/TP4) at build time."""
from pathlib import Path
import re
import runpy

source = Path(__file__).resolve().parents[1] / "third_party/sparknet/sparknet/oneshot/_device.py"
render = runpy.run_path(str(source))["render_source"]
cases = []
for world in (2, 3, 4):
    for rank in range(world):
        name = f"roce{world}{rank}"
        # The smallest fused message is 11 KiB, always on both rails.
        code = render(world_size=world, rank=rank, slots=2, flag_stride=128,
                      hca_count=4 if world == 4 else 2, neighbor_lanes=2, ring4=world == 4)
        print(f"namespace {name} {{", code, "}", sep="\n")
        for macro in re.findall(r"^#define (ROCE_\w+)", code, re.M):
            print("#undef", macro)
        cases.append(f"case {world * 10 + rank}: {name}::roce_wait_peers(blockIdx.x, threadIdx.x, "
                     "r.flags, seq, r.ctrl, r.counters + r.rung, r.counters + r.arrival, bytes); break;")

print("""__device__ __forceinline__ void wait_peers(const Ml5Roce& r, unsigned seq, unsigned bytes) {
  switch (r.world * 10 + r.rank) {""")
print(*cases, sep="\n")
print("default: roce30::roce_trap();\n  }\n}")
