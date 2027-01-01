# SPDX-License-Identifier: Apache-2.0
"""Exhaustive verification of native b12x MXFP4 W2 tile addressing and BF16 trunk configs."""

from __future__ import annotations

import ctypes as ct
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/sparknet")]
from ml5_spark import launch  # noqa: E402
from ml5_spark.experts import pack, rank_planes  # noqa: E402


class NativeW2Test(unittest.TestCase):
    def test_native_w2_4063232_coordinates_match_experts_pack(self):
        """Check every (r, c) byte and scale offset across TP1/TP2/TP3 native records."""
        src = r"""
#include "ml5_native_w2.cuh"
using byte = unsigned char;
extern "C" int check_w2(const byte* raw, const byte* sc, const byte* w,
                        const byte* s, size_t h, size_t k, size_t* visited) {
    size_t count = 0;
    for (size_t r = 0; r < h; ++r) {
        for (size_t c = 0; c < k; ++c) {
            const auto o = ml5::native_w2::offsets(r, c, k);
            if (o.code >= (h * k) / 2 || o.scale >= (h * k) / 32) return 1;
            if (w[o.code] != raw[(r * k + c) / 2]) return 2;
            if (s[o.scale] != sc[(r * k + c) / 32]) return 3;
            ++count;
        }
    }
    *visited = count;
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            lib_path = str(Path(tmp) / "native_w2.so")
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-shared",
                    "-fPIC",
                    "-x",
                    "c++",
                    "-I",
                    str(ROOT / "csrc"),
                    "-o",
                    lib_path,
                    "-",
                ],
                input=src,
                text=True,
                check=True,
            )
            check_w2 = ct.CDLL(lib_path).check_w2
            check_w2.argtypes = [ct.c_void_p] * 4 + [ct.c_size_t] * 2 + [ct.POINTER(ct.c_size_t)]
            check_w2.restype = ct.c_int
            rng = torch.Generator(device="cpu").manual_seed(2101)
            total_checked = 0
            for tp, h, n in ((1, 256, 256), (2, 512, 1536), (3, 768, 1024)):
                planes = [
                    torch.randint(256, (2, rows, cols), generator=rng, device="cpu", dtype=torch.uint8)
                    for rows, cols in ((n, h // 2), (n, h // 32), (h, n // 2), (h, n // 32))
                ]
                for rank in range(tp):
                    part = rank_planes(planes, tp, rank)
                    records, sizes = pack(*part)
                    k = 2 * part[2].size(2)
                    self.assertEqual(sizes[2:], [h * k // 2, h * k // 32])
                    for e in range(2):
                        raw, sc = (p[e].contiguous() for p in part[2:])
                        ptr = records[e].data_ptr() + sum(sizes[:2])
                        visited = ct.c_size_t(0)
                        rc = check_w2(
                            raw.data_ptr(),
                            sc.data_ptr(),
                            ptr,
                            ptr + sizes[2],
                            h,
                            k,
                            ct.byref(visited),
                        )
                        self.assertEqual(rc, 0, (tp, rank, e))
                        total_checked += visited.value
            self.assertEqual(total_checked, 4_063_232)

    def test_pure_bf16_trunk_and_native_b12x_across_all_38_rank_configs(self):
        """Generate all 38 offline rank commands for --pure-bf16-trunk (MTP on and off)."""
        configs_checked = 0
        for order in ("abdc", "abd", "cab", "bdc", "dca", "ab", "a"):
            nodes = launch.load_nodes(order)
            for node in nodes:
                node["management_interface"] = "enp1s0f0np0"
            for node in nodes:
                for mtp in (None, 0):
                    args = SimpleNamespace(
                        command="start",
                        model_dir="/model",
                        packs=None,
                        port=8010,
                        kv_gib=None,
                        reference=False,
                        env=[],
                        vllm=[],
                        pure_bf16_trunk=True,
                        mtp=mtp,
                    )
                    cmd, env = launch.rank_command(nodes, node, args)
                    for key in ("TRUNK", "GDP", "LATENT"):
                        self.assertEqual(env["VLLM_ML5_" + key], "")
                    self.assertEqual(cmd[cmd.index("--moe-backend") + 1], "b12x")
                    self.assertNotIn("--language-model-only", cmd)
                    self.assertEqual("--speculative-config" in cmd, mtp is None)
                    if len(nodes) == 4:
                        self.assertEqual(env.get("VLLM_ML5_ROW_ATTENTION"), "1")
                    elif len(nodes) == 3:
                        # TP3 pure-BF16 keeps its 2 GiB guard unless explicitly opted in via --env.
                        self.assertEqual(env.get("VLLM_ML5_ROW_ATTENTION"), "0")
                    else:
                        self.assertNotIn("VLLM_ML5_ROW_ATTENTION", env)
                    configs_checked += 1
        self.assertEqual(configs_checked, 38)

    def test_no_runtime_w2_rebuild_or_rejected_branches(self):
        """Confirm native b12x W2 has zero zero_skip rebuilds and zero rejected branches."""
        forbidden = (
            "bf16-pico12",
            "CompressedResidentPool",
            "DSA_TC_8H",
            "PrefixLRU",
            "zs_tile",
        )
        for folder in ("ml5_spark", "csrc", "patches"):
            for path in (ROOT / folder).rglob("*"):
                if not path.is_file() or path.suffix not in (".py", ".c", ".cu", ".cuh", ".h", ".patch"):
                    continue
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                    stripped = line.lstrip()
                    if stripped.startswith(("#", "//")) or (path.suffix == ".patch" and not line.startswith("+")):
                        continue
                    for token in forbidden:
                        self.assertNotIn(token, line, f"Forbidden token {token!r} in {path}: {line}")


if __name__ == "__main__":
    unittest.main()
