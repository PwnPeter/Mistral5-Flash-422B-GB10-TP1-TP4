# SPDX-License-Identifier: Apache-2.0
"""Exercise the seed TP3 memory votes with three real CPU ranks on loopback."""
import multiprocessing
import os
import sys
import tempfile
import time
import unittest
from datetime import timedelta
from types import SimpleNamespace as Record
from unittest import mock

import test_wave12 as fixture
import torch
import torch.distributed as dist

from ml5_spark import launch, strands


def build_rank(rank):
    # The checkpoint's real layer shapes and candidate flags, with no weight allocation.
    split = fixture.split_fixture
    config = split.config_for(split.spark.PARAMS, 3)
    peers = split.spark.Group(3)
    with (mock.patch.object(split.ml5, "PREFETCH_ENABLED", True),
          mock.patch.object(torch.cuda, "Stream"), mock.patch.object(torch.cuda, "Event"),
          mock.patch.object(fixture.B12xMxfp8LinearKernel, "is_supported", return_value=(True, None))):
        models = [split.spark.build(config, peers, rank, device="meta", draft=draft) for draft in (False, True)]
    linears = []
    for model in models:
        for layer in model.modules():
            for kind in ("gdp", "qkv"):
                if getattr(layer, f"_ml5_{kind}_candidate", False):
                    setattr(layer, f"_ml5_{kind}_gather", object())
            weight = getattr(layer, "weight", None)
            if getattr(weight, "dtype", None) == torch.float8_e4m3fn:
                n, k = weight.shape
                scales = torch.empty((1, n, k // 32), device="meta", dtype=torch.uint8)
                layer.b12x_mxfp8_packed_weight = fixture.Weight(fixture.Rows(weight, scales, scales.clone()), n, k)
                if not getattr(layer, "_ml5_prefill_only", False):
                    linears.append(layer)
    return models, linears


def install(rank, group, check):
    models, layers = build_rank(rank)
    check.assertEqual(len(layers), 276)

    def encode(weight):
        packed = fixture._realistic_encoding(weight)
        packed.planes = packed.planes[:, :rank + 1]
        return packed

    with (mock.patch.object(strands, "_kernel"), mock.patch.object(strands, "_trial", fixture._prices),
          mock.patch.object(strands, "_checked", encode), mock.patch.object(torch, "cuda") as cuda):
        cuda.memory_allocated.return_value = 0
        strands.prepare(models, group)

    def mask(rows):
        return sum(1 << (row - 1) for row in rows)

    # Check every individual layer, including the native-copy cut. A count
    # alone could hide different assignments with the same total byte cost.
    plan = [layer._ml5_strands for layer in layers]
    local = torch.tensor([[int(p.keep_plain), mask(p.rows), mask(p.across), mask(p.deep)] for p in plan])
    peers = [torch.empty_like(local) for _ in range(3)]
    dist.all_gather(peers, local)
    check.assertTrue(all(torch.equal(local, peer) for peer in peers))
    check.assertGreaterEqual(int(local[:, 0].sum()), 44)
    check.assertTrue((local[:, 1] > 0).all())


def check_fabrics(rank, directory):
    check = unittest.TestCase()
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    dist.init_process_group("gloo", rank=rank, world_size=3, init_method=f"file://{directory}/group",
                            timeout=timedelta(seconds=45))
    group = Record(world_size=3, cpu_group=dist.group.WORLD)
    try:
        for key in ("abd", "cab", "bdc", "dca", "triangle"):
            triangle = key == "triangle"
            nodes = (launch.load_triangle(fixture.ROOT / "nodes-triangle3.example.json") if triangle
                     else launch.load_nodes(key))
            env = launch.node_environment(nodes, nodes[rank])
            check.assertEqual(env["SPARKNET_ROCE_TOPOLOGY"], "direct" if triangle else "chain3")
            if not triangle:
                check.assertEqual(env["NCCL_NET"], "sircl")
            env["VLLM_CACHE_ROOT"] = f"{directory}/rank{rank}"
            env["ML5_STRANDS_MIB"] = str((585, 1200, 3000)[rank])
            with mock.patch.dict(os.environ, env):
                install(rank, group, check)
    finally:
        dist.destroy_process_group()


class TP3Startup(unittest.TestCase):
    def test_asymmetric_credits_agree_on_every_copy_and_row_mask(self):
        ctx = multiprocessing.get_context("fork")
        with tempfile.TemporaryDirectory() as directory:
            workers = [ctx.Process(target=check_fabrics, args=(r, directory), daemon=True) for r in range(3)]
            deadline = time.monotonic() + 120
            try:
                for proc in workers:
                    proc.start()
                for proc in workers:
                    proc.join(max(0, deadline - time.monotonic()))
                self.assertEqual([proc.exitcode for proc in workers], [0, 0, 0])
            finally:
                for proc in workers:
                    if proc.is_alive():
                        proc.kill()
                        proc.join()


if __name__ == "__main__":
    unittest.main()
