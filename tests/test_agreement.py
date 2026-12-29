"""Three ranks, each started by its own node, agree how NCCL sends before it starts.

A node knows whether it has net-sircl's relays, and nothing about the others. NCCL would wait for ever if one rank used the
relays and another TCP. The three processes here meet as vLLM's workers do; only the groups that follow need GPUs.
"""

import multiprocessing
import os
import socket
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import spark
import torch.distributed as dist
from vllm.config import set_current_vllm_config
from vllm.v1.worker import gpu_worker

PLUGIN = "/opt/net-sircl/lib/libnccl-net-sircl.so"


def worker(rank: int, net: str, config, seen, met) -> None:
    os.environ.update(NCCL_NET=net, NCCL_NET_PLUGIN=PLUGIN if net == "sircl" else "none", GLOO_SOCKET_IFNAME="lo0" if os.uname().sysname == "Darwin" else "lo")
    gpu_worker.ensure_model_parallel_initialized = lambda *sizes: seen.put((rank, os.environ["NCCL_NET"], os.environ["NCCL_NET_PLUGIN"], dist.get_world_size()))
    with set_current_vllm_config(config):
        gpu_worker.init_worker_distributed_environment(config, rank, None, 0, "gloo")
    met.wait()  # rank 0 stays, as in the engine: the others may still be finding each other through its store


def agree_pager(rank, directory, seen):
    from ml5_spark.pager import _agree

    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if os.uname().sysname == "Darwin" else "lo"
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=f"file://{directory}/group")
    try:
        tp = SimpleNamespace(cpu_group=dist.group.WORLD, world_size=2, ranks=[0, 1])
        seeds = {"3": [float(rank + 1)] * 512, "52": [float(7 - rank)] * 512}
        limit, scores = _agree(tp, [339, 330][rank], [52, 4, 3], seeds)
        seen.put((rank, limit, scores["3"][127], scores["4"][511], scores["52"][0]))
    finally:
        dist.destroy_process_group()


def pack_status(rank, count, directory, seen):
    from ml5_spark.pager import _agree_pack

    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if os.uname().sysname == "Darwin" else "lo"
    dist.init_process_group("gloo", rank=rank, world_size=count, init_method=f"file://{directory}/group")
    try:
        tp = SimpleNamespace(cpu_group=dist.group.WORLD, world_size=count)
        _agree_pack(tp, 2)
        for parts, failed, layout in ((rank + 1, False, 0), (2, rank == 1, 0), (2, False, rank)):
            try:
                _agree_pack(tp, parts, failed, layout=layout)
            except RuntimeError as error:
                seen.put((rank, str(error)))
            else:
                seen.put((rank, "local error" if failed else "unexpected success"))
    finally:
        dist.destroy_process_group()


class AgreementTest(unittest.TestCase):
    def test_paged_pair_and_chain_reject_inconsistent_packs_together(self):
        fork = multiprocessing.get_context("fork")
        for count in (2, 3):
            seen = fork.SimpleQueue()
            with tempfile.TemporaryDirectory() as directory:
                workers = [fork.Process(target=pack_status, args=(r, count, directory, seen), daemon=True) for r in range(count)]
                for proc in workers:
                    proc.start()
                for proc in workers:
                    proc.join(45)
                self.assertEqual([p.exitcode for p in workers], [0] * count)
            self.assertCountEqual([seen.get() for _ in range(3 * count)], [
                (rank, message) for rank in range(count) for message in (
                    "the ranks selected different prefill microbatch counts",
                    "local error" if rank == 1 else "another rank cannot open its native expert pack",
                    "the ranks selected different native packs or pager layouts",
                )
            ])

    def test_paged_pair_negotiates_actual_minimum_and_rank_zero_profile(self):
        fork = multiprocessing.get_context("fork")
        seen = fork.SimpleQueue()
        with tempfile.TemporaryDirectory() as directory:
            workers = [fork.Process(target=agree_pager, args=(rank, directory, seen), daemon=True) for rank in range(2)]
            for proc in workers:
                proc.start()
            for proc in workers:
                proc.join(45)
            self.assertEqual([p.exitcode for p in workers], [0, 0])
        self.assertEqual(sorted(seen.get() for _ in workers), [(rank, 330, 1., 0., 7.) for rank in range(2)])

    def ranks(self, *nets: str) -> list[tuple]:
        """What each rank has settled on when the groups are made."""
        fork = multiprocessing.get_context("fork")
        with socket.socket() as s, tempfile.TemporaryDirectory() as directory:
            s.bind(("127.0.0.1", 0))
            config = spark.engine_config(spark.PARAMS, 3, Path(directory), master_port=s.getsockname()[1])
        seen, met = fork.SimpleQueue(), fork.Barrier(len(nets))
        # Daemons end with this process: if one waits for ever, the test fails and the run goes on.
        processes = [fork.Process(target=worker, args=(rank, net, config, seen, met), daemon=True) for rank, net in enumerate(nets)]
        for process in processes:
            process.start()
        for process in processes:
            process.join(60)
        self.assertEqual([process.exitcode for process in processes], [0, 0, 0])
        return sorted(seen.get() for _ in nets)

    def test_with_relays_everywhere_nccl_uses_them(self):
        self.assertEqual(self.ranks("sircl", "sircl", "sircl"), [(rank, "sircl", PLUGIN, 3) for rank in range(3)])

    def test_where_one_node_lacks_them_all_ranks_use_tcp(self):
        for nets in (("sircl", "sircl", "Socket"), ("Socket", "sircl", "sircl"), ("Socket", "Socket", "Socket")):
            self.assertEqual(self.ranks(*nets), [(rank, "Socket", "none", 3) for rank in range(3)], nets)


if __name__ == "__main__":
    unittest.main()
