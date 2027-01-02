# SPDX-License-Identifier: Apache-2.0
"""Runs Mistral 5 Flash on four, three, two or one of the DGX Sparks of nodes-ring4.example.json.

  --tp 4                      all four, in their closed ring. This is what no choice means
  --tp 3 --chain abd          three on two cables: abd, cab, bdc or dca. The middle one relays
  --tp 3 --triangle FILE      three on three cables, in rank order from a dedicated node map
  --tp 2 --pair ab            two on one cable: ab, bd, dc, ca or ac
  --tp 1 --host spark-node-a   one

  check     look on every node for what would prevent a start; change nothing
  fabric    check, then test the cables without the model: exact sums, and their speed
  start     check, start the ranks, wait until the API answers. What a choice of nodes alone does
  snapshot  the same, and have the ranks save their converted weights for the next starts
  pack      write the experts for --tp 2, --tp 1 or --tp 3 --paged-tp3 to this node's drive, as their ranks read them. Once
  step      one user's decode step in ms, measured by the server; nobody else may use it meanwhile
  prefill   the same for prompts of 6, 23, 46 and 92 thousand tokens that are in no cache, in tokens a second
  prefill25 check an uncached 6,500-token prompt, two 25,600-token prompts, then a short decode
  status    what runs on each node, and the memory and disk it has left
  stop      remove our containers and nothing else
  print     the command of each rank, without contacting a node. With --local, exactly what a start would run here now
  push      copy the image from this node to the others (build_gb10.sh calls it)

Run it on one of the nodes, and it reaches the others over ssh. With --local it is about this node alone: the
same line on every node checks and starts the rank of each, and returns at once. The first node named has rank 0
and the API. With VLLM_API_KEY set, the API asks for that key. Arguments after -- go to `vllm serve` on every
rank and replace the defaults.
"""

import argparse
import json
import math
import os
import random
import re
import shlex
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from ipaddress import ip_address, ip_network
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ml5_spark import STRANDS_CAP_MIB, probe
from sparknet import topology
from sparknet.nccl import profiles
from sparknet.probe import container, summary
from sparknet.topology import gids
from sparknet.topology.render import CHAIN_ENV

NODES = Path(__file__).resolve().parent.parent / "nodes-ring4.example.json"
_IMG_ENV = os.environ.get("IMAGE", "").strip() or os.environ.get("ML5_IMAGE", "").strip()
_NAME_FROM_IMG = _IMG_ENV.rsplit("/", 1)[-1].partition("@")[0].partition(":")[0]
NAME = os.environ.get("ML5_TEST_NAME") or _NAME_FROM_IMG or "ml5-spark"
if not re.fullmatch(r"ml5-[a-z0-9][a-z0-9-]*", NAME):
    raise ValueError("ML5_TEST_NAME/IMAGE must be a local ml5- name")
CACHE = "ml5-spark-cache"  # Reuse source-keyed kernels across runs on each host.
IMAGE = _IMG_ENV or f"{NAME}:latest"
SLICE = "llmcluster.slice"  # its nftables rule keeps the containers off the Internet
GID_INDEX = 3  # where production DeepSeek expects the RoCE v2 GID of every port
CHECKPOINT_FILES = 13
SNAPSHOTS = "ml5-ranks"  # in the checkpoint directory: weights as ranks read them. Written on the node with that drive
API_PORT, MASTER_PORT = 8010, 29600
REGISTRY = "127.0.0.1:" + os.environ.get("ML5_REGISTRY_PORT", "15000")
POLL_S = 2
READY_S = 3600

# Which nodes, by the letters of their names in rank order, as the cables go: rank i reaches i + 1 through its f0
# ports. Each number of nodes has sparknet's transport and NCCL profile for its cables.
RING = "abdc"
CHAINS = ("abd", "cab", "bdc", "dca")
PAIRS = ("ab", "bd", "dc", "ca", "ac")
FABRIC = {4: ("oneshot-ring4", "tp4-ring"), 3: ("oneshot-chain3", "tp3-chain"), 2: ("oneshot-direct", "tp2-direct")}
# On two cables NCCL's own transfers, the long ones of a prompt, go through net-sircl's relays as in production: the
# plugin, and which nodes the relays join. Without them, NCCL uses TCP.
SIRCL, SIRCL_TOPOLOGY = "/opt/net-sircl", "/etc/net-sircl.topology"
SIRCL_LIBRARY = CHAIN_ENV["NCCL_NET_PLUGIN"]
TCP = {"NCCL_NET": "Socket", "NCCL_NET_PLUGIN": "none"}

# GiB per node, by the number of nodes: all weights but the experts, and the experts. With one or two nodes those are
# on a drive, and this is the size of each rank's pack.
WEIGHTS = {4: (7, 52), 3: (11, 72), 2: (12, 104), 1: (23, 207)}
BF16_GIB = {4: 10, 3: 15, 2: 18, 1: 35}
KV_GIB = {4: 16, 3: 4, 2: 4, 1: 2}  # each holds 125,000 tokens, less what every request's recurrent states take
ENGINE_GIB = {4: 19, 3: 15, 2: 18, 1: 21}  # CUDA, its graphs, buffers and Python: tests/test_memory.py
# What a start asks vLLM for: the longest context, users at a time, and tokens of a prompt in one step. Shorter steps
# need less memory: with 16,384 tokens, three nodes ran out of it while they captured their graphs. With experts on a
# drive a chunk can touch every expert, so there the longer chunks amortize reads across more tokens.
# Stay within the 8K b12x arena on TP3. Eleven complete cache blocks fit.
CONTEXT, USERS, CHUNK = {4: 1048576, 3: 262144, 2: 131072, 1: 131072}, {4: 16, 3: 8, 2: 4, 1: 4}, {4: 16384, 3: 8192, 2: 16384, 1: 16384}
DRIVE_GUARD_GIB = 12
GUARD_GIB = {4: 16, 3: 10, 2: DRIVE_GUARD_GIB, 1: DRIVE_GUARD_GIB}
PACK_HOSTS = ("spark-node-a", "spark-node-b")
USABLE_GIB = 105  # of the 121 that a node has: the most we plan with, whatever is free
# Per-rank automatic ceilings, including staging and the two waves. Reserve room
# for a second prefill bucket even on a rank that starts below the ceiling.
EXPERT_CAP_GIB = {1: 50, 2: 68, 3: 64}
PREFILL_PEAK_GIB = 2
STAGING_GIB = {2: 1, 1: 2}  # of the memory for experts: what the drive reads into; a power of two
# Disk a node keeps after the image: compiled kernels, logs, and room to breathe.
DISK_RESERVE_GIB = 3

SPECULATION = {
    "method": "mtp",
    "num_speculative_tokens": 3,
    "draft_lm_head_quantization": "nvfp4",
    "rejection_sample_method": "block",
    "draft_sample_method": "probabilistic",
}
# The most drafts by the number of users. With experts on a drive a step has at most 12 tokens, which need at most 120
# experts of a layer: one node may not have room for many more. A longer CUDA graph could not wait for the drive.
STEP_TOKENS = {1: 8, 2: 12}
DRAFTS = {4: [[1, 15, 3], [16, 16, 2]], 3: [[1, 8, 3]], 2: [[1, 3, 3], [4, 4, 2]], 1: [[1, 2, 3], [3, 4, 1]]}
# Four Sparks check up to six drafts copied from the text itself (ml5_spark/copy_verify.py); MTP still drafts DRAFTS.
# Every request reserves recurrent states for each, so on fewer Sparks this would cost a prompt: TP3 and TP2 would
# no longer hold four of 97K tokens, TP1 four of 6.5K, and TP3's larger blocks would end its prefill overlap.
VERIFY_TOKENS = 6
# The scheduler refines these priors using completed steps of the same concurrency.
# TP2: 0.20 (Wave 0, Opus W1) drafted 1.68 per step for 2.17 tokens at 137.6 ms; 0.17 (Astra W1) drafted 2.17 for 2.21 at 148.2 ms.
DEPTH_COST = {4: 0.12, 3: 0.14, 2: 0.2, 1: 0.27}
DEPTH_EXPLORE = 256  # steps between explorations of every draft depth on one and two Sparks (ml5_spark/depth.py)
DBO_THRESHOLD = {4: 12288, 3: 7744, 2: 2048}
WARM_TOKENS = [100, *(1 << i for i in range(4, 14))]
# vLLM gets the size of its KV cache from us, and only checks that --gpu-memory-utilization of the memory is free.
SERVE = [
    "/model", "--served-model-name", "mistral-5-flash", "--distributed-executor-backend", "mp",
    "--gpu-memory-utilization", "0.5",
    "--tokenizer-mode", "mistral", "--config-format", "mistral", "--load-format", "mistral",
    "--reasoning-parser", "mistral", "--tool-call-parser", "mistral", "--enable-auto-tool-choice",
    "--moe-backend", "b12x",
    # Sparse attention copies the KV of a step's prompts to a buffer: room for twice the longest context, not five times.
    "--attention-config", '{"sparse_mla_prefill_workspace_factor": 2}',
]
# Prompts in two halves, each computing while the other's sums travel. Decode steps stay whole.
OVERLAP = [
    "--dbo-schedule", "all-reduce-overlap",
    "--dbo-decode-token-threshold", "1000000",
]
TRUNK = dict.fromkeys(("VLLM_ML5_TRUNK", "VLLM_ML5_GDP", "VLLM_ML5_LATENT"), "mxfp8")
BF16 = dict.fromkeys(TRUNK, "")
ENVIRONMENT = {
    # Nothing is fetched and nothing is reported, whatever the network allows.
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
    # Compiled kernels and graphs outlive the container.
    "XDG_CACHE_HOME": "/cache", "HF_HOME": "/cache/hf", "VLLM_CACHE_ROOT": "/cache/vllm",
    "TRITON_CACHE_DIR": "/cache/triton", "TILELANG_CACHE_DIR": "/cache/tilelang", "CUDA_CACHE_PATH": "/cache/nv",
    "FLASHINFER_WORKSPACE_BASE": "/cache/fi", "VLLM_STARTUP_TIMING_DIR": "/cache/startup",
    # Process setup, as in ring-s8.
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "VLLM_ENGINE_READY_TIMEOUT_S": str(READY_S),
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "CUDA_DEVICE_MAX_CONNECTIONS": "32",
    "OMP_NUM_THREADS": "1", "MALLOC_ARENA_MAX": "2",
    # Only dense projections change format. Routed experts retain the checkpoint MXFP4 planes.
    **TRUNK, "VLLM_ML5_LATENT_UP_SHARD": "1",
    "VLLM_ML5_LM_HEAD_BF12": "1", "VLLM_ML5_MTP_DRAFT_LMHEAD_BITS": "2",
    "VLLM_ML5_MTP_DRAFT_LMHEAD_MAX_M": "16", "VLLM_ML5_DRAFT_RESCORE_TOPK": "32",
    "VLLM_ML5_GDP_FUSED_DECODE": "1", "VLLM_ML5_GDP_FUSED_DECODE_PREP": "1",
    "VLLM_ML5_GDP_B12X_PREFILL": "1", "VLLM_ML5_OVERLAP_SHARED_EXPERTS": "1",
    "VLLM_ML5_SPARSE_MQA_WARMUP": "1", "VLLM_ML5_SKIP_PLAIN_CHAT_GRAMMAR": "1", "VLLM_HUMMING_BATCH_INVARIANT": "1",
    # Ours.
    "VLLM_ML5_SM121_WIDE": "1", "VLLM_ML5_L2_PREFETCH_MB": "8", "VLLM_ML5_OVERLAP_SHORTCUT": "1", "VLLM_ML5_B12X_INDEX": "1",
    "VLLM_ML5_ADAPTIVE_DEPTH": "1", "VLLM_ML5_DEPTH_HYSTERESIS": "1", "VLLM_ML5_COPY_SUFFIX": "16",
    "VLLM_ML5_COPY_RENAME": "1",
    # While a prompt is cut in two, vLLM keeps DeepGEMM's kernels off 20 of the 48 SMs. No kernel here would use them.
    "VLLM_DBO_COMM_SMS": "0",
    "ML5_SNAPSHOT_DIR": f"/model/{SNAPSHOTS}",
}
# --reference: the trunk in the checkpoint's BF16, its MXFP4 experts in vLLM's own kernels, and nothing of ring-s8's or
# ours that could change a bit. For comparing answers with, not for speed.
REFERENCE = BF16 | dict.fromkeys((
    "VLLM_ML5_LATENT_UP_SHARD", "VLLM_ML5_LM_HEAD_BF12", "VLLM_ML5_DRAFT_RESCORE_TOPK",
    "VLLM_ML5_COPY_SUFFIX", "VLLM_ML5_COPY_RENAME", "VLLM_ML5_DEPTH_HYSTERESIS", "VLLM_ML5_GDP_FUSED_DECODE",
    "VLLM_ML5_GDP_FUSED_DECODE_PREP", "VLLM_ML5_GDP_B12X_PREFILL",
    "VLLM_ML5_OVERLAP_SHARED_EXPERTS", "VLLM_ML5_SM121_WIDE", "VLLM_ML5_L2_PREFETCH_MB", "VLLM_ML5_OVERLAP_SHORTCUT",
    "VLLM_ML5_B12X_INDEX", "VLLM_ML5_ADAPTIVE_DEPTH", "ML5_PAGER_PRESTAGE",
), "0")
SECRET = re.compile("KEY|TOKEN|SECRET|PASSWORD", re.I)


# --- The nodes --------------------------------------------------------------------------------


def sparknet_map(nodes):
    """The nodes as sparknet describes them: without our own fields."""
    ours = ("roce_gid_index", "transfer_host", "memory_gib", "pager_available")
    return {"schema_version": topology.SCHEMA_VERSION, "nodes": [{k: v for k, v in n.items() if k not in ours} for n in nodes]}


def on_fabric(node, address):
    return any(ip_address(address) in ip_network(subnet) for subnet in node["roce_subnets"].values())


def ring_problems(nodes, transport="oneshot-ring4"):
    found = topology.problems(sparknet_map(nodes), transport)
    for node in nodes if not found else []:
        if node.get("roce_gid_index") != GID_INDEX:
            found.append(f"{node['name']}: roce_gid_index must be {GID_INDEX}, which production DeepSeek relies on")
        if any(len(rails) != 2 for rails in node["roce_peer_hcas"].values()):
            found.append(f"{node['name']}: a cable to a neighbour has two rails, and the ring uses both")
        if not on_fabric(node, node["management_ip"]):
            found.append(f"{node['name']}: management_ip {node['management_ip']} is not on a ConnectX-7 link")
    return found


def load_triangle(path):
    """The ring inventory has no diagonal. Require an actual reciprocal three-link map."""
    document = json.loads(Path(path).read_text())
    if document.get("schema_version") != topology.SCHEMA_VERSION:
        sys.exit("unsupported triangle inventory schema")
    nodes = document["nodes"]
    if len(nodes) != 3:
        sys.exit("a triangle needs exactly three ranks and a cable between every pair")
    if problems := ring_problems(nodes, "oneshot-direct"):
        sys.exit("\n".join(problems))
    for node in nodes:
        target = node.get("transfer_host", node["management_ip"])
        node["transfer_host"] = f"{document['ssh_user']}@{target}"
    return sorted(nodes, key=lambda node: node["rank"])


def is_chain(nodes):
    return len(nodes) == 3 and any(len(node["roce_peer_hcas"]) == 1 for node in nodes)


def fabric_profile(nodes):
    if len(nodes) == 3 and not is_chain(nodes):
        return "oneshot-direct", "tp3-triangle"
    return FABRIC[len(nodes)]


def load_nodes(chosen=RING, path=NODES):
    """The chosen nodes by rank, given as letters or names, with only the cables between them."""
    document = json.loads(Path(path).read_text())
    if problems := ring_problems(document["nodes"]):
        sys.exit("\n".join(problems))
    def _alias(name: str) -> str:
        parts = name.split("-")
        return next((p for p in parts[1:] if len(p) == 1), parts[1] if len(parts) > 1 else name)
    every = {key: node for node in document["nodes"] for key in (node["name"], _alias(node["name"]))}
    if missing := [key for key in chosen if key not in every]:
        sys.exit(f"{path} has no node {', '.join(missing)}")
    names = [every[key]["name"] for key in chosen]
    if len(names) == 4:
        nodes = [every[name] for name in names]
    elif len(names) == 1:
        nodes = [{**every[names[0]], "rank": 0, "head": True, "roce_peer_hcas": {}, "roce_subnets": {}}]
    else:
        nodes = topology.subset(sparknet_map(document["nodes"]), names, FABRIC[len(names)][0])["nodes"]
    for node in nodes:
        address = node["management_ip"]
        node["transfer_host"] = f"{document['ssh_user']}@{every[node['name']].get('transfer_host', address)}"
        if node["roce_subnets"] and not on_fabric(node, address):
            # That is on a cable to a node left out. Every node has the same last number on all its cables.
            subnet = next(iter(node["roce_subnets"].values()))
            node["management_ip"] = subnet.rpartition(".")[0] + "." + address.rpartition(".")[2]
        elif len(nodes) == 1 and node["name"] == socket.gethostname():
            # A static IP may remain bindable on a disconnected CX7.
            ports = (Path("/sys/class/infiniband", hca, "ports/1/state") for hca in every[node["name"]]["roce_subnets"])
            if not is_local(node) or not any(probe.read(port).startswith("4:") for port in ports):
                node["management_ip"] = "127.0.0.1"
    return nodes


def here(nodes):
    """Which of the nodes this is."""
    return next((node for node in nodes if is_local(node)), None) or sys.exit(f"this node is not one of {', '.join(node['name'] for node in nodes)}")


def paged(tp, args):
    return tp in STAGING_GIB or (tp == 3 and getattr(args, "paged_tp3", False))


def node_environment(nodes, node, *, reference=False, kv_gib=None, paged_tp3=False):
    """The cables as sparknet describes them to this node, and our settings."""
    environment = {}
    if len(nodes) > 1:
        transport, profile = fabric_profile(nodes)
        layout = sparknet_map(nodes)
        environment = topology.node_environment(layout, layout["nodes"][node["rank"]], transport=transport, base=profiles.environment(profile))
    if is_chain(nodes):
        environment |= {"NET_SIRCL_TOPOLOGY": SIRCL_TOPOLOGY, "NET_SIRCL_OOB_ADDR": node["management_ip"]}
    if len(nodes) == 2 and not reference:
        # TP2 consolidation: enable fused direct-2 RoCE+wide-residual+mixer,
        # lossless BF12 router/indexer/decay projections, and release-only
        # Strands (zero extra RAM; net frees ~300-500 MiB UMA per rank).
        environment |= {
            "VLLM_ML5_FUSE_ROCE": "1",
            "VLLM_ML5_FUSE_MIXER": "1",
            "VLLM_ML5_BF12_PROJECTIONS": "1",
            "VLLM_ML5_STRANDS": "1",
            "ML5_STRANDS_MIB": "0",
        }
    if len(nodes) >= 3 and not reference and not paged_tp3:
        packed = "1" if len(nodes) == 4 else "0"
        extra_kv = max(0, (kv_gib or 0) - KV_GIB[len(nodes)])
        spare = max(0, node.get("memory_gib", USABLE_GIB + DRIVE_GUARD_GIB) - 108 - extra_kv)
        # Admission includes a 6/14 GiB guard. Account for the stricter
        # entrypoint watchdog (10/16) and another 2 GiB for graph variation
        # before expanding beyond the legacy TP4 allowance.
        legacy = min(128, int(spare * 1024)) if len(nodes) == 4 else 0
        guard_delta = GUARD_GIB[len(nodes)] - (6 if len(nodes) == 3 else 14)
        strands_mib = min(STRANDS_CAP_MIB, max(legacy, int((spare - guard_delta - 2) * 1024)))
        environment |= {"VLLM_ML5_SHORT_PROFILE": "1", "ML5_LOAD_EXCHANGE": "1", "ML5_PREFILL_SCRATCH": "1", "VLLM_ML5_OVERLAP_GATHER": "2",
                        "VLLM_ML5_LONG_DEPTH_COST": "0.10" if len(nodes) == 4 else "0.105",
                        "VLLM_ML5_LANE_DEPTH": packed, "VLLM_ML5_PACKED_VERIFY": packed,
                        "VLLM_ML5_MIN_DEPTH": "2", "VLLM_ML5_BATCH_LONG": "1", "VLLM_ML5_BATCH_SHORT": "1",
                        "VLLM_ML5_FUSE_ROCE": "1", "VLLM_ML5_FUSE_MIXER": "1", "VLLM_ML5_BF12_PROJECTIONS": "1",
                        "VLLM_ML5_SP_RESIDUAL": "2048", "VLLM_ML5_SP_MXFP8_AG": "1",
                        "VLLM_ML5_ORDER_PREFILL": "1", "ML5_STRANDS_MIB": str(strands_mib),
                        "VLLM_ML5_SP_MXFP8_GDP_AG": "1", "VLLM_ML5_SP_MXFP8_QKV_AG": "1",
                        "VLLM_ML5_ROW_ATTENTION": "1", "VLLM_ML5_STRANDS": "1"}
    environment |= {"VLLM_ML5_DEPTH_COST": str(DEPTH_COST[len(nodes)]), "ML5_MIN_FREE_GIB": str(GUARD_GIB[len(nodes)])}
    return ENVIRONMENT | {"VLLM_HOST_IP": node["management_ip"]} | environment | node.get("nccl", {})


def memory_plan(tp, args, available=USABLE_GIB + DRIVE_GUARD_GIB):
    """GiB of memory on a node, by purpose. With one or two nodes, the experts get what the rest leaves."""
    # Preflight uses peak budgets. entrypoint.sh watches actual free memory independently.
    bf16 = args.reference or getattr(args, "pure_bf16_trunk", False) or any(
        name in TRUNK and value != "mxfp8" for name, value in getattr(args, "env", ())
    )
    guard = {4: 11 if bf16 and not args.reference else 14, 3: 2 if bf16 else 6}.get(tp, GUARD_GIB[tp])
    if tp == 3 and paged(tp, args):
        guard = GUARD_GIB[3]
    if getattr(args, "stream", False):
        from astra_stream import budget
        plan = budget(tp)
        if available < sum(plan.values()) + guard:
            plan = budget(tp, compact=True)
        kv = plan.pop("kv")
        return plan | {"KV cache": args.kv_gib or kv, "guard": guard}
    weights, experts = WEIGHTS[tp]
    if bf16:
        weights = 12 if args.reference and tp == 4 else BF16_GIB[tp]
    # The TP4 BF16 control still fits its 1M context at 11 GiB.
    kv = 11 if args.reference and tp == 4 else KV_GIB[tp]
    plan = {"weights": weights, "engine": ENGINE_GIB[tp], "KV cache": args.kv_gib or kv, "guard": guard}
    if paged(tp, args):
        # The opt-in TP3 store uses the TP2 graph grid, with both axes
        # padded to whole b12x tiles (up to 74 GiB per rank on disk).
        profile = min(tp, 2)
        if tp == 3:
            experts = 74
        buffers = STAGING_GIB[profile] + experts * 128 / (37 * 512)
        least = math.ceil(experts * 10 * STEP_TOKENS[profile] / 512 + buffers)  # a step may need as many at once
        if tp == 1:
            least = max(38, least)
            # Single-rank lm_head load peaked 2.45 GiB inside the watchdog
            # with 56 GiB paged. Allow for both head tensors and allocator lag.
            plan["load peak"] = 7
        else:
            # KV is fixed at startup. Large prompts still cross multiple
            # activation, GEMM and expert workspace buckets after a short one.
            plan["prefill peak"] = PREFILL_PEAK_GIB
        room = int(min(available, USABLE_GIB + guard) - sum(plan.values()))
        room = min(room, EXPERT_CAP_GIB[tp])
        experts = float(dict(args.env).get("ML5_EXPERT_GIB") or max(least, min(room, experts + buffers)))
    return plan | {"experts": experts}


# --- Commands on the nodes ----------------------------------------------------------------------


def is_local(node):
    with socket.socket() as s:
        try:
            s.bind((node["management_ip"], 0))
        except OSError:
            return False
    return True


def on(node, *argv, stdin="", ssh=()):
    """Run a command on a node: directly if this is the node, else over ssh through the fabric."""
    if not is_local(node):
        if node.get("local_only"):
            sys.exit(f"{node['name']}: local address unavailable")
        argv = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", *ssh, node["transfer_host"], shlex.join(argv)]
    return subprocess.run(argv, input=stdin, capture_output=True, text=True)


def each(nodes, do):
    """``do(node)`` for all nodes at once, by node name."""
    with ThreadPoolExecutor(len(nodes) or 1) as pool:
        return dict(zip([node["name"] for node in nodes], pool.map(do, nodes), strict=True))


def survey(nodes, asked=None, model=None, packs=None, egress=False):
    """probe.py's facts about every node, or those ``asked``."""

    def ask(node):
        want = {
            "hcas": [*node["roce_subnets"]], "peers": [n["management_ip"] for n in nodes if n is not node],
            "image": IMAGE, "slice": SLICE, "model": model, "packs": packs, "egress": egress, "sircl": [SIRCL_LIBRARY, SIRCL_TOPOLOGY],
        }
        done = on(node, "python3", "-", json.dumps(want), stdin=Path(probe.__file__).read_text())
        return json.loads(done.stdout) if done.returncode == 0 else {"error": f"does not answer: {done.stderr.strip()}"}

    return each(asked or nodes, ask)


# --- Checks -------------------------------------------------------------------------------------


def control_interface(node, facts):
    """The network interface that holds the node's control address, from its GID table."""
    for table in facts["gids"].values():
        for entry in table:
            if gids.gid_ipv4(entry["gid"]) == node["management_ip"]:
                return entry["ndev"]
    return None


def sircl_problems(nodes, node, sircl):
    """What NCCL's relays on two cables lack. They are installed with net-sircl's fabric-tool, and never by us."""
    found = [] if sircl["library"] else [f"no {SIRCL_LIBRARY}"]
    lines = [line.partition("#")[0].split() for line in sircl["topology"].splitlines()]
    hosts, names = [host for line in lines if line[:1] == ["hosts"] for host in line[1:]], [n["name"] for n in nodes]
    if len(hosts) != 3 or ["cabling", "path"] not in lines:
        found.append(f"{SIRCL_TOPOLOGY} does not say `hosts {' '.join(names)}` and `cabling path`")
    elif {*hosts} & {*names} and hosts != names:  # it may also know the nodes by other names
        found.append(f"{SIRCL_TOPOLOGY} is for {' '.join(hosts)}, not {' '.join(names)}")
    relays = json.loads(sircl["relays"] or "{}")  # as fabric-tool has recorded them, until the next boot
    if not relays:
        found.append("net-sircl has no relays here")
    elif (relays.get("position"), relays.get("group")) != (node["rank"], "path:0-1-2"):
        found.append(f"net-sircl's relays are installed for position {relays.get('position')} of {relays.get('group')}, not {node['rank']} of path:0-1-2")
    return found


def node_problems(nodes, node, facts, args):
    """What prevents a start on this node. ``facts`` are those about all nodes that were asked."""
    tp, head, facts = len(nodes), facts.get(nodes[0]["name"], {}), facts[node["name"]]
    if "error" in facts:
        return [facts["error"]]
    found = []
    for hca, subnet in node["roce_subnets"].items():
        if not facts["links"][hca].startswith("4:"):
            found.append(f"{hca} is not active: {facts['links'][hca] or 'no such device'}")
            continue
        try:
            index, _ = gids.select_gid(facts["gids"][hca], subnet, hca)
        except gids.GidSelectionError as error:
            found.append(str(error))
            continue
        if index != GID_INDEX:
            found.append(f"{hca}: the GID is at index {index} instead of {GID_INDEX}, as after a link flap; production needs it at {GID_INDEX} too")
    if tp > 1 and not found and not control_interface(node, facts):
        found.append(f"no ConnectX-7 interface holds {node['management_ip']}")
    for peer, source in facts["routes"].items():
        if not source or not on_fabric(node, source):
            found.append(f"packets to {peer} would leave from {source}, not over a ConnectX-7 cable between these nodes")
    if is_chain(nodes):
        if node["rank"] == 1 and facts["ip_forward"] != "1":
            found.append("net.ipv4.ip_forward is off, and the other two reach each other only through this node")
        if dict(args.env).get("NCCL_NET") == "sircl":  # else it can do without
            found += sircl_problems(nodes, node, facts["sircl"])
    if facts["gpu"] is None:
        found.append("nvidia-smi does not answer")
    elif facts["gpu"]:
        found.append("the GPU is in use: " + "; ".join(facts["gpu"].splitlines()))
    plan = memory_plan(tp, args, facts["memory_gib"])
    if facts["memory_gib"] < sum(plan.values()):
        found.append(f"{facts['memory_gib']:.0f} GiB of memory available, {sum(plan.values()):.0f} needed: {plan}")
    if facts["containers"].get(NAME, "").startswith("Up"):
        found.append(f"container {NAME} is already there ({facts['containers'][NAME]}); stop it first")
    if facts["docker"]["CgroupDriver"] != "systemd":
        found.append(f"docker's cgroup driver is {facts['docker']['CgroupDriver']}, and {SLICE} needs systemd")
    if not facts["image"]:
        found.append(f"no image {IMAGE}; run build_gb10.sh")
    elif head.get("image") and content(facts["image"]) != content(head["image"]):
        found.append(f"its image {IMAGE} is not the one on {nodes[0]['name']}; run build_gb10.sh")
    elif facts.get("egress") != "blocked":
        found.append(f"a container in {SLICE} is not cut off from the Internet (test result: {facts.get('egress')})")
    shards = [name for name in facts["model"] if name.startswith("consolidated-") and name.endswith(".safetensors")]
    if getattr(args, "stream", False):
        required = {"params.json", "tekken.json", "experts.json", "consolidated.safetensors", f"experts-{node['rank']}.bin"}
        if shards or not required.issubset(facts["model"]):
            found.append(f"incomplete or mixed Astra NVMe pack in {args.model_dir}")
    elif len(shards) != CHECKPOINT_FILES or not {"params.json", "tekken.json"} <= {*facts["model"]}:
        why = f"({len(shards)} of {CHECKPOINT_FILES} weight files)" + ", or its mount does not answer" * (not facts["model"])
        found.append(f"{args.model_dir} is not the complete checkpoint {why}")
    elif args.command == "snapshot" and node["head"]:
        size = tp * (plan["weights"] + (0 if paged(tp, args) else plan["experts"]))
        if not facts["model_writable"]:
            found.append(f"cannot write to {args.model_dir}: save the snapshots from a node that has it on its own drive. All nodes can use them")
        elif facts["model_disk_gib"] < size:
            found.append(f"{facts['model_disk_gib']:.0f} GiB free for the snapshots, {size} needed")
    if paged(tp, args) and not getattr(args, "stream", False) and f"experts-{node['rank']}of{tp}.json" not in facts["packs"]:
        flag = " --paged-tp3" if tp == 3 else ""
        found.append(f"no packed experts for --tp {tp} in {args.packs}: write them once with `launch.sh pack --tp {tp}{flag}`, on the node that has this directory on its own drive")
    return found


def content(image):
    """What must be equal on every node. The Id differs between Docker's two image stores."""
    return image["RootFS"]["Layers"], image["Config"].get("Env"), image["Config"].get("Entrypoint")


def check(nodes, args):
    """Give up if anything prevents a start. Else the nodes learn their control interface and free memory. Returns those checked."""
    mine = [here(nodes)] if args.local else nodes
    facts = survey(nodes, mine, args.model_dir, args.packs, egress=True)
    if paged(len(nodes), args):
        # Discovery uses the bounded mount probe. A direct stat on a stalled NFS mount can hang.
        args.stream = len(nodes) < 3 and any("experts.json" in facts[n["name"]].get("model", ()) for n in mine)
        if args.stream and (args.explicit_packs or args.command == "snapshot"):
            sys.exit("an Astra V2 directory already includes its expert packs and common checkpoint")
        check_pager_depth(args)
    if problems := [f"{node['name']}: {p}" for node in mine for p in node_problems(nodes, node, facts, args)]:
        sys.exit("\n".join(problems))
    if is_chain(nodes) and "NCCL_NET" not in dict(args.env):
        if lacking := [f"{node['name']}: {p}" for node in mine for p in sircl_problems(nodes, node, facts[node["name"]]["sircl"])]:
            print("\n".join(lacking), "NCCL uses TCP on all three nodes instead, Sparknet remains enabled for decode", sep="\n")
            for node in mine:
                node["nccl"] = TCP
    for node in mine:
        known = facts[node["name"]]
        if len(nodes) > 1 and paged(len(nodes), args) and not args.stream:
            # Local cluster coordinator processes only see their own measurement. The pager
            # also negotiates the minimum actual slot count at group startup.
            node["pager_available"] = min(facts[n["name"]]["memory_gib"] for n in mine)
        node["memory_gib"], ready = known["memory_gib"], [f"{known['memory_gib']:.0f} GiB of memory"]
        if len(nodes) > 1:
            node["management_interface"] = control_interface(node, known)
            ready.append(f"control on {node['management_interface']}")
        if getattr(args, "stream", False):
            ready.append("Astra V2 native expert pack")
        elif paged(len(nodes), args):
            ready.append(f"{memory_plan(len(nodes), args, node.get('pager_available', known['memory_gib']))['experts']:.0f} GiB of it for experts")
        print(f"{node['name']}: ready, {', '.join(ready)}, no Internet from {SLICE}")
    return mine


def sircl_mounts(environment):
    """A bind mount fails when its source is missing, where a volume would create it on the node."""
    return [f"--mount=type=bind,src={p},dst={p},readonly" for p in (SIRCL, SIRCL_TOPOLOGY) if environment.get("NCCL_NET") == "sircl"]


def fabric(nodes, args):
    """sparknet's test of the collectives, in the image, the slice and the environment of the ranks."""
    if len(nodes) == 1:
        sys.exit("one node has no cables to test")
    check(nodes, args)

    def run(node):
        environment = node_environment(nodes, node, reference=args.reference, kv_gib=args.kv_gib) | dict(args.env)
        command = container.docker_probe_command(
            image=IMAGE, environment=environment,
            rank=node["rank"], world_size=len(nodes), master_addr=nodes[0]["management_ip"], master_port=MASTER_PORT,
            transport=fabric_profile(nodes)[0], extra_args=("--benchmark", "--numerics"),
        )  # fmt: skip
        command[2:2] = ["--cgroup-parent", SLICE, f"--volume={CACHE}:/cache", *sircl_mounts(environment)]
        return on(node, *command)

    done = each(nodes, run)
    failed = {name: "\n".join(d.stderr.splitlines()[-15:]) for name, d in done.items() if d.returncode}
    if failed:
        sys.exit("\n".join(f"{name}:\n{error}" for name, error in failed.items()))
    # NCCL logs to the same stream. The result is the one line with a verdict.
    results = {name: json.loads(next(line for line in d.stdout.splitlines() if '"passed": true' in line)) for name, d in done.items()}
    sums = [[row["prefix_sha256"] for row in result["numerical_checks"]] for result in results.values()]
    if any(s != sums[0] for s in sums):
        sys.exit("the ranks did not get the same bits for the same sum")
    print(f"\n{len(results[nodes[0]['name']]['checks'])} sizes and types: every sum exact, and the same bits on all ranks\n")
    print(summary.markdown({"these cables": summary.cases(results)}))


# --- Starting and stopping -----------------------------------------------------------------------


def rank_command(nodes, node, args):
    """The docker command of one rank, and the environment it reads from stdin.

    The environment stays off the command line: it can hold the API key.
    """
    tp, rank = len(nodes), node["rank"]
    hybrid = tp == 3 and paged(tp, args)
    profile = 2 if hybrid else tp
    environment = node_environment(nodes, node, reference=args.reference, kv_gib=args.kv_gib, paged_tp3=hybrid)
    stream = getattr(args, "stream", False)
    compilation = {}
    available = node.get("pager_available", node.get("memory_gib", USABLE_GIB + DRIVE_GUARD_GIB))
    plan = memory_plan(tp, args, available)
    volumes = [f"{args.model_dir}:/model:ro", f"{CACHE}:/cache"]
    serve = [
        *SERVE, "--kv-cache-memory-bytes", str(plan["KV cache"] * 2**30),
        "--max-model-len", str(65536 if stream and tp == 1 else CONTEXT[tp]), "--max-num-seqs", str(USERS[profile]), "--max-num-batched-tokens", str(8192 if stream else CHUNK[tp]),
        "--tensor-parallel-size", str(tp), "--nnodes", str(tp), "--node-rank", str(rank),
        "--master-addr", nodes[0]["management_ip"], "--master-port", str(MASTER_PORT),
    ]
    if getattr(args, "pure_bf16_trunk", False):
        environment |= BF16
        if tp == 3 and "VLLM_ML5_ROW_ATTENTION" in environment:
            # TP3 pure-BF16 trunk runs with a 2 GiB guard; avoid adding 2.1 GiB of BF16 full-head copies by default.
            environment["VLLM_ML5_ROW_ATTENTION"] = "0"
    fixed = getattr(args, "mtp", None)
    if args.reference:
        environment |= REFERENCE
        serve = override(serve, ["--moe-backend", "humming"])
    else:
        speculation = SPECULATION.copy()
        if fixed is None:
            speculation["num_speculative_tokens_per_batch_size"] = DRAFTS[2 if stream else profile]
            if profile == 4:
                speculation["num_speculative_tokens"] = VERIFY_TOKENS
        else:
            environment["VLLM_ML5_ADAPTIVE_DEPTH"] = "0"
            speculation["num_speculative_tokens"] = fixed
        if fixed != 0:
            serve += ["--speculative-config", json.dumps(speculation)]
        if tp > 1 and not stream:
            serve += ["--no-enable-dbo", *OVERLAP,
                      "--dbo-prefill-token-threshold", str(DBO_THRESHOLD[tp])]
        if tp >= 3 and not hybrid:
            compilation = {
                "compile_sizes": WARM_TOKENS,
                "prefill_cudagraph_capture_token_sizes": [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 14, 16],
                "decode_cudagraph_capture_request_sizes": [1, 2, 3, 4, 8] + ([16] if tp == 4 else []),
            }
    if stream:
        if tp == 2:
            environment["VLLM_ML5_DEPTH_COST"] = "0.2"
        serve.append("--enforce-eager")
        environment.pop("ML5_SNAPSHOT_DIR")
        from astra_stream import budget
        environment |= {"ASTRA_STREAM_DIR": "/model", "VLLM_ML5_OVERLAP_SHARED_EXPERTS": "0"}
        if plan["hot"] < budget(tp)["hot"]:
            environment["ASTRA_STREAM_COMPACT"] = "1"
        if tp == 1:
            environment["VLLM_ML5_L2_PREFETCH_MB"] = "0"
    elif paged(tp, args):
        volumes.append(f"{args.packs or f'{args.model_dir}/{SNAPSHOTS}'}:/packs:ro")
        environment |= {"ML5_EXPERT_STORE": "/packs", "ML5_EXPERT_GIB": str(plan["experts"]), "ML5_EXPERT_STAGING_GIB": str(STAGING_GIB[profile])}
        environment["ML5_PAGER_IO"] = "pread"
        environment["ML5_PAGER_STEP_TOKENS"] = str(STEP_TOKENS[profile])
        environment["VLLM_ML5_SHORT_PROFILE"] = "1"
        environment["ML5_PREFILL_SCRATCH"] = "1"  # release large per-shape quantizer bases after each GEMM
        if profile == 2 and not args.reference and fixed is None:
            environment |= {"VLLM_ML5_LANE_DEPTH": "1", "VLLM_ML5_PACKED_VERIFY": "1"}
        if not args.reference and fixed is None:
            environment["VLLM_ML5_DEPTH_EXPLORE"] = str(DEPTH_EXPLORE)
            if tp == 1:
                # Default to 1 draft on TP1 (avoids extra NVMe miss waves); opt in via --env VLLM_ML5_TP1_TRIALS=1.
                environment["VLLM_ML5_TP1_TRIALS"] = "0"
        users = pager_users(profile, args.vllm) if fixed else USERS[profile]
        compilation["decode_cudagraph_capture_request_sizes"] = list(range(1, users + 1))
        compilation |= {f"max_{kind}_cudagraph_capture_tokens": STEP_TOKENS[profile] for kind in ("prefill", "decode")}
    if compilation:
        serve += ["--compilation-config", json.dumps(compilation)]
    if rank == 0:
        serve += ["--host", node["management_ip"], "--port", str(args.port)]
        if key := os.environ.get("VLLM_API_KEY"):
            environment["VLLM_API_KEY"] = key
    else:
        serve.append("--headless")
    if args.command == "snapshot":
        environment["ML5_SNAPSHOT_CREATE"] = "1"
        if rank == 0:  # the only place a rank can write to, and it is on this node's drive
            volumes.append(f"{args.model_dir}/{SNAPSHOTS}:/model/{SNAPSHOTS}")
    allowance = int(environment.get("ML5_STRANDS_MIB", 0))
    environment |= dict(args.env)
    if "ML5_EXPERT_STORE" in environment:
        # A paged triangle uses the same graph sizes as a pair. Send the
        # physical TP degree to both the scheduler and the host reader.
        environment["ML5_PAGER_TP"] = str(tp)
    if "ML5_STRANDS_MIB" in environment:
        # A manual A/B cap can only reduce the preflight allowance.
        environment["ML5_STRANDS_MIB"] = str(max(0, min(allowance, int(environment["ML5_STRANDS_MIB"]))))
    # The paged default is pread on every runtime. Who asks for
    # io_uring explicitly (--env ML5_PAGER_IO=uring) gets a container that allows it, and only where experts are paged.
    security = ["--security-opt", "seccomp=unconfined"] if "ML5_EXPERT_STORE" in environment and environment.get("ML5_PAGER_IO") == "uring" else []
    command = [
        "docker", "run", "--detach", "--pull", "never", "--name", NAME, "--init", "--cgroup-parent", SLICE, *security,
        "--gpus", "all", "--network", "host", "--ipc", "host", "--device", "/dev/infiniband", "--cap-add", "IPC_LOCK",
        "--ulimit", "memlock=-1", "--ulimit", "stack=67108864", "--ulimit", "nofile=1048576:1048576",
        "--log-driver", "local", "--env-file", "/dev/stdin", *(f"--volume={v}" for v in volumes), *sircl_mounts(environment),
        IMAGE, *override(serve, args.vllm),
    ]
    return command, environment


def override(options, given):
    """The options without those that are given too, and then those. vLLM must see each once."""
    names = {word.partition("=")[0].replace("_", "-").replace("--no-", "--") for word in given if word.startswith("--")}
    kept, keep = [], True
    for word in options:
        if word.startswith("--"):
            keep = word.replace("--no-", "--") not in names
        if keep:
            kept.append(word)
    return kept + given


def start(nodes, args):
    mine, api = check(nodes, args), f"http://{nodes[0]['management_ip']}:{args.port}"
    began = time.monotonic()

    def run(node):
        command, environment = rank_command(nodes, node, args)
        on(node, "docker", "rm", NAME)  # what a crash or a power loss has left. Docker does not remove one that runs
        done = on(node, *command, stdin="".join(f"{k}={v}\n" for k, v in environment.items()))
        return done.stderr.strip() if done.returncode else ""

    if args.local:
        if error := run(*mine):
            sys.exit(f"{mine[0]['name']}: {error}")
        print(f"rank {mine[0]['rank']} of {len(nodes)} has started; the API will be at {api}/v1 once all have")
        return
    errors = each(nodes[1:], run)
    errors[nodes[0]["name"]] = run(nodes[0]) if not any(errors.values()) else "not started"
    failed = {name: error for name, error in errors.items() if error} or wait_until_ready(nodes, api, began)
    if failed:
        each(nodes, lambda node: on(node, "docker", "kill", NAME))
        report = "\n".join(f"{name}:\n{error}" for name, error in failed.items())
        sys.exit(f"{report}\nAll ranks are stopped. `docker logs {NAME}` on each node has the rest; `stop` removes them.")
    print(f"ready after {time.monotonic() - began:.0f} s: {api}/v1")


def pack(node, args):
    """Write all native rank packs to this node's drive."""
    if node["name"] not in PACK_HOSTS:
        sys.exit("write expert packs on A or B only")
    if gpu := survey([node])[node["name"]]["gpu"]:
        sys.exit(f"{node['name']}: the GPU is in use: {gpu}")
    done = subprocess.run([
        "docker", "run", "--rm", "--init", "--pull", "never", "--cgroup-parent", SLICE, "--gpus", "all", "--network", "none",
        f"--volume={args.model_dir}:/model:ro", f"--volume={args.packs}:/packs", IMAGE, "pack", "/model", "/packs", "--tp", str(args.tp),
    ])  # fmt: skip
    if done.returncode:
        sys.exit(done.returncode)


def wait_until_ready(nodes, api, began):
    """Wait for the API. Returns the last log lines of the ranks that died instead, if any."""
    health = ["curl", "--fail", "--silent", "--max-time", "5", f"{api}/health"]
    while time.monotonic() - began < READY_S:
        time.sleep(POLL_S)
        state = each(nodes, lambda node: on(node, "docker", "container", "inspect", "--format", "{{.State.Running}}", NAME))
        dead = [node for node in nodes if (s := state[node["name"]]).stdout.strip() == "false" or missing(s)]
        if dead:
            logs = each(dead, lambda node: on(node, "docker", "logs", "--tail", "40", NAME))
            return {name: done.stdout + done.stderr for name, done in logs.items()}
        if on(nodes[0], "docker", "exec", NAME, *health).returncode == 0:
            return {}
    return {nodes[0]["name"]: f"the API does not answer after {READY_S} s"}


def measured(url, counters, **request):
    """How much one completion adds to the server's counters."""

    def counted():
        text = urlopen(f"{url}/metrics").read().decode()
        return [sum(map(float, re.findall(rf"^vllm:{name}{{.*}} (.+)$", text, re.M))) for name in counters]

    before = counted()
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', '')}"}
    try:
        urlopen(Request(f"{url}/v1/completions", json.dumps(request).encode(), headers)).read()
    except HTTPError as error:  # such as a prompt longer than the context
        sys.exit(f"the server refused: {error.read().decode()}")
    time.sleep(1)  # vLLM counts the last step after it has answered
    return [after - b for after, b in zip(counted(), before)]


def step(url):
    counters = ("request_decode_time_seconds_sum", *(f"spec_decode_num_{n}_total" for n in ("drafts", "draft_tokens", "accepted_tokens")))
    seconds, steps, drafts, accepted = measured(
        url, counters, prompt="The Lighthouse Keeper\n\nChapter 1\n\n", max_tokens=1000, ignore_eos=True
    )
    if not steps or seconds <= 0:
        sys.exit("no timed draft steps, use an idle MTP server")
    tokens = 1 + accepted / steps
    print(f"{1000 * seconds / steps:.1f} ms a step with {drafts / steps:.2f} drafts, {tokens:.2f} tokens a step, {tokens * steps / seconds:.1f} tokens a second")


def prefill(url):
    from pydoc_data.topics import topics  # some systems may lack it, and no other command needs it

    counters = ("request_prefill_kv_computed_tokens_sum", "request_prefill_time_seconds_sum")
    text = "".join(topics.values())  # Python's own manual, half a million characters of English and code
    for characters in (26_000, 102_000, 204_000, 408_000):
        tokens, seconds = measured(url, counters, prompt=text[:characters], max_tokens=1, cache_salt=str(time.time_ns()))
        print(f"{tokens:,.0f} tokens in {seconds:.2f} s, {tokens / seconds:,.0f} tokens a second")


def prefill25(url):
    """Repeat the failure sequence without a restart, a shared prefix or HTTP retries."""
    rng = random.Random(422)
    counters = ("request_prefill_kv_computed_tokens_sum", "request_prefill_time_seconds_sum", "generation_tokens_total")
    for tokens in (6500, 25600, 25600, 64):
        prompt = rng.choices(range(1024, 64000), k=tokens)
        answer = 8 if tokens == 64 else 1
        computed, seconds, generated = measured(
            url, counters, prompt=prompt, max_tokens=answer, ignore_eos=True, temperature=0, cache_salt=str(time.time_ns())
        )
        if generated != answer:
            sys.exit(f"expected {answer} generated tokens, got {generated}")
        if abs(computed - tokens) > 1 or not math.isfinite(computed) or not (0 < seconds < math.inf):
            sys.exit(f"expected a cold {tokens}-token prompt on an idle server, got {computed} tokens in {seconds} s")
        print(f"{computed:,.0f} cold tokens in {seconds:.2f} s, {computed / seconds:,.0f} tokens a second", flush=True)


def missing(done):
    """Whether docker answered that there is no such container. Any other failure may pass."""
    return "no such" in done.stderr.lower()


def stop(nodes):
    """Remove our containers from these nodes."""
    done = each(nodes, lambda node: on(node, "docker", "rm", "--force", NAME))
    failed = {name: d.stderr.strip() for name, d in done.items() if d.returncode and not missing(d)}
    for name in done:
        print(f"{name}: {failed.get(name, 'stopped')}")
    if failed:
        sys.exit(1)


def status(nodes, asked):
    for name, f in survey(nodes, asked).items():
        if "error" in f:
            print(f"{name}: {f['error']}")
            continue
        state = f["containers"].get(NAME, "absent")
        gpu = "nvidia-smi does not answer" if f["gpu"] is None else "; ".join(f["gpu"].splitlines()) or "idle"
        print(f"{name}: {NAME} {state}; {f['memory_gib']:.0f} GiB of memory and {f['disk_gib']:.0f} GiB of disk free; GPU: {gpu}")


# --- The image -----------------------------------------------------------------------------------


def pull_peak(layers, present, keeps_packed):
    """The most disk a node uses while it pulls the layers one at a time.

    ``layers`` are (id, unpacked bytes) pairs. How far a layer compresses is not counted on: it
    travels packed and is unpacked next to that. ``keeps_packed`` says that the packed copy stays.
    """
    used = peak = 0
    for layer, size in layers:
        if layer not in present:
            peak = max(peak, used + 2 * size)
            used += 2 * size if keeps_packed else size
    return peak


def image_layers():
    """(id, unpacked bytes) of each layer of the image on this node."""

    def docker(*argv):
        done = subprocess.run(["docker", *argv], capture_output=True, text=True)
        return done.stdout if done.returncode == 0 else sys.exit(done.stderr.strip())

    layers = json.loads(docker("image", "inspect", IMAGE, "--format", "{{json .RootFS.Layers}}"))
    history = docker("history", "--no-trunc", "--human=false", "--format", "{{.Size}}", IMAGE)
    sizes = [int(size) for size in reversed(history.split()) if int(size)]
    return list(zip(layers, sizes, strict=True))


def push(nodes):
    """Copy this node's image to the others through an ssh tunnel to the registry build_gb10.sh runs.

    A node may lack the room for the packed and the unpacked image together. So the image is a
    chain of tags, each with one layer more, and a node pulls one at a time.
    """
    others = [node for node in nodes if not is_local(node)]
    layers = image_layers()
    tags = [f"{REGISTRY}/{NAME}:p{i + 1}" for i in range(len(layers))]
    facts = survey(others)
    refused = []
    for node in others:
        f = facts[node["name"]]
        if "error" in f:
            refused.append(f"{node['name']}: {f['error']}")
            continue
        store = json.dumps(f["docker"]["DriverStatus"])
        peak = pull_peak(layers, {*f["layers"]}, keeps_packed="containerd.snapshotter" in store) / 2**30
        print(f"{node['name']}: {peak:.1f} GiB at most during the copy, {f['disk_gib']:.1f} GiB free")
        if peak + DISK_RESERVE_GIB > f["disk_gib"]:
            refused.append(f"{node['name']}: {peak:.1f} GiB for the image and {DISK_RESERVE_GIB} GiB in reserve do not fit in {f['disk_gib']:.1f} GiB")
    if refused:
        sys.exit("\n".join(refused))

    def copy(node):
        tunnel = ("-o", "ExitOnForwardFailure=yes", "-R", f"{REGISTRY}:{REGISTRY}")
        steps = [(tunnel, ("docker", "pull", "--quiet", tag)) for tag in tags]
        steps += [((), ("docker", "tag", tags[-1], IMAGE)), ((), ("docker", "rmi", *tags))]
        steps += [((), ("docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"))]
        for ssh, command in steps:
            done = on(node, *command, ssh=ssh)
            if done.returncode:
                return done.stderr.strip()
        old = (facts[node["name"]]["image"] or {}).get("Id")
        if old and old != done.stdout.strip():  # it has lost its tag to the new image
            done = on(node, "docker", "rmi", old)
            if done.returncode:
                print(f"{node['name']}: the previous image still takes up disk: {done.stderr.strip()}")
        return ""

    failed = {name: error for name, error in each(others, copy).items() if error}
    if failed:
        sys.exit("\n".join(f"{name}: {error}" for name, error in failed.items()))


def setting(text):
    name, value = text.split("=", 1)
    if not re.fullmatch(r"[a-zA-Z_]\w*", name) or "\n" in value or "\r" in value:
        raise argparse.ArgumentTypeError("expected one NAME=VALUE")
    return name, value


def pager_users(tp, options):
    """Respect an explicit smaller vLLM concurrency limit in fixed-depth A/B runs."""
    users = USERS[tp]
    for i, word in enumerate(options):
        name, sep, value = word.partition("=")
        if name.replace("_", "-") == "--max-num-seqs":
            value = value if sep else next(iter(options[i + 1:]), "")
            if not value.isdecimal() or not 1 <= int(value) <= USERS[tp]:
                sys.exit(f"fixed-depth paging needs --max-num-seqs in 1..{USERS[tp]}")
            users = int(value)
    return users


def check_pager_depth(args):
    if args.stream:
        return
    profile = min(args.tp, 2)
    users = pager_users(profile, args.vllm)
    if args.mtp and users * (args.mtp + 1) > STEP_TOKENS[profile]:
        sys.exit(f"fixed mtp={args.mtp} exceeds the {STEP_TOKENS[profile]}-token pager limit for {users} users")


def check_target(options):
    """Keep pass-through CLI settings from replacing the target or disabling Pixtral."""
    for i, word in enumerate(options):
        name, sep, value = word.partition("=")
        name = name.replace("_", "-")
        if name in ("--language-model-only", "--model", "--quantization", "-q",
                    "--quantization-config", "--load-format", "--model-impl", "--hf-overrides"):
            sys.exit(f"{name} cannot override the native multimodal target")
        if name == "--limit-mm-per-prompt" or name.startswith("--limit-mm-per-prompt.image"):
            raw = value if sep else next(iter(options[i + 1:]), "")
            try:
                limits = json.loads(raw)
                limit = limits.get("image", 1) if name == "--limit-mm-per-prompt" else limits
                count = limit.get("count", 1) if isinstance(limit, dict) else limit
                if type(count) is int and count > 0:
                    continue
            except (ValueError, AttributeError):
                pass
            sys.exit("Pixtral requires a positive image limit")


def main(argv):
    cut = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser("launch.sh", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", choices=["check", "fabric", "start", "snapshot", "pack", "step", "prefill", "prefill25", "status", "stop", "print", "push"])
    parser.add_argument("--tp", type=int, choices=[4, 3, 2, 1], help="the number of nodes")
    three = parser.add_mutually_exclusive_group()
    three.add_argument("--chain", choices=CHAINS, help="which three (abd)")
    three.add_argument("--triangle", type=Path, help="three-rank inventory with three physical cables")
    parser.add_argument("--pair", choices=PAIRS, help="which two (ab)")
    parser.add_argument("--host", help="which one (spark-node-a)")
    parser.add_argument("--local", action="store_true", help="this node's rank only, without ssh")
    parser.add_argument("--mtp", type=int, choices=[0, 1, 2, 3], help="fixed draft depth for A/B tests, 0 disables speculation (default adaptive)")
    parser.add_argument("--port", type=int, default=API_PORT, help=f"of the API ({API_PORT})")
    parser.add_argument("--model-dir", default=os.environ.get("MODEL_DIR"), help="the checkpoint, at one path on every node (or MODEL_DIR)")
    parser.add_argument("--paged-tp3", action="store_true", help="opt into a native TP3 pack with a four-request paging grid")
    parser.add_argument("--packs", help=f"native packs at one path on every paged rank ({SNAPSHOTS} in the checkpoint)")
    parser.add_argument("--kv-gib", type=int, help=f"KV cache per node, by their number: {KV_GIB}. 1 GiB holds 125,000 tokens, less each request's recurrent states")
    parser.add_argument("--pure-bf16-trunk", action="store_true", help="keep dense weights in BF16 with normal MTP and expert kernels")
    parser.add_argument("--print", dest="print_only", action="store_true", help="alias for the print command")
    parser.add_argument("--reference", action="store_true", help="the trunk in BF16 and no speculation, to compare perplexities with")
    parser.add_argument("-e", "--env", action="append", default=[], type=setting, metavar="NAME=VALUE", help="one more setting for every rank")
    args = parser.parse_args(argv[:cut])
    args.vllm = argv[cut + 1 :]
    check_target(args.vllm)
    if args.print_only:
        args.command = "print"
    for name, value in args.env:
        if name in TRUNK or name in ("VLLM_ML5_LATENT_DOWN", "VLLM_ML5_LATENT_UP"):
            if value not in ("", "mxfp8") or (value and (args.reference or args.pure_bf16_trunk)):
                parser.error(f"{name} conflicts with the selected BF16 or MXFP8 precision")
        if name == "VLLM_ML5_OVERLAP_GATHER" and value not in ("0", "1", "2"):
            parser.error("gather overlap must be 0, 1 or 2")
    which = {tp: name for tp, name in ((3, args.chain or args.triangle), (2, args.pair), (1, args.host)) if name}
    if not args.command and not args.tp and not which:
        parser.print_help()
        return
    tp = args.tp = args.tp or next(iter(which), 4)
    if {*which} - {tp}:
        if args.triangle:
            parser.error("--triangle is for --tp 3")
        parser.error("--chain is for --tp 3, --pair for --tp 2 and --host for --tp 1")
    args.command = args.command or "start"
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in 1..65535")
    if args.local and args.command in ("fabric", "push"):
        parser.error(f"{args.command} reaches the other nodes over ssh, so --local is not for it")
    if args.paged_tp3 and tp != 3:
        parser.error("--paged-tp3 requires --tp 3")
    if not paged(tp, args) and "ML5_EXPERT_STORE" in dict(args.env):
        parser.error("resident ranks have no expert store. For TP3 use --paged-tp3")
    if args.reference and paged(tp, args):
        parser.error("--reference needs all experts in memory: --tp 4 or --tp 3")
    if args.command == "pack" and not paged(tp, args):
        parser.error("four and three nodes hold all experts in memory: pack is for --tp 2 and --tp 1")
    if args.command in ("check", "fabric", "start", "snapshot", "pack", "print") and not args.model_dir:
        parser.error("--model-dir or MODEL_DIR must name the checkpoint directory")
    args.explicit_packs = bool(args.packs)
    args.stream = bool(tp in STAGING_GIB and args.command == "print" and not args.local
                       and "experts.json" in (probe.run("ls", args.model_dir) or "").splitlines())
    if args.command == "print" and not args.local and paged(tp, args):
        check_pager_depth(args)
    args.packs = args.packs or f"{args.model_dir}/{SNAPSHOTS}"
    for name in ("model_dir", "packs"):  # docker would take it for a volume's name
        if (path := getattr(args, name)) and args.model_dir and not path.startswith("/"):
            parser.error(f"--{name.replace('_', '-')} must be an absolute path: {path}")
    if args.triangle:
        if dict(args.env).get("NCCL_NET") == "sircl":
            parser.error("net-sircl relays require --chain")
        nodes = load_triangle(args.triangle)
    else:
        nodes = load_nodes({4: RING, 3: args.chain or "abd", 2: args.pair or "ab", 1: [args.host or "spark-node-a"]}[tp])
    if tp == 1 and nodes[0]["name"] not in PACK_HOSTS:
        parser.error("TP1 requires A or B")
    if args.command == "snapshot" and nodes[0]["name"] not in PACK_HOSTS:
        parser.error("write snapshots on A or B only")
    if args.local:
        for node in nodes:
            node["local_only"] = True
    mine, url = [here(nodes)] if args.local else nodes, f"http://{nodes[0]['management_ip']}:{args.port}"
    match args.command:
        case "check":
            check(nodes, args)
        case "fabric":
            fabric(nodes, args)
        case "start" | "snapshot":
            start(nodes, args)
        case "pack":
            pack(here(nodes), args)
        case "step":
            step(url)
        case "prefill":
            prefill(url)
        case "prefill25":
            prefill25(url)
        case "status":
            status(nodes, mine)
        case "stop":
            stop(mine)
        case "push":
            push(nodes)
        case "print":
            with redirect_stdout(sys.stderr):
                shown = check(nodes, args) if args.local else nodes
            for node in shown:
                command, environment = rank_command(nodes, node, args)
                print(f"# {node['name']}, rank {node['rank']}")
                if not args.local:
                    print(f"# This does not look at the node. A start also names the interface that holds {node['management_ip']}, if there are cables, has")
                    print("# NCCL use TCP on three nodes without relays, and gives experts on a drive as much memory as is free.")
                for name, value in sorted(environment.items()):
                    if SECRET.search(name.removesuffix("_STEP_TOKENS")):
                        value = "<set>"
                    print(f"{name}={value}")
                print(shlex.join(command), "", sep="\n")


if __name__ == "__main__":
    main(sys.argv[1:])
