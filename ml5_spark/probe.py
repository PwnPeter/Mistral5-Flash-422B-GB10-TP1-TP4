# SPDX-License-Identifier: Apache-2.0
"""What the launcher must know about one node, printed as JSON. It changes nothing on the node.

launch.py pipes this file to `python3 -` on every node, so it needs only the standard library.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

# Run inside the slice. Its nftables rule has to stop this connection.
EGRESS_TEST = """
import socket
try:
    socket.create_connection(("1.1.1.1", 443), 3)
except OSError:
    print("blocked")
else:
    print("open")
"""


def run(*argv):
    """The command's output, or None when it is missing or fails."""
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def gid_table(port):
    """The filled slots of an RDMA port, in the form sparknet.topology.gids reads."""
    table = []
    for slot in port.glob("gids/*"):
        kind = read(port / "gid_attrs/types" / slot.name)
        if kind:  # an empty slot has no readable type
            ndev = read(port / "gid_attrs/ndevs" / slot.name)
            table.append({"index": int(slot.name), "type": kind, "gid": read(slot), "ndev": ndev})
    return sorted(table, key=lambda entry: entry["index"])


def source_address(peer):
    """The local address the kernel would use to reach ``peer``. Nothing is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect((peer, 9))
        except OSError:
            return None
        return s.getsockname()[0]


def facts(want, root=Path("/")):
    ports = {hca: root / "sys/class/infiniband" / hca / "ports/1" for hca in want["hcas"]}
    meminfo = dict(line.split(":", 1) for line in read(root / "proc/meminfo").splitlines())
    docker = json.loads(run("docker", "info", "--format", "{{json .}}") or "{}")
    image = json.loads(run("docker", "image", "inspect", want["image"], "--format", "{{json .}}") or "{}")
    images = (run("docker", "image", "ls", "--quiet") or "").split()
    layers = run("docker", "image", "inspect", *set(images), "--format", "{{json .RootFS.Layers}}") if images else None
    disk = docker.get("DockerRootDir", "/")
    out = {
        "gids": {hca: gid_table(port) for hca, port in ports.items()},
        "links": {hca: read(port / "state") for hca, port in ports.items()},
        "routes": {peer: source_address(peer) for peer in want["peers"]},
        "memory_gib": int(meminfo.get("MemAvailable", "0 kB").split()[0]) / 2**20,
        "gpu": run("nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"),
        "containers": dict(line.split("\t") for line in (run("docker", "ps", "--all", "--format", "{{.Names}}\t{{.Status}}") or "").splitlines()),
        "docker": {key: docker.get(key) for key in ("CgroupDriver", "DriverStatus")},
        "disk_gib": shutil.disk_usage(disk if os.path.exists(disk) else "/").free / 2**30,
        "layers": sorted({layer for line in (layers or "").splitlines() for layer in json.loads(line) or []}),
        "image": {key: image.get(key) for key in ("Id", "RootFS", "Config")} if image else None,
        "volumes": (run("docker", "volume", "ls", "--quiet") or "").split(),
        "ip_forward": read(root / "proc/sys/net/ipv4/ip_forward"),
    }
    library, cabling = (root / path.lstrip("/") for path in want["sircl"])
    relays = read(root / "run/fabric-table/relay-state.json")  # what net-sircl's fabric-tool has installed
    out["sircl"] = {"library": library.exists(), "topology": read(cabling), "relays": relays}
    if want["model"]:
        model = root / want["model"].lstrip("/")
        out["model"] = (run("ls", str(model)) or "").splitlines()  # a mount whose server is off would block us for ever
        out["model_disk_gib"] = shutil.disk_usage(model).free / 2**30 if out["model"] else 0
        out["model_writable"] = bool(out["model"]) and not os.statvfs(model).f_flag & os.ST_RDONLY
    if want["packs"]:
        out["packs"] = (run("ls", str(root / want["packs"].lstrip("/"))) or "").splitlines()
    if want["egress"] and image:
        out["egress"] = run(
            "docker", "run", "--rm", "--network", "host", "--cgroup-parent", want["slice"], "--entrypoint", "python3",
            want["image"], "-c", EGRESS_TEST,
        )
    return out


if __name__ == "__main__":
    print(json.dumps(facts(json.loads(sys.argv[1]))))
