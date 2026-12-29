"""Four pretend Sparks: `ssh`, `docker`, `nvidia-smi` and `python3` commands that act on a directory
per node, so that the scripts under test run whole, with their real quoting, pipes and exit codes."""

import json
import os
import sys
from ipaddress import ip_address
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NODES = json.loads((ROOT / "nodes-ring4.example.json").read_text())["nodes"]
FREE_GIB = {"spark-node-a": 916, "spark-node-b": 1331, "spark-node-c": 95, "spark-node-d": 108}
MIB = 4765, 3796, 1557, 938, 811, 858, 550, 6  # the image's layers, as Dockerfile makes them
LAYERS = {f"sha256:layer{i}": size * 2**20 for i, size in enumerate(MIB, 1)}
CHECKPOINT = ["params.json", "tekken.json", *(f"consolidated-{i:05}-of-00013.safetensors" for i in range(1, 14))]
MODEL_DIR = "/models/NemoChonk Flash"  # with a space, for the quoting

COMMAND = r'''#!@PYTHON@ -IS
import json, os, pathlib, subprocess, sys, types

home, tool, args = pathlib.Path("@HOME@"), os.path.basename(sys.argv[0]), sys.argv[1:]
name = os.environ.get("FAKE_NODE", "spark-node-a")
state = json.loads((home / name / "state.json").read_text())
registry, layers = home / "registry.json", @LAYERS@


def log(**more):
    line = json.dumps({"node": name, "tool": tool, "args": args, **more}) + "\n"
    fd = os.open(home / "log.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    os.write(fd, line.encode())


def done(out="", code=0, error=""):
    new = home / name / f"state.{os.getpid()}"  # other commands read it at any time
    new.write_text(json.dumps(state))
    new.replace(home / name / "state.json")
    if out:
        print(out)
    if error:
        print(error, file=sys.stderr)
    sys.exit(code)


def image(which):
    return state["images"].get(state["tags"].get(which, which))


if tool == "ssh":
    log()
    host, command = args[-2:]
    target = host.split("@")[1].removesuffix("-fabric")
    letter = target.split("-")[-1]
    name = next(n.name for n in home.iterdir() if n.is_dir() and (n.name.startswith(target) or n.name.endswith(f"-{letter}")))
    if json.loads((home / name / "state.json").read_text()).get("off"):
        print(f"ssh: connect to host {host}: No route to host", file=sys.stderr)
        sys.exit(255)
    sys.exit(subprocess.run(["sh", "-c", command], env={**os.environ, "FAKE_NODE": name}).returncode)

if tool == "python3":
    if args[:2] == ["-m", "ml5_spark.launch"]:  # launch.sh, on the node this stands for
        run = f"import sys; from ml5_spark import launch; launch.is_local = lambda node: node['name'] == {name!r}; launch.main(sys.argv[1:])"
        os.execv("@PYTHON@", ["@PYTHON@", "-c", run, *args[2:]])
    probe = {"__name__": "probe"}  # the source that arrived on stdin, on this node's /sys and /proc
    exec(sys.stdin.read(), probe)
    probe["source_address"] = state["routes"].get
    probe["shutil"] = types.SimpleNamespace(disk_usage=lambda path: types.SimpleNamespace(free=state["disk"]))
    os.statvfs = lambda path: types.SimpleNamespace(f_flag=os.ST_RDONLY if state["nfs"] else 0)
    print(json.dumps(probe["facts"](json.loads(args[1]), root=home / name)))
    sys.exit()

if tool == "nvidia-smi":
    done(state["gpu"] or "", code=state["gpu"] is None)

if tool == "curl":  # is the registry up?
    log()
    state["registry_in"] = state.get("registry_in", 1) - 1
    done(code=56 if state["registry_in"] > 0 else 0)

two_words = args[0] in ("image", "volume", "container")
verb, rest = (" ".join(args[:2]), args[2:]) if two_words else (args[0], args[1:])
stdin = sys.stdin.read() if "/dev/stdin" in args else ""
log(stdin=stdin)
if verb == "info":
    done(json.dumps(state["docker"]))
if verb == "image inspect":
    which, form = rest[: rest.index("--format")], rest[-1]
    if len(which) == 1 and which[0].startswith("vllm/vllm-openai@sha256:"):
        done("sha256:preloaded", code=state.get("missing_base", 0))
    found = [image(w) for w in which]
    if None in found:
        done(code=1, error="Error: No such image")
    pick = {"{{json .}}": json.dumps, "{{json .RootFS.Layers}}": lambda i: json.dumps(i["RootFS"]["Layers"]), "{{.Id}}": lambda i: i["Id"]}[form]
    done("\n".join(pick(i) for i in found))
if verb == "image ls":
    done("\n".join(state["images"]))
if verb == "history":  # newest first, with the entries that only change settings
    done("\n".join(["0", "0", *(f"{layers[layer]}\n0" for layer in reversed(image(rest[-1])["RootFS"]["Layers"]))]))
if verb == "volume ls":
    done("\n".join(state["volumes"]))
if verb == "ps":
    done("\n".join(f"{n}\t{s}" for n, s in state["containers"].items()))
if verb == "run" and "--detach" in rest:
    called = rest[rest.index("--name") + 1]
    if state.get("run_error"):
        done(code=125, error=state["run_error"])
    if called in state["containers"]:
        done(code=125, error=f'docker: Error response from daemon: Conflict. The container name "/{called}" is already in use')
    state["containers"][called] = "Up 1 second"
    mounted = [arg.removeprefix("--volume=").split(":")[0] for arg in rest if arg.startswith("--volume=")]
    state["volumes"] = sorted({*state["volumes"], *(v for v in mounted if not v.startswith("/"))})  # docker makes those it lacks
    done("0123456789ab")
if verb == "run" and "sparknet.probe.collectives" in rest:
    if state.get("ring_error"):
        done("spark:1:1 [0] NCCL INFO Bootstrap", code=1, error=state["ring_error"])
    rank = int(rest[rest.index("--rank") + 1])
    row = {"dtype": "torch.bfloat16", "elements_per_rank": 5120}
    print("spark:1:1 [0] NCCL INFO Init COMPLETE", json.dumps({"rank": rank, "timing": row}), sep="\n")
    result = {
        "rank": rank, "passed": True, "checks": [row] * 20, "numerical_checks": [{**row, "prefix_sha256": state.get("sum", "c0ffee")}],
        "timings": [{**row, "operation": "all_reduce", "microseconds_per_call": [16 + rank, 40, 17 + rank, 16, 16 + rank]}],
    }
    done(json.dumps(result) + "\nspark:1:1 [0] NCCL INFO Abort COMPLETE")
if verb == "run" and rest[-1].endswith("image_check.py"):
    done(code=state.get("check_fails", 0))
if verb == "run" and "pack" in rest:
    done(f"packed {rest[-1]}", code=state.get("pack_fails", 0))
if verb == "run":
    done(state["egress"])
if verb in ("inspect", "container inspect"):
    if rest[-1] not in state["containers"]:
        if verb == "inspect" and image(f"{rest[-1]}:latest"):  # it takes the name for an image's then
            done(code=1, error='template parsing error: template: :1:8: executing "" at <.State.Running>: map has no entry for key "State"')
        done(code=1, error=f"Error response from daemon: No such container: {rest[-1]}")
    done("false" if state.get("dies") else "true")
if verb == "exec":
    state["health_in"] -= 1
    done(code=0 if state["health_in"] <= 0 else 22)
if verb == "logs":
    done(state.get("logs", ""))
if verb in ("kill", "rm"):
    if state["containers"].get(rest[-1]) is None:
        done(code=1, error=f"Error response from daemon: No such container: {rest[-1]}")
    if verb == "rm" and "--force" not in rest and state["containers"][rest[-1]].startswith("Up"):
        done(code=1, error=f"Error response from daemon: cannot remove container {rest[-1]}: container is running")
    state["containers"][rest[-1]] = "Exited (137)"
    if verb == "rm":
        del state["containers"][rest[-1]]
    done(rest[-1])
if verb == "build":
    part = rest[rest.index("--target") + 1]
    built = {"Id": f"sha256:{part}", "Config": {"Env": ["A=1"]}, "RootFS": {"Layers": [*layers][: int(part[1:])]}}
    state["images"][built["Id"]] = built
    state["tags"][rest[rest.index("--tag") + 1]] = built["Id"]
    done()
if verb == "tag":
    state["tags"][rest[1]] = image(rest[0])["Id"]
    done()
if verb == "push":
    if state.get("registry_in", 0) > 0:
        done(code=1, error="read tcp 127.0.0.1:15000: read: connection reset by peer")
    shelf = json.loads(registry.read_text()) if registry.exists() else {}
    shelf[rest[-1]] = image(rest[-1])
    registry.write_text(json.dumps(shelf))
    done()
if verb == "pull":
    if state.get("pull_error"):
        done(code=1, error=state["pull_error"])
    pulled = json.loads(registry.read_text())[rest[-1]]
    state["images"][pulled["Id"]], state["tags"][rest[-1]] = pulled, pulled["Id"]
    done()
if verb == "rmi":
    for which in rest:
        if which in state["images"]:  # by id: Docker drops the one tag it has together with the image
            state["tags"] = {t: i for t, i in state["tags"].items() if i != which}
            del state["images"][which]
        else:
            gone = state["tags"].pop(which)
            if gone not in state["tags"].values():
                del state["images"][gone]
    done()
raise SystemExit(f"fake docker does not know {args}")
'''


def address(node: dict, hca: str) -> str:
    """This node's address on the cable of ``hca``: the subnet, and the node's own last number."""
    return node["roce_subnets"][hca].removesuffix("0/24") + node["management_ip"].rpartition(".")[2]


def routes(node: dict) -> dict[str, str]:
    """From which of its addresses a node reaches each one of the others. A cable that it is not on is behind the neighbour
    that is: packets for D's end of the cable B-D leave A for B, and those for D's end of D-C leave for C."""
    own = {subnet: address(node, hca) for hca, subnet in node["roce_subnets"].items()}
    out = {}
    for other in NODES:
        for hca, subnet in other["roce_subnets"].items() if other["name"] != node["name"] else ():
            ends = [n for n in NODES if subnet in n["roce_subnets"].values()]
            shared = [s for end in ends for s in end["roce_subnets"].values() if s in own]
            out[address(other, hca)] = own[subnet if subnet in own else shared[0]]
    return out


class Cluster:
    """Everything a start needs is there; a test then breaks what it is about."""

    def __init__(self, directory: str):
        self.home = Path(directory)
        commands = COMMAND.replace("@PYTHON@", sys.executable).replace("@HOME@", directory).replace("@LAYERS@", repr(LAYERS))
        (self.home / "bin").mkdir()
        for tool in ("ssh", "docker", "nvidia-smi", "python3", "curl"):
            (self.home / "bin" / tool).write_text(commands)
            (self.home / "bin" / tool).chmod(0o755)
        self.environment = {**os.environ, "PATH": f"{self.home / 'bin'}:{os.environ['PATH']}", "FAKE_NODE": "spark-node-a"}
        image = {"Id": "sha256:p8", "Config": {"Env": ["A=1"]}, "RootFS": {"Layers": [*LAYERS]}}
        for node in NODES:
            name = node["name"]
            self.set(
                name, routes=routes(node), disk=FREE_GIB[name] * 2**30, gpu="", volumes=["ml5-spark-cache"],
                nfs=name != "spark-node-a",  # who has the checkpoint itself
                docker={"CgroupDriver": "systemd", "DriverStatus": [["Backing Filesystem", "extfs"]], "DockerRootDir": "/"},
                images={image["Id"]: image}, tags={"ml5-spark:latest": image["Id"]},
                containers={"spark-ds41f": "Exited (0) 2 hours ago"}, egress="blocked", health_in=3,
            )  # fmt: skip
            self.memory(name, 116)
            self.write(name, "proc/sys/net/ipv4/ip_forward", "1\n")
            self.write(name, "opt/net-sircl/lib/libnccl-net-sircl.so", "")
            for hca in node["roce_subnets"]:
                self.gid(node, hca, 3)
            self.model(name).mkdir(parents=True)
            for file in CHECKPOINT:
                (self.model(name) / file).touch()

    def set(self, name: str, **changes) -> None:
        path = self.home / name / "state.json"
        path.parent.mkdir(exist_ok=True)
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps({**old, **changes}))

    def state(self, name: str) -> dict:
        return json.loads((self.home / name / "state.json").read_text())

    def write(self, name: str, path: str, text: str) -> None:
        file = self.home / name / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    def memory(self, name: str, gib: float) -> None:
        self.write(name, "proc/meminfo", f"MemTotal:       127535000 kB\nMemFree:         1000000 kB\nMemAvailable:   {int(gib * 2**20)} kB\n")

    def cabled(self, *names: str) -> None:
        """net-sircl is set up for this chain: its cabling file, and what its fabric-tool notes about the relays."""
        for position, name in enumerate(names):
            self.write(name, "etc/net-sircl.topology", f"# as in production\nhosts {' '.join(names)}\ncabling path\n")
            record = {"host": name, "position": position, "group": "path:0-1-2", "members": [0, 1, 2]}
            self.write(name, "run/fabric-table/relay-state.json", json.dumps(record))

    def packed(self, tp: int, *names: str, directory: str = f"{MODEL_DIR}/ml5-ranks") -> None:
        """The experts for one or two nodes are packed, where these nodes see them."""
        for name in names:
            for rank in range(tp):
                self.write(name, f"{directory.lstrip('/')}/experts-{rank}of{tp}.json", "{}")

    def gid(self, node: dict, hca: str, index: int) -> None:
        """The port's table as the kernel fills it: link-local v1 and v2, IPv4 v1 and v2 (at ``index``), then free slots."""
        port = self.home / node["name"] / "sys/class/infiniband" / hca / "ports/1"
        for part in ("gids", "gid_attrs/types", "gid_attrs/ndevs"):
            (port / part).mkdir(parents=True, exist_ok=True)
            for old in (port / part).iterdir():
                old.write_text("")
        (port / "state").write_text("4: ACTIVE\n")
        mapped = "0000:0000:0000:0000:0000:ffff:" + ip_address(address(node, hca)).packed.hex(":", 2)
        local = "fe80:0000:0000:0000:4ebb:47ff:fe00:0001"
        for slot, kind, gid in ((0, "IB/RoCE v1", local), (1, "RoCE v2", local), (2, "IB/RoCE v1", mapped), (index, "RoCE v2", mapped)):
            (port / "gids" / str(slot)).write_text(gid + "\n")
            (port / "gid_attrs/types" / str(slot)).write_text(kind + "\n")
            (port / "gid_attrs/ndevs" / str(slot)).write_text(hca.replace("roce", "en").replace("f0", "f0np0").replace("f1", "f1np1") + "\n")
        (port / "gids/7").write_text("0000:0000:0000:0000:0000:0000:0000:0000\n")

    def model(self, name: str) -> Path:
        return self.home / name / MODEL_DIR.lstrip("/")

    def log(self, tool: str = "docker") -> list[dict]:
        path = self.home / "log.jsonl"
        return [e for e in map(json.loads, path.read_text().splitlines()) if e["tool"] == tool] if path.exists() else []
