"""vLLM's files as the image has them: the pinned originals, patched by the Dockerfile's own command."""

import __future__
import ast
import fcntl
import hashlib
import re
import shutil
import subprocess
import tarfile
import tempfile
from functools import cache
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
ORIGINALS = ROOT / "tests/fixtures/vllm-124544149d2b-python.tar.xz"  # git archive of its Python files
B12X = ROOT / "third_party/ring-s8/b12x-84fa0d61.tar.gz"


@cache
def patch_run() -> tuple[Path, str]:
    """The directory that stands for site-packages, and what the patch command said in it.

    The tests share one tree, named after all that goes into it: each file of tests is a process of its own."""
    command = re.search(r"grep -v '\^#' /ml5/patches/series \| while .*?; done", (ROOT / "Dockerfile").read_text())[0]
    patches = sorted([*ROOT.glob("patches/*"), *ROOT.glob("third_party/ring-s8/patches/*")])
    sources = [ORIGINALS, B12X, *patches]
    key = hashlib.sha256(command.encode() + b"".join(hashlib.sha256(path.read_bytes()).digest() for path in sources)).hexdigest()
    work = ROOT / ".work.nosync/patched"
    work.mkdir(parents=True, exist_ok=True)
    site = work / key[:16]
    with open(work / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not site.exists():
            for old in work.iterdir():
                if old.is_dir():
                    shutil.rmtree(old)
            new = Path(tempfile.mkdtemp(dir=work))
            for archive in (ORIGINALS, B12X):
                with tarfile.open(archive) as tar:
                    tar.extractall(new, filter="data")
            script = "set -eo pipefail; " + command.replace("/ml5/", f"{ROOT}/")
            done = subprocess.run(["bash", "-c", script], cwd=new, capture_output=True, text=True)
            assert done.returncode == 0, done.stdout + done.stderr
            (new / "patch.log").write_text(done.stdout + done.stderr)
            new.rename(site)
    return site, (site / "patch.log").read_text()


def site_packages() -> Path:
    return patch_run()[0]


def pieces(path: Path, *names: str, **space) -> SimpleNamespace:
    """Functions, classes and methods ("Class.method") of a vLLM file, given only what is in ``space``:
    importing vLLM takes CUDA."""
    tree = ast.parse(path.read_text())
    inside = {f"{c.name}.{f.name}": f for c in tree.body if isinstance(c, ast.ClassDef) for f in c.body if isinstance(f, ast.FunctionDef)}
    nodes = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef)} | inside
    flags = __future__.annotations.compiler_flag  # annotations may name what is not there
    exec(compile(ast.Module([nodes[name] for name in names], []), str(path), "exec", flags), space)
    return SimpleNamespace(**{name.rpartition(".")[2]: space[name.rpartition(".")[2]] for name in names})
