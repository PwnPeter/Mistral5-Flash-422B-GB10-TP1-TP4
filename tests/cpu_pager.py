"""The expert pager on a machine without a GPU: csrc/ml5_pager.c as the image has it, with its thread and its reads,
the kernels of csrc/ml5_pager.cu on tests/cuda_shim, and stand-ins for CUDA's streams, where a launch is over when it
returns. `pager` is ml5_spark/pager.py on top of these."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_tmp = tempfile.TemporaryDirectory()
os.environ["XDG_CACHE_HOME"] = _tmp.name  # for the counts of uses


def _compile(directory: str = _tmp.name, *host_flags: str) -> str:
    """The library, with reads and copies so small that a record of these tests takes several."""
    host, kernels, library = (f"{directory}/{name}" for name in ("host.o", "kernels.o", "libml5_pager.so"))
    subprocess.run(
        ["clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread", "-fPIC", "-D_GNU_SOURCE", *host_flags,
         "-DPIECE_BYTES=32768u", "-include", ROOT / "tests/cuda_shim/slow_drive.h", "-c", "-o", host, ROOT / "csrc/ml5_pager.c"],
        check=True,
    )  # fmt: skip
    subprocess.run(
        ["clang++", "-x", "c++", "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Werror", "-Wno-unknown-pragmas", "-DML5_CPU_SHIM",
         "-DML5_PAGER_THREADS=4", "-DML5_PAGER_FILL_BLOCKS=2", "-DML5_PAGER_PART_BYTES=32768u", "-I", ROOT / "tests/cuda_shim",
         "-fPIC", "-c", "-o", kernels, ROOT / "csrc/ml5_pager.cu"],
        check=True,
    )  # fmt: skip
    subprocess.run(["clang++", "-shared", "-o", library, host, kernels], check=True)
    return library


if "ML5_PAGER_LIB" not in os.environ:
    os.environ["ML5_PAGER_LIB"] = _compile()

import torch  # noqa: E402

from ml5_spark import pager  # noqa: E402

torch.cuda.is_current_stream_capturing = lambda: False


class Event:
    record = wait = lambda self, stream=None: None
    def synchronize(self): ...

    query = lambda self: True  # noqa: E731


class Stream:
    cuda_stream = 0

    def __init__(self, device=None): ...

    def wait_event(self, event): ...

    def record_event(self) -> Event:
        return Event()

    def synchronize(self): ...


pager.Event, pager.Stream, pager.current_stream = Event, Stream, Stream
pager.REPORT_S = 1e6  # on a slow machine, a test would begin with the uses that another one saved after a minute
