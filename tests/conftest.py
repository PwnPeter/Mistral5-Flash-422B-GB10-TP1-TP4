# SPDX-License-Identifier: Apache-2.0
"""Give the offline suite the same process isolation under pytest as under tests/run.sh.

Several CPU simulators replace the same vLLM classes, operators and model geometry
at import time. Collecting them together changes the model before any test runs.
Leave collection, filtered runs and individual test invocations to stock pytest.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config):
    root = Path(__file__).resolve().parent
    options = config.option
    if (len(config.args) != 1 or Path(config.args[0]).resolve() != root
            or options.collectonly or options.keyword or options.markexpr or options.xmlpath
            or options.help or options.version):
        return
    args = list(config.invocation_params.args)
    if config.args[0] not in args:
        return
    index = args.index(config.args[0])
    files = sorted({path for pattern in config.getini("python_files") for path in root.rglob(pattern) if path.is_file()})
    if not files:
        return
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")

    def run(path):
        command = [sys.executable, "-m", "pytest", *args[:index], str(path), *args[index + 1:]]
        return subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    failed = []
    with ThreadPoolExecutor(int(os.environ.get("ML5_TEST_JOBS", "3"))) as pool:
        for path, result in zip(files, pool.map(run, files), strict=True):
            print(f"--- {path.relative_to(root)} ---", flush=True)
            print(result.stdout, end="", flush=True)
            if result.returncode:
                failed.append(path.name)
    print(f"{len(files)} isolated pytest modules, {len(failed)} failed", *failed)
    return pytest.ExitCode.TESTS_FAILED if failed else pytest.ExitCode.OK
