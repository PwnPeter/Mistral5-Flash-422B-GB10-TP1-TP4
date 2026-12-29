# SPDX-License-Identifier: Apache-2.0
"""Replay the same C4 retirements across trusted copies of ml5_spark/depth.py.

Times are dimensionless inputs. Keep acceptance at the initial prior and
interchange only the resulting uniform prices to isolate a scheduling change.
This diagnostic does not estimate model throughput.
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path
from unittest.mock import patch


def load(path, index):
    name = f"trace_depth_{index}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def replay(module, cold):
    control = module.DepthController([3], .2)
    now = 0.
    module.perf_counter = lambda: now
    scheduled = dict.fromkeys("abcd", 2)
    # Force identical retirements so every scheduler sees the same samples.
    # The first step after a switch cannot contribute a timing interval.
    for count, k, interval in ((3, 1, 1.), (3, 2, 1.05), (cold, 2, 1.45)):
        for _ in range(count):
            control.plan(2, scheduled)
            now += interval
            control.finished([k + 1] * 4)
    assert control.samples == {(4, 1): 2, (4, 2): 2 + cold}
    return control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+", help="trusted depth.py source files in comparison order")
    paths = parser.parse_args().sources
    with patch.dict(os.environ, ML5_EXPERT_STORE="/packs", ML5_PAGER_TP="2", ML5_PAGER_IO="pread",
                    VLLM_ML5_MIN_DEPTH="1",
                    VLLM_ML5_LANE_DEPTH="1", VLLM_ML5_PACKED_VERIFY="1", VLLM_ML5_DEPTH_EXPLORE="256"):
        os.environ.pop("VLLM_ML5_TP1_TRIALS", None)
        print("Rows select the scheduler. Columns supply the C4 uniform prices in input order.")
        for cold in (6, 7):
            print(f"Consecutive slower intervals: {cold}")
            controls = [replay(load(path, i), cold) for i, path in enumerate(paths)]
            for path, control in zip(paths, controls, strict=True):
                decisions = []
                for other in controls:
                    with patch.object(control, "seconds", other.seconds.copy()):
                        decisions.append(control.plan(2, dict.fromkeys("abcd", 2)))
                print(f"{path} K1={control.seconds[4, 1]:.6f} K2={control.seconds[4, 2]:.6f} drafts={decisions}")


if __name__ == "__main__":
    main()
