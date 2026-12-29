# SPDX-License-Identifier: Apache-2.0
"""Differential replay for the protected W13 profiles. No model or clock measurements."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

from trace_tp2_depth import load


def trace(path, tp, reader, n, long=False, steps=384, prior=False):
    resident = tp >= 3
    env = dict(VLLM_ML5_MIN_DEPTH="2" if resident else "1", VLLM_ML5_DEPTH_EXPLORE="0" if resident else "256",
               VLLM_ML5_LANE_DEPTH=str(int(tp in (2, 4))), VLLM_ML5_PACKED_VERIFY=str(int(tp in (2, 4))),
               VLLM_ML5_LONG_DEPTH_COST={3: "0.105", 4: "0.10"}.get(tp, "0"),
               ML5_EXPERT_STORE="" if resident else "/packs", ML5_PAGER_TP=str(tp), ML5_PAGER_IO=reader)
    with patch.dict(os.environ, env):
        os.environ.pop("VLLM_ML5_TP1_TRIALS", None)
        if tp == 1:
            os.environ["VLLM_ML5_TP1_TRIALS"] = "0"
        module = load(path, tp)
        c = module.DepthController([3], {1: .27, 2: .2, 3: .14, 4: .12}[tp])
        now = 0.
        module.perf_counter = lambda: now
        ids = {str(i): 3 for i in range(n)}
        decisions = []
        for i in range(steps):
            if i and i % 96 == 0:
                c.new_batch()
            rem = {key: 1 + (127 - i + int(key) * 11) % 128 for key in ids} if long else None
            limit = 2 if (n == 4 and tp < 3) or i % 41 in (17, 18) else 3
            k = c.plan(limit, ids, rem)
            decisions.append((k, tuple(sorted(c.trim))))
            widths = [k - int(key in c.trim) for key in ids]
            if not prior:
                for lane, drafted in enumerate(widths):
                    # Alternate weak, strong and mixed generations. Include drains.
                    accepted = (0, drafted, min(drafted, lane % 4), (i + lane) % (drafted + 1))[i // 24 % 4]
                    c.observe(drafted, accepted, str(lane))
            now += 1 + .11 * (k - 2) + (i % 11) * .002 + (i % 59 == 58)
            c.finished([w + 1 for w in widths], k if c.trim else 0, long_context=long)
    return decisions, c.seconds, c.long_seconds, c.samples, c.packed_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("peers", type=Path, nargs="*")
    args = parser.parse_args()
    for path in [args.seed, *args.peers, args.candidate]:
        columns = ["".join(str(k) for k, _ in trace(path, tp, "", n, steps=8, prior=True)[0])
                   for tp in (3, 4) for n in (1, 4)]
        print(path, "TP3 C1/C4 and TP4 C1/C4", *columns)
    for tp, maximum in ((1, 4), (2, 1), (3, 8), (4, 16)):
        checked = 0
        for reader in (("pread", "uring") if tp < 3 else ("",)):
            for n in range(2 if tp >= 3 else 1, maximum + 1):
                for long in ((False, True) if tp >= 3 and n == 4 else (False,)):
                    case = tp, reader, n, long
                    expected = trace(args.seed, *case)
                    actual = trace(args.candidate, *case)
                    if actual != expected:
                        raise AssertionError(f"protected schedule or prices changed for {case}")
                    checked += len(actual[0])
        print(f"TP{tp} matched {checked} decisions, trims and final price tables")


if __name__ == "__main__":
    main()
