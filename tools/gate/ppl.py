#!/usr/bin/env python3
"""Wave 1 teacher-forced PPL. Supply the original token JSONL and its trusted SHA-256.

Each line has id, prompt_ids and gen_ids. Only gen_ids count towards the 2,030
scored tokens. A capture.py metadata header is optional. No text retokenization.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import capture
import gatelib

N = 2030
BASE = 1.09078
LIMITS = {4: 0.0008, 3: 0.0015}


def cases(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("untrusted token file")
    rows = {}
    for i, line in enumerate(data.splitlines()):
        row = json.loads(line)
        if i == 0 and set(row) == {"meta"}:
            continue
        name, prompt, gen = row["id"], row["prompt_ids"], row["gen_ids"]
        if (not isinstance(name, str) or not name.strip() or name in rows
                or not isinstance(prompt, list) or not isinstance(gen, list)
                or not prompt or not gen
                or any(type(t) is not int or not 0 <= t < 262144 for t in prompt + gen)):
            raise ValueError("invalid or duplicate case")
        rows[name] = (prompt, gen)
    if sum(len(gen) for _, gen in rows.values()) != N:
        raise ValueError("require exactly 2030 continuation tokens")
    return rows


def validate(record, rows, meta, role):
    if (record["meta"] != meta or record["role"] != role
            or not isinstance(record["label"], str) or not record["label"].strip()
            or not isinstance(record["scores"], dict) or set(record["scores"]) != set(rows)):
        raise ValueError("wrong provenance or incomplete capture")
    values = []
    for name, (_, gen) in rows.items():
        scores = record["scores"][name]
        if not isinstance(scores, list) or len(scores) != len(gen):
            raise ValueError("unpaired token counts")
        for token, (actual, lp) in zip(gen, scores):
            if (type(actual) is not int or actual != token or type(lp) not in (int, float)
                    or not math.isfinite(lp) or lp > 0):
                raise ValueError("invalid token or log probability")
            values.append(lp)
    return values


def run(args):
    rows = cases(args.tokens, args.sha256)
    meta = dict(tool="astra-ppl-2030", sha256=args.sha256, model=args.model,
                precision=gatelib.PRECISION, top=20, parallel=1)
    if args.action == "capture":
        key = gatelib.read_key(args.key_file)
        args.top = meta["top"]
        scores = {}
        for name, (prompt, gen) in rows.items():
            positions = capture.score(args, key, prompt + gen, len(prompt))
            scores[name] = [[t, lp] for t, lp, _, _ in positions]
        record = dict(meta=meta, role=args.role, label=args.label.strip(), scores=scores)
        validate(record, rows, meta, args.role)
        with args.out.open("x") as out:
            json.dump(record, out, allow_nan=False)
        return 0

    ref, cand = [json.loads(p.read_bytes()) for p in (args.bf16, args.candidate)]
    a = validate(ref, rows, meta, "bf16")
    b = validate(cand, rows, meta, "candidate")
    if ref["label"].strip() == cand["label"].strip():
        raise ValueError("require distinct run labels")
    baseline = math.exp(-math.fsum(a) / N)
    if round(baseline, 5) != BASE:
        raise ValueError(f"BF16 PPL {baseline} does not reproduce {BASE}")
    ppl = math.exp(-math.fsum(b) / N)
    paired = math.expm1(math.fsum(x - y for x, y in zip(a, b)) / N)
    outliers = sum(abs(x - y) > 1 for x, y in zip(a, b))
    passed = ppl <= min(BASE, baseline) * (1 + LIMITS[args.tp]) and outliers == 0
    print(json.dumps(dict(verdict="PASS" if passed else "FAIL", tokens=N, bf16=baseline,
                          tp=args.tp, limit_pct=100 * LIMITS[args.tp],
                          candidate=ppl, paired_pct=100 * paired, published_pct=100 * (ppl / BASE - 1),
                          over_one_nat=outliers, over_one_nat_pct=100 * outliers / N,
                          runs=[ref["label"], cand["label"]], **meta), allow_nan=False))
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("--model", default=gatelib.DEFAULT_MODEL)
    sub = parser.add_subparsers(dest="action", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("role", choices=["bf16", "candidate"])
    cap.add_argument("url")
    cap.add_argument("key_file")
    cap.add_argument("out", type=Path)
    cap.add_argument("--label", required=True, help="unique image and configuration identifier")
    compare = sub.add_parser("compare")
    compare.add_argument("bf16", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--tp", type=int, choices=LIMITS, default=4)
    try:
        return run(parser.parse_args())
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError,
            AttributeError, ArithmeticError) as error:
        print(f"INCONCLUSIVE {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
