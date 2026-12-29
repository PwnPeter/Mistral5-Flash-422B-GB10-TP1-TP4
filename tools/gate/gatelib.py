# Adapted by Astra from ring-s8, Apache-2.0. See NOTICE and ../../VERIFY_GB10.md.
"""Shared helpers for the accuracy gate tools (standard library only).

Conventions follow tools/needle.py: the base URL and the API key file are command-line
arguments, the key is read at run time and never printed or written anywhere.
"""
import concurrent.futures
import hashlib
import json
import math
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "mistral-5-flash"
PRECISION = "json-binary64"
HERE = Path(__file__).resolve().parent


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


# Never forward a prompt or a credential through a configured proxy or a redirect.
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect)


def read_key(path: str) -> str:
    # Same rule as the other tools: a bare key or a KEY=value line.
    with open(path) as handle:
        key = handle.read().strip()
        if "\n" in key:
            raise ValueError("the key file must contain one line")
        for prefix in ("VLLM_API_KEY=", "API_KEY=", "KEY="):
            if key.startswith(prefix):
                return key[len(prefix):]
        return key


def post(base_url: str, path: str, body: dict, key: str, timeout: float = 1800, retries: int = 3) -> dict:
    """POST JSON and return the decoded reply. Retries connection errors and 5xx replies."""
    data = json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    for attempt in range(retries + 1):
        request = urllib.request.Request(base_url.rstrip("/") + path, data, headers)
        try:
            with DIRECT.open(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read()[:500].decode("utf-8", "replace")
            if error.code < 500 or attempt == retries:
                raise RuntimeError(f"HTTP {error.code} from {path}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == retries:
                raise RuntimeError(f"request to {path} failed: {error}") from None
        time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def file_sha256(path: str) -> str:
    with open(path, "rb") as handle:
        digest = hashlib.sha256()
        for part in iter(lambda: handle.read(1 << 20), b""):
            digest.update(part)
        return digest.hexdigest()


def ids_sha(ids: list) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]


def load_jsonl(path: str) -> tuple[dict, dict]:
    """Return (meta, records by id). A torn last line from an interrupted run is ignored."""
    meta, records = {}, {}
    if not os.path.exists(path):
        return meta, records
    with open(path, "rb") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if "meta" in row:
                if line_no != 1:
                    raise ValueError(f"{path}: unexpected metadata at line {line_no}")
                meta = row["meta"]
            else:
                if row["id"] in records:
                    raise ValueError(f"{path}: duplicate id at line {line_no}")
                records[row["id"]] = row
    return meta, records


class JsonlWriter:
    """Append-only, thread-safe JSONL output. Writes the meta line when the file is new."""

    def __init__(self, path: str, meta: dict):
        old_meta, records = load_jsonl(path)
        if records and not old_meta:
            raise ValueError(f"{path}: missing metadata")
        if old_meta:
            for field in meta.keys() | old_meta.keys():
                if field != 'started' and old_meta.get(field) != meta.get(field):
                    raise ValueError(f"{path}: changed {field}, use a new output file")
        if os.path.exists(path):
            # drop a torn last line left by an interrupted run, so new records start on a fresh line
            with open(path, "rb+") as handle:
                data = handle.read()
                if data and not data.endswith(b"\n"):
                    handle.truncate(data.rfind(b"\n") + 1)
        self.handle = open(path, "a", encoding="utf-8")
        self.lock = threading.Lock()
        if not old_meta:
            self.write({"meta": meta})

    def write(self, row: dict) -> None:
        line = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        with self.lock:
            self.handle.write(line + "\n")
            self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def run_parallel(items: list, work, writer: JsonlWriter, parallel: int, label: str) -> int:
    """Run work(item) -> record for every item, writing each record as it completes.

    Returns the number of items that failed (they are not written, so a re-run retries them).
    """
    failed = 0
    done = 0
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        futures = {pool.submit(work, item): item for item in items}
        for future in concurrent.futures.as_completed(futures):
            item = futures[future]
            try:
                writer.write(future.result())
                done += 1
            except Exception as error:  # report and carry on; the re-run picks it up
                failed += 1
                print(f"{label} {item['id']}: FAILED {error}", file=sys.stderr, flush=True)
            if (done + failed) % 10 == 0 or done + failed == len(items):
                rate = done / max(time.time() - start, 1e-9)
                print(f"{label}: {done + failed}/{len(items)} ({failed} failed, {rate:.2f}/s)", flush=True)
    return failed


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap_ci(groups: dict, stat, reps: int = 2000, seed: int = 20261219,
                 level: float = 0.95) -> tuple[float, float]:
    """Stratified percentile bootstrap. groups maps stratum -> list of units; stat(units) -> float.

    Units are resampled with replacement within each stratum, so the category mix of the
    prompt set stays fixed, as it is by design.
    """
    rng = random.Random(seed)
    values = []
    strata = [units for units in groups.values() if units]
    for _ in range(reps):
        sample = []
        for units in strata:
            sample.extend(units[rng.randrange(len(units))] for _ in range(len(units)))
        values.append(stat(sample))
    values.sort()
    lo = values[int((1 - level) / 2 * reps)]
    hi = values[min(reps - 1, int((1 + level) / 2 * reps))]
    return lo, hi


def _positions(row, field, tokens):
    positions = row[field]
    if len(positions) != len(tokens):
        raise ValueError(f"{row['id']}: missing {field}")
    for token, (actual, lp, rank, top) in zip(tokens, positions):
        if type(actual) is not int or actual != token or not 0 <= token < 262144:
            raise ValueError(f"{row['id']}: invalid chosen token")
        if rank is not None and (type(rank) is not int or rank < 1):
            raise ValueError(f"{row['id']}: invalid token rank")
        if len(top) != 20 or len({t for t, _ in top}) != 20:
            raise ValueError(f"{row['id']}: incomplete or duplicate top 20")
        if any(type(t) is not int or not 0 <= t < 262144 for t, _ in top):
            raise ValueError(f"{row['id']}: invalid top token id")
        if any(type(v) not in (int, float) or not math.isfinite(v) or v > 0
               for v in [lp, *(v for _, v in top)]):
            raise ValueError(f"{row['id']}: invalid log probability")


def _verified(path, tool):
    meta, rows = load_jsonl(path)
    if meta.get("tool") != tool or meta.get("parallel") != 1 or not meta.get("model"):
        raise ValueError(f"{path}: need a serial {tool} capture")
    if tool == "gate-toolcalls":
        from toolcases import CASES
        from toolcalls import check
        source = HERE / "toolcases.py"
        cases = {case["id"]: case for case in CASES}
    else:
        source = HERE / "prompts.jsonl"
        _, cases = load_jsonl(source)
        mode = {"gate-capture": "candidate", "gate-decode": "collect"}[tool]
        if (meta["mode"] != mode or meta["top"] != 20 or meta["precision"] != PRECISION
                or len(meta["reference_sha256"]) != 64):
            raise ValueError(f"{path}: need unrounded top-20 results from a shared reference")
    if set(cases) != set(rows) or meta["source_sha256"] != file_sha256(source):
        raise ValueError(f"{path}: require all {len(cases)} cases from {source.name}")
    for key, row in rows.items():
        case = cases[key]
        if tool == "gate-toolcalls":
            expected, reasons = check(case, row["reply"], row["finish_reason"])
            if row["kind"] != case["kind"] or row["status"] != expected or row["reasons"] != reasons:
                raise ValueError(f"{key}: tool classification differs from saved reply")
            continue
        prompt, generated = row["prompt_ids"], row["gen_ids"]
        if (row["category"] != case["category"] or not prompt or not generated
                or len(generated) > meta["max_tokens"] or row["finish"] not in ("stop", "length")
                or any(type(t) is not int or not 0 <= t < 262144 for t in prompt + generated)):
            raise ValueError(f"{key}: invalid category, token count, ids or finish reason")
        _positions(row, "positions", generated)
        if tool == "gate-capture":
            if row["seq"] != ids_sha(prompt + generated):
                raise ValueError(f"{key}: token checksum mismatch")
            _positions(row, "prompt_positions", prompt[1:])
        elif row["prompt_seq"] != ids_sha(prompt):
            raise ValueError(f"{key}: prompt checksum mismatch")
    return meta, rows


def pair(ref_path, cand_path, tool=None):
    """Validate both complete collections before computing any verdict."""
    try:
        if os.path.samefile(ref_path, cand_path):
            raise ValueError("use independent captures")
        if tool is None:
            with open(ref_path, "rb") as handle:
                tool = json.loads(handle.readline())["meta"]["tool"]
            if tool not in ("gate-capture", "gate-decode"):
                raise ValueError("need a prefill or decode capture")
        ref_meta, refs = _verified(ref_path, tool)
        cand_meta, cands = _verified(cand_path, tool)
        for key in ("model", "reference_sha256", "prompt_ids_sha", "extra", "max_tokens"):
            if ref_meta.get(key) != cand_meta.get(key):
                raise ValueError(f"mismatched {key}")
        for i in refs:
            if refs[i].get("prompt_ids") != cands[i].get("prompt_ids"):
                raise ValueError(f"{i}: different prompts")
            if tool == "gate-capture" and refs[i]["gen_ids"] != cands[i]["gen_ids"]:
                raise ValueError(f"{i}: different reference continuations")
        return ref_meta, refs, cand_meta, cands
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        print(f"INCONCLUSIVE: {error}", file=sys.stderr)
        raise SystemExit(2) from None
