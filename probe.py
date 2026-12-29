"""Measure one idle vLLM server's cold-prefix prefill and C1 decode intervals."""
import argparse
import json
import math
from pathlib import Path
import random
import re
import secrets
from statistics import median
import time

from gb10_mistral5_tg_bench import detect_model, request, token_usage

GAUGES = {"num_requests_running", "num_requests_waiting"}
CORE = {"request_prefill_time_seconds_count", "request_prefill_time_seconds_sum",
        "request_prefill_kv_computed_tokens_sum", "request_prompt_tokens_sum",
        "request_decode_time_seconds_sum", "request_generation_tokens_sum",
        "request_num_preemptions_sum", "inter_token_latency_seconds_count"}
SPEC = {"spec_decode_num_drafts_total", "spec_decode_num_draft_tokens_total",
        "spec_decode_num_accepted_tokens_total"}
LINE = re.compile(r"vllm:(\w+)(?:\{.*\})?\s+(\S+)(?:\s+\d+)?")
STEP_PROMPT = "The Lighthouse Keeper\n\nChapter 1\n\n"


def parse_metrics(text):
    counts = {}
    for line in text.splitlines():
        match = LINE.fullmatch(line)
        if match and match[1] in CORE | SPEC | GAUGES:
            name, number = match.groups()
            value = float(number)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {name}")
            counts[name] = counts.get(name, 0) + value
    expected = CORE | GAUGES | (SPEC if SPEC.intersection(counts) else set())
    missing = expected - counts.keys()
    if missing:
        raise ValueError(f"missing vLLM metrics {sorted(missing)}")
    return counts


def snapshot(url):
    with request(url, "/metrics", timeout=30) as resp:
        return parse_metrics(resp.read().decode())


def result(before, after, usage, cold):
    if before.keys() != after.keys() or any(before[k] or after[k] for k in GAUGES):
        raise ValueError("metric set changed or server not idle")
    diff = {k: after[k] - before[k] for k in before}
    if any(n < 0 for n in diff.values()) or diff["request_prefill_time_seconds_count"] != 1:
        raise ValueError("server restarted or concurrent requests detected")
    if any(n != int(n) for k, n in diff.items() if not k.endswith("seconds_sum")):
        raise ValueError("fractional event counts")
    prompt, output = token_usage(usage)
    if (diff["request_prompt_tokens_sum"] != prompt or diff["request_generation_tokens_sum"] != output
            or diff["request_num_preemptions_sum"]):
        raise ValueError("usage disagrees with vLLM counters or request preempted")
    row = dict(prompt_tokens=prompt, completion_tokens=output, deltas=diff)
    if cold:
        seconds = diff["request_prefill_time_seconds_sum"]
        if seconds <= 0 or diff["request_prefill_kv_computed_tokens_sum"] != prompt:
            raise ValueError("cached prompt or invalid prefill time")
        row.update(pp_tps=prompt / seconds)
    else:
        seconds = diff["request_decode_time_seconds_sum"]
        intervals = diff["inter_token_latency_seconds_count"]
        if seconds <= 0 or not 0 < intervals <= output-1:
            raise ValueError("invalid C1 decode intervals")
        row.update(step_ms=1000 * seconds / intervals, tokens_per_step=(output-1) / intervals,
                   decode_tps=(output-1) / seconds)
        drafts = diff.get("spec_decode_num_drafts_total", 0)
        if drafts:
            proposed = diff["spec_decode_num_draft_tokens_total"]
            accepted = diff["spec_decode_num_accepted_tokens_total"]
            if proposed < drafts or accepted > proposed:
                raise ValueError("invalid draft counts")
            row.update(legacy_step_ms=1000 * seconds / drafts, mean_depth=proposed / drafts,
                       mean_acceptance_length=1 + accepted / drafts)
        elif intervals != output - 1 or any(diff.get(k, 0) for k in SPEC):
            raise ValueError("multiple tokens per interval without MTP metrics")
    return row


def measure(url, model, prompt, output):
    cold = isinstance(prompt, list)
    payload = dict(model=model, prompt=prompt, max_tokens=output, ignore_eos=True)
    if cold:
        payload.update(add_special_tokens=False, cache_salt=secrets.token_hex(32), temperature=0)
    before = snapshot(url)
    if any(before[k] for k in GAUGES):
        raise ValueError("another request is active")
    with request(url, "/v1/completions", payload) as resp:
        answer = json.load(resp)
    count, generated = token_usage(answer.get("usage"))
    if generated != output or cold and count != len(prompt):
        raise ValueError("wrong completion or prefill length")
    # The final scheduler counters may publish after the HTTP response.
    deadline = time.monotonic() + 30
    while True:
        time.sleep(0.5)
        after = snapshot(url)
        key = "request_prefill_time_seconds_count"
        if after[key] != before[key] and not any(after[k] for k in GAUGES):
            return result(before, after, answer["usage"], cold)
        if time.monotonic() >= deadline:
            raise TimeoutError("no finished request on an idle server in /metrics")


def corpus(url, model, length):
    # Fixed simulated observations, varied payloads. Tokenization is outside the measured interval.
    rng = random.Random(422)
    ids = []
    start = 0
    while len(ids) < length:
        # Bound each /tokenize call independently of the prompt size for short-context servers.
        text = "".join(
            f"Observation {i} on station {rng.randrange(500)}. The {rng.choice(('old', 'new', 'secondary'))} "
            f"sensor reported {rng.randrange(5000)} samples and a standard deviation of {rng.random():.6f}.\n"
            for i in range(start, start + 256)
        )
        body = dict(model=model, prompt=text, add_special_tokens=not ids)
        with request(url, "/tokenize", body) as resp:
            data = json.load(resp)
        if not data["tokens"] or length >= data["max_model_len"]:
            raise ValueError("prefill size unavailable for this model")
        ids.extend(data["tokens"])
        start += 256
    return ids[:length]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("pp", "step", "both"), default="both")
    parser.add_argument("--sizes", nargs="+", type=int, default=[6500, 25600, 51200])
    parser.add_argument("--decode", type=int, default=1000)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.reps <= 0 or args.decode < 2:
        parser.error("use positive sizes, repetitions and at least two generated tokens")
    model = detect_model(args.base_url)
    report = dict(base_url=args.base_url, model=model, pp={})
    if args.mode != "step":
        ids = corpus(args.base_url, model, max(args.sizes))
        for size in args.sizes:
            runs = [measure(args.base_url, model, ids[:size], 1) for _ in range(args.reps)]
            speed = median(r["pp_tps"] for r in runs)
            report["pp"][str(size)] = dict(median_pp_tps=speed, runs=runs)
            print(f"{size} uncached prompt tokens, median {speed:.2f} tok/s", flush=True)
    if args.mode != "pp":
        runs = [measure(args.base_url, model, STEP_PROMPT, args.decode) for _ in range(args.reps)]
        ms = median(r["step_ms"] for r in runs)
        report["step"] = dict(median_step_ms=ms, runs=runs)
        print(f"C1 decode, median {ms:.3f} ms/output step", flush=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
