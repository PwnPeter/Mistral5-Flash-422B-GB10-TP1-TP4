"""Measure cold PP, filled-context TG and exact retrieval on an idle server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import secrets
import time

from gb10_mistral5_tg_bench import PROMPTS_RAW, detect_model, request, stream_request, token_usage
from probe import GAUGES, corpus, snapshot


def summarize(rows, before, after, tokens, output, *, cold_decode=False):
    n = len(rows)
    for row in rows:
        if not row["ok"]:
            raise ValueError(row["error"])
        if token_usage(row) != (tokens, output) or row["finish_reason"] != "length":
            raise ValueError("truncated stream or incorrect prompt length")
    if before.keys() != after.keys() or any(before[k] or after[k] for k in GAUGES):
        raise ValueError("metric set changed or server not idle")
    delta = {k: after[k] - before[k] for k in before}
    if (any(v < 0 for v in delta.values()) or delta["request_num_preemptions_sum"]
            or delta["request_prefill_time_seconds_count"] != n
            or delta["request_prompt_tokens_sum"] != n * tokens
            or delta["request_generation_tokens_sum"] != n * output):
        raise ValueError("server restarted, counters contaminated or request preempted")
    computed = delta["request_prefill_kv_computed_tokens_sum"]
    start = min(r["t_start"] for r in rows)
    first = [r["t_first_tok"] for r in rows]
    end = [r["t_end"] for r in rows]
    result = dict(wall_s=max(end) - start, computed_prompt_tokens=computed, streams=rows)
    if output == 1 or cold_decode:
        if computed != n * tokens:
            raise ValueError("cold run reused KV")
        result["pp_tps"] = computed / (max(first) - start)
    if output > 1:
        # Less than one full prompt recomputed across the batch proves every
        # stream reused a prefix, even with only aggregate counters.
        if (not cold_decode and not 0 < computed < tokens) or max(first) >= min(end):
            raise ValueError("cannot verify prefix reuse and concurrent decode")
        result["first_spread_s"] = max(first) - min(first)
        result["agg_decode_tps"] = n * (output - 1) / (max(end) - min(first))
        result["overlap_s"] = min(end) - max(first)
    return result


def batch(url, model, ids, salts, output, *, cold_decode=False):
    before = snapshot(url)
    if any(before[k] for k in GAUGES):
        raise ValueError("another request is active")
    with ThreadPoolExecutor(max_workers=len(salts)) as pool:
        calls = [pool.submit(stream_request, url, "/v1/completions", dict(
            model=model, prompt=ids, add_special_tokens=False, cache_salt=salt,
            temperature=0, max_tokens=output, ignore_eos=True, stream=True,
            stream_options={"include_usage": True},
        )) for salt in salts]
        rows = [call.result() for call in calls]
    key = "request_prefill_time_seconds_count"
    deadline = time.monotonic() + 30
    while True:
        after = snapshot(url)
        if (any(not r["ok"] for r in rows) or time.monotonic() >= deadline
                or after[key] - before[key] >= len(rows) and not any(after[k] for k in GAUGES)):
            return summarize(rows, before, after, len(ids), output, cold_decode=cold_decode)
        time.sleep(0.5)


def insert(ids, message, suffix, percent=50):
    remaining = len(ids) - len(message) - len(suffix)
    if remaining < 2:
        raise ValueError("context too short for the prompt")
    at = remaining * percent // 100
    return ids[:at] + message + ids[at:remaining] + suffix


def retrieval(answer, key, tokens):
    choice, = answer["choices"]
    text = choice["text"].strip()
    size, _ = token_usage(answer["usage"])
    reason = choice["finish_reason"]
    return dict(expected=key, answer=text, prompt_tokens=size, finish_reason=reason,
                exact=reason == "stop" and size == tokens and text == key)


DEPTHS = (10, 35, 65, 90)


def recalled(rows):
    return (tuple(r["percent"] for r in rows) == DEPTHS
            and len({r["expected"] for r in rows if r["exact"]}) == len(DEPTHS))


def needles(url, model, ids, encode):
    question = encode("\n\nWhat is the verification key for Zephyr Observatory? "
                      "Return the exact key alone, without punctuation.\nAnswer:")

    def verify(percent):
        key = secrets.token_hex(8)
        fact = encode(f"\nThe verification key for Zephyr Observatory is {key}.\n")
        payload = dict(model=model, prompt=insert(ids, fact, question, percent), add_special_tokens=False,
                       max_tokens=64, temperature=0, stop=["\n"], cache_salt=secrets.token_hex(32))
        with request(url, "/v1/completions", payload) as resp:
            return dict(percent=percent, **retrieval(json.load(resp), key, len(ids)))

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(verify, DEPTHS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=100000)
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    url = args.base_url
    model = detect_model(url)

    def encode(text):
        with request(url, "/tokenize", dict(model=model, prompt=text, add_special_tokens=False)) as resp:
            data = json.load(resp)
        if args.tokens + 512 > data["max_model_len"] or not data["tokens"]:
            raise ValueError("need space for the prompt plus 512 generated tokens")
        return data["tokens"]

    suffix = encode("\n\n" + PROMPTS_RAW["prose"])
    ids = corpus(url, model, args.tokens)
    prompt = insert(ids, [], suffix)
    report = dict(model=model, tokens=args.tokens)
    for n in (1, 4):
        salts = [secrets.token_hex(32) for _ in range(n)]
        cold = batch(url, model, prompt, salts, 1)
        warm = batch(url, model, prompt, salts, 512)
        report[f"c{n}"] = dict(cold=cold, warm=warm)
        print(f"C{n} cold PP {cold['pp_tps']:.1f} tok/s, filled TG {warm['agg_decode_tps']:.1f} tok/s", flush=True)

    # Fresh salts exercise admission plus the transition to concurrent decode.
    burst = batch(url, model, prompt, [secrets.token_hex(32) for _ in range(4)], 512, cold_decode=True)
    report["c4"]["burst"] = burst
    print(f"C4 from cold PP {burst['pp_tps']:.1f} tok/s, TG {burst['agg_decode_tps']:.1f} tok/s, "
          f"first tokens {burst['first_spread_s']:.3f}s apart", flush=True)
    report["needles"] = needles(url, model, ids, encode)
    report["ok"] = recalled(report["needles"])
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["ok"]:
        raise SystemExit("failed exact retrieval or wrong context length")
    print("PASS exact retrieval 4/4")


if __name__ == "__main__":
    main()
