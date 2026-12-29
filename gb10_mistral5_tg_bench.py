#!/usr/bin/env python3
"""Apples-to-apples Prose, Code & JSON TG benchmark for Mistral 5 Flash on GB10."""

import argparse
import concurrent.futures
from contextlib import contextmanager
import http.client
import json
import os
import re
import socket
import statistics
import time

PROMPTS_CHAT = {
    "prose_fr": (
        "Rédige un essai structuré d'environ 450 mots en français expliquant comment les réseaux "
        "RDMA RoCEv2 sans switch (en anneau matériel ConnectX-7) réduisent la latence d'inférence "
        "tensor-parallel pour les grands modèles MoE, en comparant les compromis entre topologie "
        "en anneau, précision MXFP4 et décodage spéculatif MTP. Réponds directement sans préambule."
    ),
    "code_py": (
        "Écris un module Python 3.12 complet et propre implémentant un ordonnanceur asynchrone "
        "de requêtes LLM avec token-bucket par modèle, bascule automatique cross-host sur HTTP 429/503, "
        "circuit-breaker à fenêtre glissante et agrégation de métriques (p50/p95/tok/s). "
        "Utilise uniquement la bibliothèque standard Python, avec annotations de types complètes."
    ),
    "json_struct": (
        "Génère uniquement un tableau JSON valide de 12 entrées décrivant des nœuds d'un cluster IA "
        "avec les clés exactes: id, hostname, role, gpu_arch, vram_gib, link_gbps, status, active_slots, "
        "temperature_c, power_w. Aucun texte avant ni après le JSON."
    ),
}

PROMPTS_RAW = {
    "prose": (
        "# Architectural Analysis: Switchless RDMA Rings for Sparse MoE Inference\n\n"
        "In distributed tensor-parallel inference across four unified-memory Grace Blackwell nodes, "
        "the all-reduce collective sits directly on the critical path of every decoder layer. "
        "When four workstations are cabled in a closed 200GbE RoCEv2 ring without an Ethernet switch, "
        "each rank communicates directly with its two immediate neighbors while traffic to the opposite "
        "node traverses one intermediate NIC via hardware hairpin offload. Below is a detailed technical "
        "explanation covering bandwidth budgets, tail latency, and speculative decoding interaction:\n\n"
        "1. Collective Latency and Ring Symmetry:\n"
    ),
    "code": (
        '"""Async sliding-window rate limiter, circuit breaker, and multi-host LLM router.\n'
        'Standard library only. Full type annotations and clean dataclasses.\n'
        '"""\n\n'
        "from __future__ import annotations\n\n"
        "import asyncio\n"
        "import collections\n"
        "import dataclasses\n"
        "import time\n"
        "from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional\n\n\n"
        "@dataclasses.dataclass\n"
        "class BackendState:\n"
    ),
    "json": (
        "```json\n"
        "[\n"
        '  {"id": 1, "hostname": "spark-node-a", "role": "rank0", "gpu_arch": "sm_121", '
        '"vram_gib": 128, "link_gbps": 200, "status": "online", "active_slots": 4, '
        '"temperature_c": 54, "power_w": 92},\n'
    ),
}


TIMEOUT = 14400  # NVMe streaming can take much longer than a resident run.


@contextmanager
def request(base_url, path, payload=None, timeout=TIMEOUT):
    # Direct connection, no HTTP proxy or redirects. Only send credentials on the API host.
    match = re.fullmatch(r"http://(localhost|127\.0\.0\.1|192\.168\.(?:180\.1|182\.2|184\.3|186\.4)):(\d{1,5})/?", base_url)
    if not match:
        raise ValueError("use http://127.0.0.1:PORT or the selected CX7 rank-0 origin")
    host = "127.0.0.1" if match[1] == "localhost" else match[1]
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("VLLM_API_KEY"):
        if not key.isascii() or not key.isprintable():
            raise ValueError("invalid VLLM_API_KEY")
        with socket.socket() as check:
            check.bind((host, 0))
        headers["Authorization"] = "Bearer " + key
    conn = http.client.HTTPConnection(host, int(match[2]), timeout=timeout)
    try:
        body = json.dumps(payload).encode() if payload is not None else None
        conn.request("POST" if body else "GET", path, body=body, headers=headers)
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status} for {path}")
            yield response
    finally:
        conn.close()


def token_usage(usage):
    if not isinstance(usage, dict):
        raise ValueError("missing usage")
    counts = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("invalid or missing prompt/completion token usage")
    return counts


def detect_model(base_url: str) -> str:
    with request(base_url, "/v1/models", timeout=30) as resp:
        return json.load(resp)["data"][0]["id"]


def stream_request(base_url: str, path: str, payload: dict, timeout: int = TIMEOUT) -> dict:
    t_start = time.perf_counter()
    t_first_tok = None
    chunks = 0
    reasoning_chars = 0
    content_chars = 0
    content_preview = []
    usage = None
    finish_reason = None

    try:
        with request(base_url, path, payload, timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                evt = json.loads(data_str)
                if "error" in evt:
                    raise ValueError("stream reported an error")
                if isinstance(evt.get("usage"), dict):
                    usage = evt["usage"]
                choices = evt.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                # /v1/chat/completions delta vs /v1/completions text
                delta = c0.get("delta") or {}
                txt = c0.get("text")
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                ct = delta.get("content") or (txt if isinstance(txt, str) else "")
                now = time.perf_counter()
                if rc or ct:
                    chunks += 1
                    if t_first_tok is None:
                        t_first_tok = now
                    if rc:
                        reasoning_chars += len(rc)
                    if ct:
                        content_chars += len(ct)
                        if len(content_preview) < 40:
                            content_preview.append(ct)
            else:
                raise ValueError("stream ended without [DONE]")
            t_end = time.perf_counter()
            prompt_toks, comp_toks = token_usage(usage)
            if t_first_tok is None or finish_reason not in ("length", "stop"):
                raise ValueError("stream lacks visible output or normal finish")
    except Exception as e:
        return {"ok": False, "error": str(e)}

    ttft_s = t_first_tok - t_start
    decode_s = t_end - t_first_tok
    decode_tps = ((comp_toks - 1) / decode_s) if (comp_toks and comp_toks > 1 and decode_s > 0) else 0.0
    e2e_tps = (comp_toks / (t_end - t_start)) if (comp_toks and t_end > t_start) else 0.0

    return {
        "ok": True,
        "t_start": t_start,
        "t_first_tok": t_first_tok,
        "t_end": t_end,
        "wall_s": round(t_end - t_start, 3),
        "ttft_s": round(ttft_s, 3),
        "decode_s": round(decode_s, 3),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "chunks": chunks,
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "reasoning_chars": reasoning_chars,
        "content_chars": content_chars,
        "finish_reason": finish_reason,
        "preview": "".join(content_preview)[:120].replace("\n", "\\n"),
    }


def run_batch(base_url: str, path: str, payload: dict, concurrency: int) -> dict:
    if concurrency == 1:
        r = stream_request(base_url, path, payload)
        return r
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(stream_request, base_url, path, payload) for _ in range(concurrency)]
        res = [f.result() for f in futs]
    t1 = time.perf_counter()
    ok_res = [r for r in res if r.get("ok")]
    if len(ok_res) != concurrency:
        return {"ok": False, "concurrency": concurrency, "results": res}
    first_tok_min = min(r["t_first_tok"] for r in ok_res if r["t_first_tok"] is not None)
    first_tok_max = max(r["t_first_tok"] for r in ok_res)
    end_min = min(r["t_end"] for r in ok_res)
    end_max = max(r["t_end"] for r in ok_res)
    if first_tok_max >= end_min:
        return {"ok": False, "concurrency": concurrency, "error": "no shared decode interval", "results": res}
    tot_toks = sum(r["completion_tokens"] for r in ok_res)
    tot_dec_toks = sum(max(0, r["completion_tokens"] - 1) for r in ok_res)
    agg_decode_tps = tot_dec_toks / max(1e-6, (end_max - first_tok_min))
    agg_e2e_tps = tot_toks / max(1e-6, (t1 - t0))
    return {
        "ok": True,
        "concurrency": concurrency,
        "wall_s": round(t1 - t0, 3),
        "first_spread_s": round(first_tok_max - first_tok_min, 4),
        "last_spread_s": round(end_max - end_min, 4),
        "overlap_s": round(end_min - first_tok_max, 4),
        "ttft_med_s": round(statistics.median(r["ttft_s"] for r in ok_res), 3),
        "per_user_decode_tps_med": round(statistics.median(r["decode_tps"] for r in ok_res), 2),
        "agg_decode_tps": round(agg_decode_tps, 2),
        "agg_e2e_tps": round(agg_e2e_tps, 2),
        "total_tokens": tot_toks,
        "min_content_chars": min(r["content_chars"] for r in ok_res),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--skip-raw", action="store_true")
    args = ap.parse_args()

    if args.reps <= 0:
        ap.error("--reps must be positive")
    model = detect_model(args.base_url)
    print(f"[{args.label}] Detected model: {model} at {args.base_url}", flush=True)

    # Warmup
    warm = stream_request(
        args.base_url,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": "Say hello in five words."}],
            "max_tokens": 32,
            "temperature": 1.0,
            "reasoning_effort": "low",
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    print(f"[{args.label}] Warmup: ok={warm.get('ok')} toks={warm.get('completion_tokens')} tg={warm.get('decode_tps')}", flush=True)

    if not warm["ok"]:
        raise SystemExit(warm["error"])

    report = {
        "label": args.label,
        "base_url": args.base_url,
        "model": model,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "chat_c1_low": {},
        "chat_c4_low": {},
        "chat_c1_high": {},
        "raw_c1": {},
        "raw_c4": {},
    }

    # 1. Chat C1 (reasoning_effort=low, temp=1.0, max_tokens=512)
    for name, prompt in PROMPTS_CHAT.items():
        reps = 2 if name == "json_struct" else args.reps
        runs = []
        for i in range(reps):
            r = stream_request(
                args.base_url,
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 512,
                    "temperature": 1.0,
                    "seed": 42 + i,
                    "reasoning_effort": "low",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            runs.append(r)
            print(
                f"  chat C1 low {name} #{i+1}: ok={r.get('ok')} tg={r.get('decode_tps')} "
                f"ttft={r.get('ttft_s')}s toks={r.get('completion_tokens')} "
                f"rc={r.get('reasoning_chars')} ct={r.get('content_chars')}",
                flush=True,
            )
        ok_runs = [x for x in runs if x.get("ok")]
        report["chat_c1_low"][name] = {
            "median_decode_tps": round(statistics.median(x["decode_tps"] for x in ok_runs), 2) if ok_runs else None,
            "median_ttft_s": round(statistics.median(x["ttft_s"] for x in ok_runs), 3) if ok_runs else None,
            "runs": runs,
        }

    # 2. Chat C4 (Prose & Code, reasoning_effort=low, max_tokens=512)
    for name in ("prose_fr", "code_py"):
        r = run_batch(
            args.base_url,
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": PROMPTS_CHAT[name]}],
                "max_tokens": 512,
                "temperature": 1.0,
                "reasoning_effort": "low",
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            concurrency=4,
        )
        report["chat_c4_low"][name] = r
        print(
            f"  chat C4 low {name}: ok={r.get('ok')} agg_tg={r.get('agg_decode_tps')} "
            f"per_user={r.get('per_user_decode_tps_med')} ttft={r.get('ttft_med_s')}s",
            flush=True,
        )

    # 3. Chat C1 high reasoning (Prose & Code, max_tokens=768)
    for name in ("prose_fr", "code_py"):
        r = stream_request(
            args.base_url,
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": PROMPTS_CHAT[name]}],
                "max_tokens": 768,
                "temperature": 1.0,
                "seed": 42,
                "reasoning_effort": "high",
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        report["chat_c1_high"][name] = r
        print(
            f"  chat C1 high {name}: ok={r.get('ok')} tg={r.get('decode_tps')} "
            f"ttft={r.get('ttft_s')}s toks={r.get('completion_tokens')} "
            f"rc={r.get('reasoning_chars')} ct={r.get('content_chars')}",
            flush=True,
        )

    # 4. Raw /v1/completions (matching dgpp's greedy/direct decode sweep: 256 tokens, 0 reasoning)
    if not args.skip_raw:
        for name, prompt in PROMPTS_RAW.items():
            reps = 2 if name == "json" else args.reps
            runs = []
            for i in range(reps):
                r = stream_request(
                    args.base_url,
                    "/v1/completions",
                    {
                        "model": model,
                        "prompt": prompt,
                        "max_tokens": 256,
                        "temperature": 0.0,
                        "seed": 42,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                )
                runs.append(r)
                print(
                    f"  raw C1 {name} #{i+1}: ok={r.get('ok')} tg={r.get('decode_tps')} "
                    f"ttft={r.get('ttft_s')}s toks={r.get('completion_tokens')} err={r.get('error','')[:60]}",
                    flush=True,
                )
                if not r.get("ok"):
                    break
            ok_runs = [x for x in runs if x.get("ok")]
            report["raw_c1"][name] = {
                "median_decode_tps": round(statistics.median(x["decode_tps"] for x in ok_runs), 2) if ok_runs else None,
                "median_ttft_s": round(statistics.median(x["ttft_s"] for x in ok_runs), 3) if ok_runs else None,
                "runs": runs,
            }
        # Raw C4 Prose & Code if C1 worked
        if report["raw_c1"].get("prose", {}).get("median_decode_tps"):
            for name in ("prose", "code"):
                r = run_batch(
                    args.base_url,
                    "/v1/completions",
                    {
                        "model": model,
                        "prompt": PROMPTS_RAW[name],
                        "max_tokens": 256,
                        "temperature": 0.0,
                        "seed": 42,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                    concurrency=4,
                )
                report["raw_c4"][name] = r
                print(
                    f"  raw C4 {name}: ok={r.get('ok')} agg_tg={r.get('agg_decode_tps')} "
                    f"per_user={r.get('per_user_decode_tps_med')} ttft={r.get('ttft_med_s')}s",
                    flush=True,
                )

    report["ok"] = all(
        run["ok"]
        for section in ("chat_c1_low", "chat_c4_low", "chat_c1_high", "raw_c1", "raw_c4")
        for cell in report[section].values()
        for run in cell.get("runs", [cell])
    )
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[{args.label}] Saved report to {args.out}", flush=True)
    if not report["ok"]:
        raise SystemExit("incomplete TG report, reject this run")


if __name__ == "__main__":
    main()
