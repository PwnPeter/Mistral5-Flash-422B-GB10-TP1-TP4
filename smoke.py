"""Functional gate. Uses only synthetic inputs and never executes model output."""
import argparse
import base64
import json
import re
import secrets
import struct
import zlib

from gb10_mistral5_tg_bench import detect_model, request, token_usage


def image():
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag+data))
    rows = (b"\0" + b"\xff\0\0"*280 + b"\0\0\xff"*280)*560
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 560, 560, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64,"+base64.b64encode(png).decode()}}


def check(post):
    def chat(text, effort="low", **fields):
        result = post("/v1/chat/completions", messages=[{"role": "user", "content": text}],
                      temperature=0, max_tokens=8000 if effort == "max" else 2000, reasoning_effort=effort, **fields)
        token_usage(result["usage"])
        return result["choices"][0]["message"]

    for task, effort, answer in (("What is 17 times 23?", "low", "391"),
                                 ("How many primes lie between 100 and 200?", "max", "21")):
        result = chat(task + " Answer with the number only.", effort)
        if re.findall(r"\d+", result["content"]) != [answer]:
            raise ValueError(f"{task} expected {answer}, got {result['content']}")
        print("PASS", effort, task)

    weather = {"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city",
               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    calls = chat("What is the weather in Lyon and in Porto?", tools=[weather])["tool_calls"]
    results = [(c["function"]["name"], json.loads(c["function"]["arguments"])["city"]) for c in calls]
    if sorted(results) != [("get_weather", "Lyon"), ("get_weather", "Porto")]:
        raise ValueError(f"unexpected tool calls {results}")
    print("PASS parallel tool calls")

    result = chat([{"type": "text", "text": "Name the two colors from left to right. Only the colors in English."},
                   image()])["content"].lower()
    if re.findall(r"\b(?:blue|red)\b", result) != ["red", "blue"]:
        raise ValueError(f"wrong image colors or order {result}")
    print("PASS Pixtral")

    def scores(labels):
        result = post("/generative_scoring", query="Complete the sequence. ", items=["1 2 3", "A B C"],
                      label_token_ids=labels, apply_softmax=True, cache_salt=secrets.token_hex(32))["data"]
        if [r["index"] for r in result] != [0, 1]:
            raise ValueError("missing score")
        return [r["score"] for r in result]
    pairs = list(zip(scores([1024, 1025]), scores([1025, 1024]), strict=True))
    for x, y in pairs:
        if not (0 <= x <= 1 and 0 <= y <= 1 and x + y == 1.0):
            raise ValueError(f"inconsistent scores {x}, {y}")
    print("PASS generative scoring", *(f"{x+y:.6f}" for x, y in pairs))
    raw = post("/v1/completions", prompt="The first three primes are", max_tokens=12, temperature=0)
    token_usage(raw["usage"])
    if not raw["choices"][0]["text"].strip():
        raise ValueError("empty completion")
    print("PASS raw completion")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    url = parser.parse_args().base_url
    model = detect_model(url)
    if model != "mistral-5-flash":
        raise SystemExit(f"unexpected model {model}")

    def post(path, **payload):
        with request(url, path, dict(model=model, **payload)) as resp:
            return json.load(resp)

    check(post)
