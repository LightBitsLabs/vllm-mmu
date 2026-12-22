#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay fixed, streamed vLLM serving requests. The client needs no GPU.

Run `collect` once per deployment, then `compare`. Never switch GPU ownership,
boot VMs or change an engine's settings from this client. A measurement is
not a security verdict. See docs/TESTING.md for the separate admission gates.
"""

import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import socket
import statistics
import time
from urllib.parse import urlsplit


MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
PROMPTS = {
    "code": ("Write a Python module that implements an LRU cache with a fixed capacity, "
             "using a dictionary and a doubly linked list. Include type hints, docstrings "
             "and a short usage example at the end."),
    "prose": ("Write a detailed essay of about six hundred words on why sparse "
              "attention helps long-context language models. Cover memory, compute "
              "and retrieval quality in separate paragraphs. No bullet points, no headings."),
}


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class UnixHTTP(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def request(url, path, body=None, timeout=180, *, capture_ids=None):
    target = urlsplit(url)
    if target.scheme == "unix" and not target.netloc and target.path.startswith("/"):
        conn = UnixHTTP(target.path, timeout)
    elif target.scheme == "http" and target.hostname in ("127.0.0.1", "localhost", "::1"):
        conn = http.client.HTTPConnection(target.hostname, target.port, timeout=timeout)
    else:
        raise ValueError("use a private Unix socket or a loopback serving endpoint")
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    payload = None if body is None else json.dumps(body, separators=(",", ":")).encode()
    start = time.perf_counter()
    try:
        conn.request("GET" if body is None else "POST", path, payload, headers)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path} HTTP {response.status}: {response.read(400)!r}")
        if body is None:
            return response.read().decode()
        first = finish = usage = None
        token_ids = []
        for line in response:
            if not line.strip() or line.startswith(b":"):
                continue
            if not line.startswith(b"data:"):
                raise ValueError("invalid event stream")
            chunk = line[5:].strip()
            if chunk == b"[DONE]":
                break
            event = json.loads(chunk)
            if "error" in event:
                raise RuntimeError(str(event["error"])[:320])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                if choice["index"] != 0:
                    raise ValueError("unexpected choice index")
                ids = choice.get("token_ids") or []
                if ids and first is None:
                    first = time.perf_counter()
                token_ids.extend(ids)
                finish = choice.get("finish_reason") or finish
        else:
            raise RuntimeError("stream ended without [DONE]")
        end = time.perf_counter()
        if (not first or not usage or finish != "length" or not usage["prompt_tokens"]
                or usage["completion_tokens"] != body["max_tokens"]
                or len(token_ids) != body["max_tokens"] or not all(type(t) is int for t in token_ids)):
            raise RuntimeError(f"incomplete response: {finish=}, {len(token_ids)} IDs, {usage=}")
        if capture_ids is not None:
            capture_ids.append(token_ids)
        return {"input": digest(body), "output": digest(token_ids), "tokens": len(token_ids),
                "prompt_tokens": usage["prompt_tokens"], "finish": finish,
                "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "ttft_ms": 1000 * (first - start), "latency_ms": 1000 * (end - start),
                "start": start, "end": end,
                "tpot_ms": 1000 * (end - first) / (len(token_ids) - 1) if len(token_ids) > 1 else None}
    finally:
        conn.close()


def metrics(url):
    raw = request(url, "/metrics", timeout=10)
    counters = {}
    for name in ("num_preemptions_total", "generation_tokens_total", "prefix_cache_hits_total",
                 "num_requests_running", "num_requests_waiting"):
        values = re.findall(r"^vllm:" + name + r"(?:\{.*?\})?\s+([\d.eE+\-]+)", raw, re.M)
        if not values:
            raise RuntimeError(f"missing serving counter {name}")
        counters[name] = sum(map(float, values))
    if counters["num_requests_running"] or counters["num_requests_waiting"]:
        raise RuntimeError("endpoint is not reserved for this trial")
    cache = re.search(r"^vllm:cache_config_info\{(.*?)\} ", raw, re.M)
    if cache:
        labels = dict(re.findall(r'(\w+)="([^"]*)"', cache[1]))
        counters["cache"] = {k: labels.get(k) for k in ("block_size", "cache_dtype",
                             "enable_prefix_caching", "num_gpu_blocks", "kv_cache_memory_bytes")}
    if not cache or not all(counters["cache"].values()):
        raise RuntimeError("missing live cache configuration")
    return counters


def workload(model, kind, index, seed, tokens):
    body = {"model": model, "temperature": 0, "stream": True, "ignore_eos": True,
            "max_tokens": tokens, "return_token_ids": True, "stream_options": {"include_usage": True}}
    if kind.startswith("pp"):
        # Distinct token sequences, including the first cache block. No threshold
        # on rates: reject hits using server-reported cache accounting.
        n = int(kind[2:])
        rng = random.Random(seed)
        body.update(prompt=[rng.randrange(512, 30000) for _ in range(n)],
                    max_tokens=1, add_special_tokens=False)
        return "/v1/completions", body
    if kind == "mixed":
        kind = ("code", "prose")[index % 2]
        body["max_tokens"] = (128, 320, 256, 192)[index % 4]
    text = PROMPTS[kind]
    if index or seed:
        text = f"Exercise {seed:08x}-{index}. " + text
    body.update(messages=[{"role": "user", "content": text}],
                chat_template_kwargs={"thinking": False, "reasoning_effort": "low"})
    return "/v1/chat/completions", body


def cell(urls, model, kind, concurrency, count, seed, tokens):
    # Queue jobs in request order. Each completion immediately admits the next
    # request. The hash is reduced in input order, never in arrival order.
    items = [workload(model, kind, i, seed, tokens) for i in range(count)]

    def one(i):
        return request(urls[i % len(urls)], *items[i])

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        rows = list(executor.map(one, range(count)))
    start, end = min(r["start"] for r in rows), max(r["end"] for r in rows)
    elapsed = end - start
    if concurrency > 1 and max(r["start"] for r in rows[:concurrency]) >= min(r["end"] for r in rows[:concurrency]):
        raise RuntimeError("requests did not overlap")
    if kind == "mixed" and not any(r["start"] < max(s["end"] for s in rows[:i])
                                   for i, r in enumerate(rows) if i >= concurrency):
        raise RuntimeError("no refill while another request remained active")
    ttft = [r["ttft_ms"] for r in rows]
    if kind.startswith("pp"):
        r, = rows
        if r["cached"] not in (0, None) or r["prompt_tokens"] != int(kind[2:]):
            raise RuntimeError(f"unexpected prompt length or cache hit: {r}")
        rate = r["prompt_tokens"] * 1000 / r["ttft_ms"]
    elif kind == "mixed":
        rate = sum(r["tokens"] for r in rows) / elapsed
    else:
        # Same fixed-wave post-first-token definition as the Spark recipe.
        rate = sum(r["tokens"] - 1 for r in rows) / (elapsed - statistics.median(ttft) / 1000)
    for r in rows:
        r["start"] -= start
        r["end"] -= start
    return {"rate": rate, "wall_s": elapsed, "requests_per_s": count / elapsed,
            "rows": rows, "ttft_ms": statistics.median(ttft)}


def summarize(cells):
    result = {}
    for name, trials in cells.items():
        rows = [r for t in trials for r in t["rows"]]
        rates = [t["rate"] for t in trials]
        summary = {"requests": len(rows), "trials": len(trials),
                   "tok_s": statistics.median(rates), "min_tok_s": min(rates), "max_tok_s": max(rates),
                   "req_s": statistics.median(t["requests_per_s"] for t in trials),
                   "input": digest([r["input"] for r in rows]), "output": digest([r["output"] for r in rows])}
        for key in ("ttft_ms", "latency_ms", "tpot_ms"):
            xs = sorted(r[key] for r in rows if r[key] is not None)
            if xs:
                summary[f"p50_{key}"] = statistics.median(xs)
                summary[f"p99_{key}"] = xs[math.ceil(.99 * len(xs)) - 1]
        result[name] = summary
    return result


def plan(mixed):
    return [("code", 1, 1), ("prose", 1, 1), ("code", 2, 2), ("code", 4, 4),
            ("mixed", 4, mixed), ("pp8192", 1, 1), ("pp32768", 1, 1)]


def repeat(args):
    """Locate the first divergent generated token on one unchanged deployment."""
    url, = args.url
    if json.loads(request(url, "/version", timeout=8))["version"] != args.version:
        raise ValueError("wrong engine version")
    result = dict(model=args.model, version=args.version, prompt_seed=args.seed, generation_seed=0,
                  before=metrics(url), trials={}, status="INCOMPLETE")
    with args.out.open("x") as stream:
        for kind in PROMPTS:
            path, body = workload(args.model, kind, 0, args.seed, 512)
            body["seed"] = 0
            outputs = []
            rows = [request(url, path, body, capture_ids=outputs) for _ in range(3)]
            common = next((i for i, tokens in enumerate(zip(*outputs, strict=True))
                           if len(set(tokens)) > 1), 512)
            result["trials"][kind] = dict(rows=rows, common_prefix_tokens=common)
            print(kind, "identical leading output tokens:", common, "/ 512")
        after = result["after"] = metrics(url)
        before = result["before"]
        if (after["generation_tokens_total"] - before["generation_tokens_total"] != 3072 or
                any(after[k] != before[k] for k in ("num_preemptions_total", "prefix_cache_hits_total", "cache")) or
                any(r["cached"] != 0 for t in result["trials"].values() for r in t["rows"])):
            result["status"] = "INCOMPARABLE"
        elif any(t["common_prefix_tokens"] != 512 for t in result["trials"].values()):
            result["status"] = "NONDETERMINISTIC"
        else:
            result["status"] = "REPEATABLE"
        json.dump(result, stream, indent=2, allow_nan=False)
    print(result["status"])
    return int(result["status"] != "REPEATABLE")


def check_counters(run):
    n = run["endpoints"]
    if n not in (1, 2) or len(run["before"]) != n or len(run["after"]) != n:
        raise ValueError("missing endpoint evidence")
    for i, (before, after) in enumerate(zip(run["before"], run["after"], strict=True)):
        expected = sum(r["tokens"] for ts in run["cells"].values() for t in ts for r in t["rows"][i::n])
        for snap in (before, after):
            if (snap["num_requests_running"] or snap["num_requests_waiting"] or
                    any(not snap["cache"][k] for k in ("block_size", "cache_dtype", "enable_prefix_caching",
                                                      "num_gpu_blocks", "kv_cache_memory_bytes")) or
                    any(not math.isfinite(snap[k]) or snap[k] < 0 for k in (
                        "num_preemptions_total", "prefix_cache_hits_total", "generation_tokens_total"))):
                raise ValueError("missing or invalid counter snapshot")
        if (not expected or after["generation_tokens_total"] - before["generation_tokens_total"] != expected
                or any(after[key] != before[key] for key in ("cache", "num_preemptions_total", "prefix_cache_hits_total"))):
            raise ValueError("cache change/hit, preemption, counter reset or unrelated traffic")


def collect(args):
    urls = args.url or ["http://127.0.0.1:8001"]
    if len(set(urls)) != len(urls) or len(urls) > 2 or args.rounds < 1 or args.mixed < 8:
        raise ValueError("require 1 or 2 distinct endpoints, positive rounds and at least 8 mixed requests")
    if not re.fullmatch(r"[a-f0-9]{64}", args.profile):
        raise ValueError("expected SHA-256 of frozen serving profile")
    if args.deployment in ("mode1", "mode2") and len(args.domain) != len(urls):
        raise ValueError("each protected endpoint needs an explicit expected domain")
    workload_plan = plan(args.mixed)
    data = {"format": 2, "deployment": args.deployment, "model": args.model,
            "profile": args.profile, "seed": args.seed, "endpoints": len(urls),
            "domains": args.domain,
            "start_utc": datetime.now(timezone.utc).isoformat(),
            "cells": {}, "status": "INCOMPLETE"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # A failed or aborted collection must not inherit an old PASS.
    with args.out.open("x") as f:
        json.dump(data, f)
    try:
        versions = [json.loads(request(u, "/version", timeout=8))["version"] for u in urls]
        if any(v != args.version for v in versions):
            raise ValueError(f"engine mismatch {versions} vs {args.version}")
        data["version"] = args.version
        for u in urls:
            models = json.loads(request(u, "/v1/models", timeout=8))["data"]
            if [m["id"] for m in models] != [args.model]:
                raise ValueError("endpoint serves the wrong model or ambiguous aliases")
            request(u, *workload(args.model, "code", 0, args.seed ^ 0x5353, 32))
        data["before"] = [metrics(u) for u in urls]
        for round_id in range(args.rounds):
            for i, (kind, c, count) in enumerate(workload_plan):
                name = f"{kind}_c{c}"
                seed = args.seed + round_id * len(workload_plan) + i
                row = cell(urls, args.model, kind, c, count, seed, 512)
                data["cells"].setdefault(name, []).append(row)
                print(f"{round_id+1} {name}: {row['rate']:.2f} tok/s, "
                      f"TTFT {row['ttft_ms']:.1f} ms, {row['wall_s']:.2f}s", flush=True)
        data["after"] = [metrics(u) for u in urls]
        check_counters(data)
        data["end_utc"] = datetime.now(timezone.utc).isoformat()
        data["wall_s"] = sum(t["wall_s"] for trials in data["cells"].values() for t in trials)
        data["summary"] = summarize(data["cells"])
        data["status"] = "MEASURED"
        print("measured seconds", round(data["wall_s"], 2), "median tok/s",
              {k: round(v["tok_s"], 2) for k, v in data["summary"].items()})
    except BaseException as exc:
        data["error"] = str(exc)[:800]
        raise
    finally:
        tmp = args.out.with_name(args.out.name + ".writing")
        with tmp.open("x") as stream:
            json.dump(data, stream, allow_nan=False, indent=2)
            stream.write("\n")
        tmp.replace(args.out)


def validate(run):
    """Rebuild the workload and rates. A label or a summary alone is not evidence."""
    cells = run["cells"]
    if (run["format"] != 2 or run["status"] != "MEASURED" or
            not re.fullmatch(r"[a-f0-9]{64}", run["profile"]) or
            set(cells) != {f"{kind}_c{c}" for kind, c, _ in plan(8)}):
        raise ValueError("incomplete run or bad profile")
    check_counters(run)
    rounds = len(cells["code_c1"])
    mixed = len(cells["mixed_c4"][0]["rows"])
    workload_plan = plan(mixed)
    seconds = 0.0
    if rounds < 3 or mixed < 8:
        raise ValueError("insufficient paired rounds or refill workload")
    for index, (kind, c, count) in enumerate(workload_plan):
        trials = cells[f"{kind}_c{c}"]
        if len(trials) != rounds:
            raise ValueError("missing trial")
        for rnd, trial in enumerate(trials):
            seed = run["seed"] + rnd * len(workload_plan) + index
            rows = trial["rows"]
            if len(rows) != count or min(r["start"] for r in rows) != 0:
                raise ValueError("incomplete request wave")
            for i, r in enumerate(rows):
                _, body = workload(run["model"], kind, i, seed, 512)
                if (r["input"] != digest(body) or not re.fullmatch(r"[a-f0-9]{64}", r["output"])
                        or r["finish"] != "length" or r["tokens"] != body["max_tokens"]
                        or r["prompt_tokens"] <= 0 or r["cached"] != 0
                        or not 0 < r["ttft_ms"] <= r["latency_ms"]
                        or not math.isclose(1000 * (r["end"] - r["start"]), r["latency_ms"])):
                    raise ValueError("invalid token, cache, input or timing evidence")
                if kind.startswith("pp"):
                    if r["prompt_tokens"] != int(kind[2:]) or r["tpot_ms"] is not None:
                        raise ValueError("prefill length mismatch")
                elif not math.isclose(r["tpot_ms"] * (r["tokens"] - 1), r["latency_ms"] - r["ttft_ms"]):
                    raise ValueError("inconsistent TPOT")
            if max(r["start"] for r in rows[:c]) >= min(r["end"] for r in rows[:c]):
                raise ValueError("initial wave did not overlap")
            if kind == "mixed" and not any(r["start"] < max(p["end"] for p in rows[:i])
                                           for i, r in enumerate(rows) if i >= c):
                raise ValueError("no continuous refill")
            wall = max(r["end"] for r in rows)
            ttft = statistics.median(r["ttft_ms"] for r in rows)
            if kind.startswith("pp"):
                rate = int(kind[2:]) * 1000 / ttft
            elif kind == "mixed":
                rate = sum(r["tokens"] for r in rows) / wall
            else:
                rate = count * 511 / (wall - ttft / 1000)
            if not all(math.isfinite(v) and v > 0 and math.isclose(v, trial[k]) for k, v in
                       (("rate", rate), ("requests_per_s", count / wall), ("wall_s", wall), ("ttft_ms", ttft))):
                raise ValueError("inconsistent trial rates")
            seconds += wall
    if seconds < 180 or not math.isclose(seconds, run["wall_s"]) or run["summary"] != summarize(cells):
        raise ValueError("short or inconsistent measurement")


def compare(args):
    a, b = [json.loads(p.read_text()) for p in (args.native, args.candidate)]
    if a["deployment"] != "native" or b["deployment"] not in ("mode1", "mode2"):
        raise ValueError("need a native run and a protected candidate")
    if any(a[k] != b[k] for k in ("model", "profile", "seed", "version", "endpoints")):
        raise ValueError("unmatched model, profile, seed, engine or endpoint topology")
    for run in (a, b):
        validate(run)
    if [s["cache"] for s in a["before"]] != [s["cache"] for s in b["before"]]:
        raise ValueError("unmatched live cache geometry")
    from isolation import check_active
    check_active(b, args.before, args.after)
    errors = []
    for name, ref in a["summary"].items():
        test = b["summary"][name]
        if any(ref[k] != test[k] for k in ("trials", "requests", "input", "output")):
            errors.append(f"{name}: request or token mismatch")
        if any([r["prompt_tokens"] for r in x["rows"]] != [r["prompt_tokens"] for r in y["rows"]]
               for x, y in zip(a["cells"][name], b["cells"][name], strict=True)):
            errors.append(f"{name}: prompt token counts differ")
        ratios = {}
        for k in ref:
            if k not in ("tok_s", "req_s") and not k.endswith("_ms"):
                continue
            if not all(math.isfinite(value) and value > 0 for value in (ref[k], test[k])):
                raise ValueError(f"invalid measurement: {name} {k}")
            ratio = test[k] / ref[k]
            ratios[k] = round(ratio, 5)
            if (ratio > 1 if k.endswith("_ms") else ratio < 1):
                errors.append(f"{name}: {k} {ratio:.5f}x")
        print(name, ratios)
    print(json.dumps({"performance_only": "REGRESSION" if errors else "NO_OBSERVED_REGRESSION",
                      "failures": errors, "isolation": "REQUIRES_INDEPENDENT_EVIDENCE"}))
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    p = cmds.add_parser("repeat")
    p.add_argument("--url", required=True, nargs=1)
    p.add_argument("--version", required=True)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--seed", type=int, required=True, help="prompt identity, not generation seed")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=repeat)
    p = cmds.add_parser("collect")
    p.add_argument("--deployment", choices=("native", "mode1", "mode2", "reference"), required=True)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--version", required=True, help="exact engine identity for this trial")
    p.add_argument("--profile", required=True, help="hash of frozen weights, hardware and serving settings")
    p.add_argument("--url", action="append", help="repeat for a second tenant's private endpoint")
    p.add_argument("--domain", action="append", default=[], help="tenant:session:namespace:epoch:generation:ranks per protected endpoint")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--mixed", type=int, default=16)
    p.add_argument("--seed", type=int, default=101700)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=collect)
    p = cmds.add_parser("compare")
    p.add_argument("native", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--before", type=Path, nargs="+", required=True, help="host evidence before candidate")
    p.add_argument("--after", type=Path, nargs="+", required=True, help="host evidence after candidate")
    p.set_defaults(run=compare)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
