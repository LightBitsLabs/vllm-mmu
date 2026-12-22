#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check reachability, independent live vGSP observations and private prefix behaviour.

No GPU writes or fault injection. This test never acts as the SDK's transport.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import time

from soak_real_vllm_ab import MODEL, metrics, request

SYS = Path("/sys/class/misc/vgsp-kv")
SCOPE = ("tenant", "session", "namespace", "epoch", "generation", "ranks")


def fields(text):
    result = {}
    for pair in text.split():
        key, value = pair.split("=", 1)
        if not key or key in result or not value.isdecimal():
            raise ValueError("bad or duplicate provider field")
        result[key] = int(value)
    return result


def capture(out):
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    module = Path("/sys/module/vgsp/srcversion").read_text().strip()
    stats = fields((SYS / "stats").read_text())
    header, *rows = (SYS / "evidence").read_text().splitlines()
    phys = Path("/sys/kernel/debug/vgsp/gsp-phys-state").read_text()
    faults, = re.findall(r"^faults: seen=(\d+) ", phys, re.M)
    snapshot = {"boot": boot, "module": module, "time": time.time(), "stats": stats,
                "faults": int(faults), "summary": fields(header), "guards": list(map(fields, rows))}
    retired_path = SYS / "retired"
    if retired_path.exists():
        rhead, *rrows = retired_path.read_text().splitlines()
        snapshot["retired_summary"] = fields(rhead)
        snapshot["retired"] = list(map(fields, rrows))
    with out.open("x") as stream:
        json.dump(snapshot, stream, indent=2, allow_nan=False)


def check_active(run, before, after):
    route = {"mode1": 1, "mode2": 2}[run["deployment"]]
    counter = {1: "host_commands", 2: "guest_commands"}[route]
    expected = {}
    for domain, snap in zip(run["domains"], run["before"], strict=True):
        ids = tuple(map(int, domain.split(":")))
        if len(ids) != 6 or min(ids) <= 0 or ids[-1] > 64 or ids in expected:
            raise ValueError("invalid expected identity")
        expected[ids] = int(snap["cache"]["kv_cache_memory_bytes"])
    if not expected or len(expected) != run["endpoints"] or not before or len(after) != len(before):
        raise ValueError("missing domain or host observations")

    def observed(paths, boundary, start):
        result = {}
        boots = set()
        when = datetime.fromisoformat(run[boundary].replace("Z", "+00:00")).timestamp()
        for path in paths:
            data = json.loads(path.read_text())
            boot, module, guards = data["boot"], data["module"], data["guards"]
            stats = data["stats"]
            if (not boot or boot in boots or not module or data["faults"] != 0 or stats[counter] < 2
                    or stats["rejections"] != 0 or not guards or data["summary"]["guards"] != len(guards)
                    or data["summary"]["reserved_pages"] != sum(g["pages"] for g in guards)
                    or not 0 <= (when - data["time"]) * (1 if start else -1) <= 300):
                raise ValueError("unmatched observation window, faults, refusal or incomplete provider state")
            boots.add(boot)
            if len({g["root_slot"] for g in guards}) != len(guards):
                raise ValueError("multiple domains in one hardware address space")
            for g in guards:
                domain = tuple(g[k] for k in SCOPE)
                key = domain, g["rank"]
                if (domain not in expected or key in result or g["transport"] != route or g["state"] != 2
                        or not 0 <= g["root_slot"] < 63 or not 0 <= g["rank"] < domain[-1]
                        or min(g["lease"], g["compute"], g["copy"], g["pages"]) <= 0
                        or g["pages"] * 4096 != ((expected[domain] + 4095) & ~4095)
                        or g["submissions"] < 0):
                    raise ValueError("missing, duplicate, stale or partial hardware binding")
                result[key] = (boot, module, g["root_slot"], g["lease"], g["submissions"])
        if result.keys() != {(d, rank) for d in expected for rank in range(d[-1])}:
            raise ValueError("incomplete rank coverage")
        return result

    first = observed(before, "start_utc", True)
    last = observed(after, "end_utc", False)
    for key in first:
        if first[key][:-1] != last[key][:-1] or first[key][-1] >= last[key][-1]:
            raise ValueError("lease changed or rank never submitted GPU work")


def check_retired(domains, snapshots, deployment):
    route = {"mode1": 1, "mode2": 2}[deployment]
    expected = set()
    for domain in domains:
        ids = tuple(map(int, domain.split(":")))
        if len(ids) != 6 or min(ids) <= 0 or ids[-1] > 64:
            raise ValueError("invalid expected identity")
        for rank in range(ids[-1]):
            expected.add((ids, rank))
    if not expected or not snapshots:
        raise ValueError("missing expected domains or post-teardown snapshots")
    seen = {}
    boots = set()
    for path in snapshots:
        data = json.loads(path.read_text())
        boot = data.get("boot")
        summary = data.get("summary", {})
        rsummary = data.get("retired_summary", {})
        if (not boot or boot in boots or data.get("faults") != 0
                or data.get("stats", {}).get("rejections") != 0
                or summary.get("guards") != 0 or summary.get("reserved_pages") != 0
                or data.get("guards") or rsummary.get("quarantined", 1) != 0):
            raise ValueError("unclean post-teardown state, residual guards, faults or quarantine")
        boots.add(boot)
        for row in data.get("retired", ()):
            domain = tuple(row[k] for k in SCOPE)
            key = domain, row["rank"]
            if key not in expected:
                continue
            if (key in seen or row["transport"] != route or row["lease"] <= 0
                    or row["pages"] <= 0 or row["tlb_inval"] != 1
                    or row["dma_unmapped"] != 1 or row["scrubbed"] != 1
                    or (route == 1 and row["cpu_clear"] != 1)):
                raise ValueError("incomplete GPU-TLB, DMA, CPU or scrub retirement evidence")
            seen[key] = row["lease"]
    if seen.keys() != expected:
        raise ValueError("missing retired rank receipt")


def check_prefixes(run):
    if run["endpoints"] != 2 or len(run["domains"]) != 2 or len(run["pairs"]) != 4:
        raise ValueError("expected two simultaneous domains and four request pairs")
    if len({tuple(map(int, d.split(":")[:2])) for d in run["domains"]}) != 2:
        raise ValueError("expected different tenants or agent sessions")
    cold = run["pairs"][0]
    if (len(cold) != 2 or any(r["cached"] != 0 for r in cold) or cold[0]["output"] == cold[1]["output"]
            or cold[0]["input"] == cold[1]["input"]):
        raise RuntimeError("unexpected prefix reuse or indistinguishable controls")
    for i, pair in enumerate(run["pairs"]):
        if len(pair) != 2 or any(r["tokens"] != 128 or r["prompt_tokens"] != 1088 for r in pair):
            raise ValueError("incomplete prefix check")
        if not i:
            continue
        if max(r["start"] for r in pair) >= min(r["end"] for r in pair):
            raise RuntimeError("requests did not overlap")
        for r, control in zip(pair, cold, strict=True):
            if (not 1024 <= (r["cached"] or 0) <= 1088 or r["output"] != control["output"]
                    or r["input"] != control["input"]):
                raise RuntimeError("no private hit or unstable/crossed output")
    if len(run["before"]) != 2:
        raise ValueError("missing per-domain metrics")
    for first, last in zip(run["before"], run["after"], strict=True):
        if (last["generation_tokens_total"] - first["generation_tokens_total"] != 512
                or last["num_preemptions_total"] != first["num_preemptions_total"]
                or last["cache"] != first["cache"]
                or last["prefix_cache_hits_total"] <= first["prefix_cache_hits_total"]):
            raise RuntimeError("counter evidence does not corroborate private reuse")


def prefixes(args):
    """Serve the same uncached prefix to two domains, then exercise local reuse."""
    urls, model, seed = args.urls, args.model, args.seed
    if len(set(urls)) != 2:
        raise ValueError("need two distinct private service endpoints")
    rng = random.Random(seed)
    common = [rng.randrange(512, 30000) for _ in range(1024)]
    run = dict(deployment=args.deployment, domains=args.domains, endpoints=2, seed=seed, model=model,
               start_utc=datetime.now(timezone.utc).isoformat(), before=[metrics(u) for u in urls])

    def submit(i):
        return request(urls[i], "/v1/completions", {
            "model": model, "prompt": common + [1024 + i] * 64, "temperature": 0, "seed": 0,
            "add_special_tokens": False, "max_tokens": 128, "stream": True, "ignore_eos": True,
            "return_token_ids": True, "stream_options": {"include_usage": True},
        })

    # Finish A before B: a shared index would now have a full matching prefix.
    with args.out.open("x") as stream:
        run["pairs"] = [[submit(i) for i in range(2)]]
        with ThreadPoolExecutor(2) as pool:
            for _ in range(3):
                run["pairs"].append(list(pool.map(submit, range(2))))
        run["after"] = [metrics(u) for u in urls]
        run["end_utc"] = datetime.now(timezone.utc).isoformat()
        json.dump(run, stream, indent=2, allow_nan=False)
    check_prefixes(run)
    print("Application observations written; verify against both hosts' live evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="test", required=True)
    p = commands.add_parser("probe")
    p.add_argument("--expect", choices=("host", "guest"), required=True)
    p.add_argument("--pci")
    p = commands.add_parser("capture")
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("prefixes")
    p.add_argument("--urls", nargs=2, required=True)
    p.add_argument("--deployment", choices=("mode1", "mode2"), required=True)
    p.add_argument("--domains", nargs=2, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--seed", type=int, required=True)
    p = commands.add_parser("verify")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--before", type=Path, nargs="+", required=True)
    p.add_argument("--after", type=Path, nargs="+", required=True)
    p = commands.add_parser("verify-retired")
    p.add_argument("--deployment", choices=("mode1", "mode2"), required=True)
    p.add_argument("--domains", nargs="+", required=True)
    p.add_argument("--snapshots", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if args.test == "capture":
        capture(args.out)
    elif args.test == "prefixes":
        prefixes(args)
    elif args.test == "verify":
        run = json.loads(args.run.read_text())
        check_prefixes(run)
        check_active(run, args.before, args.after)
        print("PASS: private prefix observations and active rank guards only; run verify-retired after teardown")
    elif args.test == "verify-retired":
        check_retired(args.domains, args.snapshots, args.deployment)
        print("PASS: independent post-runner GPU-TLB, DMA, scrub and clean-teardown retirement verified")
    else:
        from vllm_fort import probe
        r = probe(args.pci)
        if r.transport != {"host": 1, "guest": 2}[args.expect]:
            raise RuntimeError("wrong provider route")
        print(f"PASS: {args.expect} command round-trip only")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"FAIL: {exc}") from None
