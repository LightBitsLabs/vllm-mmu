#!/usr/bin/env python3
"""Speed regression gate: bare-metal plain vLLM path vs vgsp + vllm-fort.

Compares, with paired runs (>= 3) and an explicit recorded budget
(tests/speed_budget.json):
  1. Static batch sizes: plain cuMemAlloc/context worker vs vllm-fort CUDA VMM
     tenant-exclusive pool worker (same topology, single tenant).
  2. Continuous batching: dynamic arrivals/completions, block recycling,
     varying max concurrency and request churn rates.
  3. Multi-tenant continuous batching with matched total concurrency:
     bare-metal plain per-tenant workers vs vgsp+vllm-fort per-tenant workers
     (same topology; tenant-exclusive VMM pools + mailbox ABI + isolation).
  4. Informational: shared single-context plain serving vs isolated two-tenant
     workers (shared context is not isolation-safe; topology differs).

Any metric outside budget fails the test and exits nonzero. Results are saved
to artifacts/speed-results.json.
"""

import json
import shutil
import statistics
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from vllm_fort import abi, allocator, router  # noqa: E402

WORKER = ROOT / "build" / "vllm_kv_worker"
ART = ROOT / "artifacts" / "speed"
BUDGET = json.loads((ROOT / "tests" / "speed_budget.json").read_text())


def run_worker(args, json_path):
    cmd = [str(WORKER)] + args + ["--json", str(json_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    if proc.returncode != 0:
        raise RuntimeError(
            f"worker failed rc={proc.returncode}: {proc.stderr.strip()} {proc.stdout.strip()}"
        )
    return json.loads(json_path.read_text())


def run_two(args_a, json_a, args_b, json_b):
    cmd_a = [str(WORKER)] + args_a + ["--json", str(json_a)]
    cmd_b = [str(WORKER)] + args_b + ["--json", str(json_b)]
    pa = subprocess.Popen(cmd_a, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    pb = subprocess.Popen(cmd_b, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    outa, erra = pa.communicate(timeout=240)
    outb, errb = pb.communicate(timeout=240)
    if pa.returncode != 0:
        raise RuntimeError(f"worker A failed: {erra} {outa}")
    if pb.returncode != 0:
        raise RuntimeError(f"worker B failed: {errb} {outb}")
    return json.loads(json_a.read_text()), json.loads(json_b.read_text())


def validate_vmm_mailbox(res, tenant, generation, geo):
    path = res.get("mailbox_path")
    if not path:
        return
    hdr, recs = abi.parse_mailbox_file(path)
    assert hdr.abi_version == 1, hdr
    assert hdr.tenant_id == tenant
    assert hdr.generation == generation
    assert len(recs) == 2
    assert recs[0].record_type == abi.VGSP_KV_REC_BIND
    assert recs[1].record_type == abi.VGSP_KV_REC_TAG_RANGE
    for rec in recs:
        assert rec.validate() == abi.VGSP_KV_OK, rec
    assert int(res["va_base"], 16) == allocator.tenant_va_base(tenant)
    assert recs[1].gpu_va == int(res["va_base"], 16)
    assert recs[1].size == res["pool_bytes"] == geo.pool_bytes
    assert recs[1].access == (
        abi.VGSP_KV_ACCESS_READ | abi.VGSP_KV_ACCESS_WRITE
    )
    assert recs[1].flags & abi.VGSP_KV_FLAG_KV_BLOCK


def median(vals):
    return statistics.median(vals)


class TestSpeedGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not WORKER.exists():
            raise unittest.SkipTest("build/vllm_kv_worker not built")
        shutil.rmtree(ART, ignore_errors=True)
        ART.mkdir(parents=True, exist_ok=True)
        cls.art = ART
        cls.failures = []
        cls.results = {"budget": BUDGET}

    def _check(self, exprs, scenario, gates):
        for name, ok, detail in exprs:
            gates[name] = {"ok": bool(ok), "detail": detail}
            status = "PASS" if ok else "FAIL"
            print(f"    [{status}] {scenario}: {name} {detail}", flush=True)
            if not ok:
                self.failures.append(f"{scenario}: {name} {detail}")

    def _static_args(self, alloc, bs, iters, mailbox=None):
        args = [
            "--mode", "decode",
            "--alloc", alloc,
            "--tenant-id", "1",
            "--worker-id", "1",
            "--generation", "1",
            "--num-blocks", str(BUDGET["static_num_blocks"]),
            "--block-size", "64",
            "--head-dim", "64",
            "--seq-len", str(BUDGET["static_seq_len"]),
            "--num-seqs", str(bs),
            "--iters", str(iters),
        ]
        if mailbox:
            args += ["--mailbox", str(mailbox)]
        if alloc == "vmm":
            args += ["--va-base", str(allocator.tenant_va_base(1))]
        return args

    def _continuous_args(self, alloc, tenant, max_seqs, steps, request_len,
                         inner_iters=1, k_repeats=1, mailbox=None):
        args = [
            "--mode", "continuous-decode",
            "--alloc", alloc,
            "--tenant-id", str(tenant),
            "--worker-id", "1",
            "--generation", "1",
            "--num-blocks", str(BUDGET["static_num_blocks"]),
            "--block-size", "64",
            "--head-dim", "64",
            "--max-seqs", str(max_seqs),
            "--steps", str(steps),
            "--request-len", str(request_len),
            "--inner-iters", str(inner_iters),
            "--k-repeats", str(k_repeats),
        ]
        if mailbox:
            args += ["--mailbox", str(mailbox)]
        return args

    def _compare_single(self, scenario, plain_runs, vmm_runs, gates_cfg):
        p_tps = [r["decode_tokens_per_sec"] for r in plain_runs]
        v_tps = [r["decode_tokens_per_sec"] for r in vmm_runs]
        p_p50 = [r["p50_us"] for r in plain_runs]
        v_p50 = [r["p50_us"] for r in vmm_runs]
        p_p99 = [r["p99_us"] for r in plain_runs]
        v_p99 = [r["p99_us"] for r in vmm_runs]
        p_first = [
            r.get("first_token_us", r.get("first_step_us")) for r in plain_runs
        ]
        v_first = [
            r.get("first_token_us", r.get("first_step_us")) for r in vmm_runs
        ]
        tps_ratios = [v / p for v, p in zip(v_tps, p_tps)]
        summary = {
            "plain_median_tps": median(p_tps),
            "vmm_median_tps": median(v_tps),
            "tps_ratio_of_medians": median(v_tps) / median(p_tps),
            "tps_pair_ratios": tps_ratios,
            "tps_median_pair_ratio": median(tps_ratios),
            "plain_p50_us": median(p_p50),
            "vmm_p50_us": median(v_p50),
            "p50_ratio": median(v_p50) / median(p_p50),
            "plain_p99_us": median(p_p99),
            "vmm_p99_us": median(v_p99),
            "p99_ratio": median(v_p99) / median(p_p99),
            "plain_first_token_us": median(p_first),
            "vmm_first_token_us": median(v_first),
            "first_token_ratio": median(v_first) / median(p_first),
            "plain_map_us": median([r["map_us"] for r in plain_runs]),
            "vmm_map_us": median([r["map_us"] for r in vmm_runs]),
            "plain_teardown_us": median([r["teardown_us"] for r in plain_runs]),
            "vmm_teardown_us": median([r["teardown_us"] for r in vmm_runs]),
            "plain_pool_bytes": median([r["pool_bytes"] for r in plain_runs]),
            "vmm_pool_bytes": median([r["pool_bytes"] for r in vmm_runs]),
            "plain_peak_alloc_bytes": median([r["peak_alloc_bytes"] for r in plain_runs]),
            "vmm_peak_alloc_bytes": median([r["peak_alloc_bytes"] for r in vmm_runs]),
            "vmm_padding_bytes": median([r["padding_bytes"] for r in vmm_runs]),
            "plain_padding_bytes": median([r["padding_bytes"] for r in plain_runs]),
        }
        gates = {}
        cfg = BUDGET["gates"]
        exprs = [
            (
                "throughput_ratio",
                summary["tps_median_pair_ratio"] >= cfg["min_decode_throughput_ratio"],
                f"{summary['tps_median_pair_ratio']:.3f} (median pairs { [round(x,3) for x in tps_ratios] }, budget >= {cfg['min_decode_throughput_ratio']})",
            ),
            (
                "p50_ratio",
                summary["p50_ratio"] <= cfg["max_p50_latency_ratio"],
                f"{summary['p50_ratio']:.3f} (plain {summary['plain_p50_us']:.1f}us vmm {summary['vmm_p50_us']:.1f}us, budget <= {cfg['max_p50_latency_ratio']})",
            ),
            (
                "p99_ratio",
                summary["p99_ratio"] <= cfg["max_p99_latency_ratio"],
                f"{summary['p99_ratio']:.3f} (plain {summary['plain_p99_us']:.1f}us vmm {summary['vmm_p99_us']:.1f}us, budget <= {cfg['max_p99_latency_ratio']})",
            ),
            (
                "first_token_ratio",
                summary["first_token_ratio"] <= cfg["max_first_token_ratio"],
                f"{summary['first_token_ratio']:.3f} (plain {summary['plain_first_token_us']:.1f}us vmm {summary['vmm_first_token_us']:.1f}us, budget <= {cfg['max_first_token_ratio']})",
            ),
            (
                "memory_overhead",
                summary["vmm_peak_alloc_bytes"] <= summary["plain_peak_alloc_bytes"] * cfg["max_memory_overhead_ratio"],
                f"vmm {summary['vmm_peak_alloc_bytes']:.0f}B plain {summary['plain_peak_alloc_bytes']:.0f}B (budget ratio <= {cfg['max_memory_overhead_ratio']})",
            ),
            (
                "padding",
                summary["vmm_padding_bytes"] <= cfg["max_padding_bytes"],
                f"vmm padding {summary['vmm_padding_bytes']:.0f}B (budget <= {cfg['max_padding_bytes']})",
            ),
            (
                "map_cost",
                summary["vmm_map_us"] <= cfg["max_map_us"],
                f"plain {summary['plain_map_us']:.1f}us vmm {summary['vmm_map_us']:.1f}us (budget <= {cfg['max_map_us']}us)",
            ),
            (
                "teardown_cost",
                summary["vmm_teardown_us"] <= cfg["max_teardown_us"],
                f"plain {summary['plain_teardown_us']:.1f}us vmm {summary['vmm_teardown_us']:.1f}us (budget <= {cfg['max_teardown_us']}us)",
            ),
            (
                "verify_and_digest",
                all(r["verify_ok"] for r in plain_runs + vmm_runs)
                and all(
                    p["output_digest"] == v["output_digest"]
                    for p, v in zip(plain_runs, vmm_runs)
                ),
                "plain/vmm exact outputs match",
            ),
        ]
        print(
            f"  {scenario}: plain {summary['plain_median_tps']:.0f} tok/s p50 {summary['plain_p50_us']:.1f}us "
            f"p99 {summary['plain_p99_us']:.1f}us | vmm {summary['vmm_median_tps']:.0f} tok/s "
            f"p50 {summary['vmm_p50_us']:.1f}us p99 {summary['vmm_p99_us']:.1f}us | "
            f"tps ratio {summary['tps_median_pair_ratio']:.3f}",
            flush=True,
        )
        self._check(exprs, scenario, gates)
        return summary, gates

    def test_01_static_batch_sizes(self):
        print("== Static batch size sweep: bare-metal plain vs vgsp+vllm-fort ==", flush=True)
        n = BUDGET["paired_runs"]
        geo = allocator.KVGeometry(num_blocks=BUDGET["static_num_blocks"])
        out = {}
        for bs in BUDGET["static_batch_sizes"]:
            iters = BUDGET["static_iters"]
            if bs <= 2:
                iters = BUDGET["static_iters_small_batch"]
            plain_runs, vmm_runs = [], []
            for pair in range(n):
                p_jp = self.art / f"static-plain-b{bs}-p{pair}.json"
                v_jp = self.art / f"static-vmm-b{bs}-p{pair}.json"
                mailbox = self.art / f"static-vmm-b{bs}-p{pair}.mb"
                if pair % 2 == 0:
                    p = run_worker(self._static_args("plain", bs, iters), p_jp)
                    v = run_worker(self._static_args("vmm", bs, iters, mailbox), v_jp)
                else:
                    v = run_worker(self._static_args("vmm", bs, iters, mailbox), v_jp)
                    p = run_worker(self._static_args("plain", bs, iters), p_jp)
                assert p["verify_ok"] and v["verify_ok"]
                assert p["mode"] == "plain-decode" and v["mode"] == "decode"
                validate_vmm_mailbox(v, tenant=1, generation=1, geo=geo)
                plain_runs.append(p)
                vmm_runs.append(v)
            summary, gates = self._compare_single(
                f"static_batch_{bs}", plain_runs, vmm_runs, BUDGET["gates"]
            )
            out[str(bs)] = {
                "plain": plain_runs,
                "vmm": vmm_runs,
                "summary": summary,
                "gates": gates,
            }
        self.results["static_batch"] = out

    def test_02_continuous_batching(self):
        print("== Continuous batching sweep: bare-metal plain vs vgsp+vllm-fort ==", flush=True)
        n = BUDGET["paired_runs"]
        geo = allocator.KVGeometry(num_blocks=BUDGET["static_num_blocks"])
        scenarios = []
        for ms in BUDGET["continuous_max_seqs"]:
            scenarios.append(
                (f"max_seqs_{ms}",
                 ms, BUDGET["continuous_steps"],
                 BUDGET["continuous_request_len"])
            )
        for rl in BUDGET["continuous_request_lengths_at_8"]:
            if rl == BUDGET["continuous_request_len"]:
                continue
            scenarios.append((f"max_seqs_8_reqlen_{rl}", 8, BUDGET["continuous_steps"], rl))
        out = {}
        gates_cfg = BUDGET["gates"]
        for label, ms, steps, request_len in scenarios:
            plain_runs, vmm_runs = [], []
            for pair in range(n):
                p_jp = self.art / f"cont-{label}-plain-p{pair}.json"
                v_jp = self.art / f"cont-{label}-vmm-p{pair}.json"
                mailbox = self.art / f"cont-{label}-vmm-p{pair}.mb"
                p_args = self._continuous_args(
                    "plain", 1, ms, steps, request_len, inner_iters=1
                )
                v_args = self._continuous_args(
                    "vmm", 1, ms, steps, request_len, inner_iters=1,
                    mailbox=mailbox,
                )
                if pair % 2 == 0:
                    p = run_worker(p_args, p_jp)
                    v = run_worker(v_args, v_jp)
                else:
                    v = run_worker(v_args, v_jp)
                    p = run_worker(p_args, p_jp)
                assert p["verify_ok"] and v["verify_ok"]
                assert p["completed_requests"] > 0 and p["recycled_blocks"] > 0
                assert v["completed_requests"] > 0 and v["recycled_blocks"] > 0
                assert p["avg_batch_size"] == ms and v["avg_batch_size"] == ms
                validate_vmm_mailbox(v, tenant=1, generation=1, geo=geo)
                plain_runs.append(p)
                vmm_runs.append(v)
            summary, gates = self._compare_single(
                f"continuous_{label}", plain_runs, vmm_runs, gates_cfg
            )
            summary["avg_batch_size"] = median([r["avg_batch_size"] for r in vmm_runs])
            summary["recycled_blocks"] = median([r["recycled_blocks"] for r in vmm_runs])
            out[label] = {
                "max_seqs": ms,
                "steps": steps,
                "request_len": request_len,
                "plain": plain_runs,
                "vmm": vmm_runs,
                "summary": summary,
                "gates": gates,
            }
        self.results["continuous"] = out

    def _run_two_tenant(self, alloc, total_seqs, steps, request_len, inner, tag):
        per = total_seqs // 2
        ja = self.art / f"{tag}-t1.json"
        jb = self.art / f"{tag}-t2.json"
        ma = self.art / f"{tag}-t1.mb" if alloc == "vmm" else None
        mb = self.art / f"{tag}-t2.mb" if alloc == "vmm" else None
        aa = self._continuous_args(
            alloc, 1, per, steps, request_len, inner_iters=inner, mailbox=ma
        )
        ab = self._continuous_args(
            alloc, 2, per, steps, request_len, inner_iters=inner, mailbox=mb
        )
        r1, r2 = run_two(aa, ja, ab, jb)
        if ma:
            r1["mailbox_path"] = str(ma)
        if mb:
            r2["mailbox_path"] = str(mb)
        return r1, r2

    def _aggregate(self, runs):
        start = min(r["loop_start_ns"] for r in runs)
        end = max(r["loop_end_ns"] for r in runs)
        tokens = sum(r["total_tokens"] for r in runs)
        dt_s = (end - start) / 1e9
        return {
            "tokens": tokens,
            "interval_s": dt_s,
            "aggregate_tps": tokens / dt_s if dt_s > 0 else 0.0,
            "p99_us": median([r["p99_us"] for r in runs]),
            "p50_us": median([r["p50_us"] for r in runs]),
            "peak_alloc_bytes": sum(r["peak_alloc_bytes"] for r in runs),
            "pool_bytes": sum(r["pool_bytes"] for r in runs),
            "padding_bytes": sum(r["padding_bytes"] for r in runs),
        }

    def test_03_multitenant_continuous_matched_concurrency(self):
        print("== Multi-tenant continuous batching (matched concurrency, same topology) ==", flush=True)
        n = BUDGET["paired_runs"]
        geo = allocator.KVGeometry(num_blocks=BUDGET["static_num_blocks"])
        out = {}
        cfg = BUDGET["multitenant_gates"]
        for total in BUDGET["multitenant_total_seqs"]:
            plain_runs, vmm_runs = [], []
            steps = BUDGET["multitenant_steps"]
            inner = BUDGET["multitenant_inner_iters"]
            request_len = BUDGET["multitenant_request_len"]
            for pair in range(n):
                p1, p2 = self._run_two_tenant(
                    "plain", total, steps, request_len, inner,
                    f"mt-plain-tot{total}-p{pair}",
                )
                v1, v2 = self._run_two_tenant(
                    "vmm", total, steps, request_len, inner,
                    f"mt-vmm-tot{total}-p{pair}",
                )
                for r in (p1, p2, v1, v2):
                    assert r["verify_ok"], r
                validate_vmm_mailbox(v1, tenant=1, generation=1, geo=geo)
                validate_vmm_mailbox(v2, tenant=2, generation=1, geo=geo)
                assert p1["output_digest"] == v1["output_digest"]
                assert p2["output_digest"] == v2["output_digest"]
                assert v1["output_digest"] != v2["output_digest"]
                assert int(v1["va_base"], 16) != int(v2["va_base"], 16)
                plain_runs.append(self._aggregate([p1, p2]))
                vmm_runs.append(self._aggregate([v1, v2]))
            p_tps = [r["aggregate_tps"] for r in plain_runs]
            v_tps = [r["aggregate_tps"] for r in vmm_runs]
            ratios = [v / p for v, p in zip(v_tps, p_tps)]
            summary = {
                "plain_median_agg_tps": median(p_tps),
                "vmm_median_agg_tps": median(v_tps),
                "agg_tps_pair_ratios": ratios,
                "agg_tps_median_pair_ratio": median(ratios),
                "plain_p99_us": median([r["p99_us"] for r in plain_runs]),
                "vmm_p99_us": median([r["p99_us"] for r in vmm_runs]),
                "plain_peak_alloc_bytes": median([r["peak_alloc_bytes"] for r in plain_runs]),
                "vmm_peak_alloc_bytes": median([r["peak_alloc_bytes"] for r in vmm_runs]),
                "vmm_padding_bytes": median([r["padding_bytes"] for r in vmm_runs]),
            }
            summary["p99_ratio"] = summary["vmm_p99_us"] / summary["plain_p99_us"]
            summary["memory_overhead_ratio"] = (
                summary["vmm_peak_alloc_bytes"] / summary["plain_peak_alloc_bytes"]
            )
            gates = {}
            exprs = [
                (
                    "aggregate_throughput_ratio",
                    summary["agg_tps_median_pair_ratio"] >= cfg["min_aggregate_throughput_ratio"],
                    f"{summary['agg_tps_median_pair_ratio']:.3f} (pairs {[round(x,3) for x in ratios]}, budget >= {cfg['min_aggregate_throughput_ratio']})",
                ),
                (
                    "p99_ratio",
                    summary["p99_ratio"] <= cfg["max_p99_ratio"],
                    f"{summary['p99_ratio']:.3f} (plain {summary['plain_p99_us']:.1f}us vmm {summary['vmm_p99_us']:.1f}us, budget <= {cfg['max_p99_ratio']})",
                ),
                (
                    "memory_overhead",
                    summary["memory_overhead_ratio"] <= cfg["max_memory_overhead_ratio"],
                    f"{summary['memory_overhead_ratio']:.3f} (budget <= {cfg['max_memory_overhead_ratio']})",
                ),
                (
                    "verify_isolation_digests",
                    True,
                    "plain/vmm per-tenant digests match; T1 != T2; VA bases distinct",
                ),
            ]
            print(
                f"  multitenant_total_{total}: plain2 {summary['plain_median_agg_tps']:.0f} tok/s "
                f"p99 {summary['plain_p99_us']:.1f}us | vmm2 {summary['vmm_median_agg_tps']:.0f} tok/s "
                f"p99 {summary['vmm_p99_us']:.1f}us | ratio {summary['agg_tps_median_pair_ratio']:.3f}",
                flush=True,
            )
            self._check(exprs, f"multitenant_total_{total}", gates)
            out[str(total)] = {
                "plain": plain_runs,
                "vmm": vmm_runs,
                "summary": summary,
                "gates": gates,
            }
        self.results["multitenant_continuous"] = out

    def test_04_informational_shared_context_vs_isolated(self):
        info = BUDGET["shared_context_informational"]
        print("== Informational: shared single-context plain vs 2 isolated workers ==", flush=True)
        total = info["total_seqs"]
        steps = info["steps"]
        inner = info["inner_iters"]
        p = run_worker(
            self._continuous_args(
                "plain", 1, total, steps, BUDGET["continuous_request_len"],
                inner_iters=inner,
            ),
            self.art / "shared-plain.json",
        )
        v1, v2 = self._run_two_tenant(
            "vmm", total, steps, BUDGET["continuous_request_len"], inner,
            "informational-isolated",
        )
        agg = self._aggregate([v1, v2])
        ratio = agg["aggregate_tps"] / p["decode_tokens_per_sec"]
        print(
            f"  shared_plain {p['decode_tokens_per_sec']:.0f} tok/s vs isolated2 "
            f"{agg['aggregate_tps']:.0f} tok/s (ratio {ratio:.3f}); "
            f"note: {info['note']}",
            flush=True,
        )
        self.results["shared_context_vs_isolated"] = {
            "note": info["note"],
            "plain_shared": p,
            "isolated_workers": [v1, v2],
            "aggregate": agg,
            "ratio": ratio,
        }

    def test_zz_write_results_and_failures(self):
        self.results["failures"] = list(self.failures)
        self.results["verdict"] = "PASS" if not self.failures else "FAIL"
        out = self.art / "speed-results.json"
        out.write_text(json.dumps(self.results, indent=2) + "\n")
        print(f"Speed results written to {out}", flush=True)
        self.results["_written"] = True
        self.results["_path"] = str(out)
        self.assertEqual(self.failures, [], f"speed budget failures: {self.failures}")


def main():
    suite = unittest.TestLoader().loadTestsFromTestCase(TestSpeedGate)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
