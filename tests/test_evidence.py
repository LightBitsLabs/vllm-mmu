# SPDX-License-Identifier: Apache-2.0
"""Negative controls for the evidence gate, not fabricated serving results."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from isolation import check_active, check_prefixes, check_retired, fields
from soak_real_vllm_ab import check_counters


class EvidenceTests(unittest.TestCase):
    def test_private_prefix_controls(self):
        cold = [dict(input=f"prompt{i}", output=f"reply{i}", cached=0, tokens=128,
                     prompt_tokens=1088, start=i, end=i + 1) for i in range(2)]
        warm = [dict(row, cached=1024, start=0, end=1) for row in cold]
        counters = dict(cache={}, generation_tokens_total=0, num_preemptions_total=0, prefix_cache_hits_total=0)
        run = dict(endpoints=2, domains=["1:2:3:4:5:1", "1:3:3:4:5:1"], pairs=[cold, warm, warm, warm],
                   before=[counters] * 2, after=[dict(counters, generation_tokens_total=512, prefix_cache_hits_total=3)] * 2)
        check_prefixes(run)
        for i, change in ((0, dict(cached=1024)), (1, dict(output="reply0")),
                          (2, dict(cached=0)), (3, dict(start=1))):
            trial = deepcopy(run)
            trial["pairs"][i][1].update(change)
            with self.assertRaises(RuntimeError):
                check_prefixes(trial)
        run["domains"][1] = "1:2:3:4:6:1"
        with self.assertRaises(ValueError):
            check_prefixes(run)

    def test_endpoint_counters_cannot_cancel(self):
        counters = dict(num_requests_running=0, num_requests_waiting=0, num_preemptions_total=0,
                        generation_tokens_total=0, prefix_cache_hits_total=0,
                        cache=dict(block_size="16", cache_dtype="auto", enable_prefix_caching="True",
                                   num_gpu_blocks="512", kv_cache_memory_bytes="8192"))
        run = {"endpoints": 2, "before": [counters, counters],
               "after": [dict(counters, generation_tokens_total=n) for n in (8, 12)],
               "cells": {"wave": [{"rows": [{"tokens": 8}, {"tokens": 12}]}]}}
        check_counters(run)
        run["after"].reverse()  # aggregate tokens still match
        with self.assertRaises(ValueError):
            check_counters(run)

    def test_incomplete_or_stale_observation(self):
        scope = dict(tenant=1, session=2, namespace=3, epoch=4, generation=5, ranks=2)
        run = dict(deployment="mode2", domains=["1:2:3:4:5:2"], endpoints=1,
                   before=[{"cache": {"kv_cache_memory_bytes": "8192"}}],
                   start_utc="2026-01-01T00:00:01Z", end_utc="2026-01-01T00:00:03Z")
        snap = dict(boot="test", module="fixture", time=1767225600, faults=0,
                    stats=dict(guest_commands=4, rejections=0), summary=dict(guards=2, reserved_pages=4),
                    guards=[dict(scope, rank=i, transport=2, lease=10 + i, state=2, pages=2,
                                 compute=1, copy=1, root_slot=i, submissions=1) for i in range(2)])
        last = deepcopy(snap)
        last["time"] += 4
        for g in last["guards"]:
            g["submissions"] += 1
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "before", Path(tmp) / "after"
            a.write_text(json.dumps(snap))
            b.write_text(json.dumps(last))
            check_active(run, [a], [b])
            for bad in (dict(lease=0), dict(generation=4), dict(root_slot=0), dict(rank=0),
                        dict(transport=1), dict(state=4), dict(pages=1), dict(copy=0),
                        dict(submissions=1), dict(session=3)):
                changed = deepcopy(last)
                changed["guards"][1].update(bad)
                b.write_text(json.dumps(changed))
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    check_active(run, [a], [b])
            for bad in (dict(boot="new"), dict(module="other"), dict(faults=1), dict(time=0),
                        dict(guards=[last["guards"][0]], summary=dict(guards=1, reserved_pages=2))):
                b.write_text(json.dumps(dict(last, **bad)))
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    check_active(run, [a], [b])

    def test_ambiguous_snapshot(self):
        with self.assertRaises(ValueError):
            fields("lease=1 lease=2")

    def test_retirement_evidence_controls(self):
        scope = dict(tenant=1, session=2, namespace=3, epoch=4, generation=5, ranks=2)
        snap = dict(boot="host-a", module="m", time=1, faults=0,
                    stats=dict(guest_commands=8, rejections=0),
                    summary=dict(guards=0, reserved_pages=0), guards=[],
                    retired_summary=dict(retired=2, quarantined=0, retired_pages=4,
                                         scrubbed_pages=4, tlb_invals=4, dma_unmaps=4),
                    retired=[dict(scope, rank=i, transport=2, lease=10 + i, pages=2,
                                  submissions=1, tlb_inval=1, dma_unmapped=1,
                                  scrubbed=1, cpu_clear=0) for i in range(2)])
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "retired.json"
            p.write_text(json.dumps(snap))
            check_retired(["1:2:3:4:5:2"], [p], "mode2")
            for bad in (dict(tlb_inval=0), dict(dma_unmapped=0), dict(scrubbed=0)):
                changed = deepcopy(snap)
                changed["retired"][1].update(bad)
                p.write_text(json.dumps(changed))
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    check_retired(["1:2:3:4:5:2"], [p], "mode2")
            changed = deepcopy(snap)
            changed["retired_summary"]["quarantined"] = 1
            p.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                check_retired(["1:2:3:4:5:2"], [p], "mode2")
            # Mode 1 additionally requires cpu_clear=1
            changed = deepcopy(snap)
            for row in changed["retired"]:
                row["transport"] = 1
            p.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                check_retired(["1:2:3:4:5:2"], [p], "mode1")
            for row in changed["retired"]:
                row["cpu_clear"] = 1
            p.write_text(json.dumps(changed))
            check_retired(["1:2:3:4:5:2"], [p], "mode1")
