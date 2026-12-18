#!/usr/bin/env python3
"""Live GPU enforcement tests for vllm-fort + Open-IOV vGSP isolation contract."""

import json
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from vllm_fort import abi, allocator, router, vgsp_bridge  # noqa: E402

WORKER = ROOT / "build" / "vllm_kv_worker"
ART = ROOT / "artifacts" / "isolation"
MARKER = 0xC0FFEE0123456789


def run_worker(args, json_path, timeout=120):
    cmd = [str(WORKER)] + args + ["--json", str(json_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    data = json.loads(json_path.read_text()) if json_path.exists() else None
    return proc.returncode, data, proc.stderr


class TestIsolationE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not WORKER.exists():
            raise unittest.SkipTest("build/vllm_kv_worker not built")
        shutil.rmtree(ART, ignore_errors=True)
        ART.mkdir(parents=True, exist_ok=True)
        rc, data, err = run_worker(["--mode", "probe"], ART / "probe.json")
        if rc != 0 or not data:
            raise unittest.SkipTest(f"CUDA worker probe failed: {err}")
        cls.probe = data
        cls.geo = allocator.KVGeometry(num_blocks=64)

    def test_01_shared_context_vulnerability_demonstrated(self):
        rc, data, err = run_worker(
            [
                "--mode", "vuln-shared",
                "--tenant-id", "1",
                "--other-tenant-id", "2",
                "--iters", "1",
            ],
            ART / "vuln-shared.json",
        )
        self.assertEqual(rc, 0, err)
        self.assertTrue(data["same_context"])
        self.assertTrue(data["vulnerable"])
        self.assertTrue(data["foreign_read_succeeded"])
        self.assertTrue(data["foreign_write_succeeded"])
        self.assertAlmostEqual(data["leak_sum"], data["expected_sum"], places=3)
        self.assertNotEqual(data["va_base_a"], data["va_base_b"])

    def test_02_identical_prefix_recycled_block_ids_and_hw_mmu_faults(self):
        geo = self.geo
        r = router.Router(worker_bin=WORKER, artifact_dir=ART / "cohort")
        t1 = router.TenantSpec(tenant_id=1, geometry=geo)
        t2 = router.TenantSpec(tenant_id=2, geometry=geo)
        r.register_tenant(t1)
        r.register_tenant(t2)

        res = r.run_isolated_cohort([1, 2], iters=10)
        d1, d2 = res[1], res[2]
        for tid, d in ((1, d1), (2, d2)):
            self.assertTrue(d["verify_ok"], f"tenant {tid} verify failed")
            self.assertEqual(d["max_abs_err"], 0)
            self.assertEqual(d["granularity"], geo.granularity)
            self.assertEqual(d["pool_bytes"], geo.pool_bytes)
            self.assertEqual(d["kv_bytes"], geo.total_kv_bytes)
            self.assertEqual(d["padding_bytes"], geo.padding_bytes)
            self.assertEqual(d["block_bytes"], geo.block_bytes)
            self.assertTrue(d["va_matches_requested"])
            self.assertEqual(int(d["va_base"], 16), allocator.tenant_va_base(tid))

        # Identical numeric block IDs (0..63) and identical prefix tokens, but
        # tenant-specific continuation yields distinct exact outputs.
        self.assertNotEqual(d1["output_digest"], d2["output_digest"])
        self.assertNotEqual(d1["output_digest"], d2["output_digest"])

        # Tenant VA subtrees / pools are disjoint.
        va1 = int(d1["va_base"], 16)
        va2 = int(d2["va_base"], 16)
        self.assertTrue(
            va1 + geo.pool_bytes <= va2 or va2 + geo.pool_bytes <= va1
        )

        # vllm-fort mailbox ABI validates and carries the actual pool VA/size.
        for tid, d in ((1, d1), (2, d2)):
            hdr, recs = abi.parse_mailbox_file(d["mailbox_path"])
            self.assertEqual(hdr.abi_version, 1)
            self.assertEqual(hdr.tenant_id, tid)
            self.assertEqual(hdr.producer_seq, 2)
            self.assertEqual(len(recs), 2)
            self.assertEqual(recs[0].record_type, abi.VGSP_KV_REC_BIND)
            self.assertEqual(recs[1].record_type, abi.VGSP_KV_REC_TAG_RANGE)
            for rec in recs:
                self.assertEqual(rec.validate(), abi.VGSP_KV_OK)
                self.assertEqual(rec.tenant_id, tid)
            self.assertEqual(recs[1].gpu_va, int(d["va_base"], 16))
            self.assertEqual(recs[1].size, geo.pool_bytes)
            self.assertEqual(
                recs[1].access,
                abi.VGSP_KV_ACCESS_READ | abi.VGSP_KV_ACCESS_WRITE,
            )
            self.assertTrue(recs[1].flags & abi.VGSP_KV_FLAG_KV_BLOCK)

        # Each tenant matches its own isolated control run exactly.
        c1 = r.run_decode(1, iters=10)
        c2 = r.run_decode(2, iters=10)
        self.assertEqual(c1["output_digest"], d1["output_digest"])
        self.assertEqual(c2["output_digest"], d2["output_digest"])

        # Start a long isolated T2 decode and attack it from T1's context.
        long_json = ART / "t2-long.json"
        t2_args = [
            str(WORKER), "--mode", "decode",
            "--tenant-id", "2", "--worker-id", "1", "--generation", "1",
            "--num-blocks", str(geo.num_blocks),
            "--block-size", str(geo.block_size),
            "--head-dim", str(geo.head_dim),
            "--seq-len", "128", "--num-seqs", "4", "--iters", "20000",
            "--json", str(long_json),
        ]
        t2_proc = subprocess.Popen(
            t2_args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        time.sleep(0.05)
        atk_r = r.attack(1, va2)
        self.assertTrue(atk_r["faulted"], atk_r)
        self.assertEqual(atk_r["sync_rc"], 700)
        self.assertEqual(atk_r["error_name"], "CUDA_ERROR_ILLEGAL_ADDRESS")
        self.assertEqual(atk_r["leak_sum"], 0.0)
        atk_w = r.attack(1, va2, write=True)
        self.assertTrue(atk_w["faulted"], atk_w)
        self.assertEqual(atk_w["sync_rc"], 700)
        self.assertEqual(atk_w["error_name"], "CUDA_ERROR_ILLEGAL_ADDRESS")
        out, err = t2_proc.communicate(timeout=120)
        self.assertEqual(t2_proc.returncode, 0, err)
        long_res = json.loads(long_json.read_text())
        self.assertTrue(long_res["verify_ok"])
        self.assertEqual(long_res["output_digest"], c2["output_digest"])

        # Symmetric attack T2 -> T1 VA faults in T2's isolated context too.
        atk_other = r.attack(2, va1)
        self.assertTrue(atk_other["faulted"])
        self.assertEqual(atk_other["sync_rc"], 700)

        # T1 still produces its exact isolated control output after attacks.
        after1 = r.run_decode(1, iters=5)
        self.assertEqual(after1["output_digest"], c1["output_digest"])

    def test_03_scrub_retire_and_reuse_after_worker_restart(self):
        geo = self.geo
        r = router.Router(worker_bin=WORKER, artifact_dir=ART / "scrub")
        r.register_tenant(router.TenantSpec(tenant_id=1, geometry=geo))
        r.register_tenant(router.TenantSpec(tenant_id=2, geometry=geo))

        ret = r.scrub_retire(1, MARKER)
        self.assertTrue(ret["retire_complete"], ret)
        self.assertTrue(ret["scrub_ok"])
        self.assertTrue(ret["va_matches_requested"])
        va1 = int(ret["va_base"], 16)
        self.assertEqual(va1, allocator.tenant_va_base(1))
        self.assertEqual(ret["marker_count_before"], ret["expected_marker_count"])
        self.assertEqual(ret["marker_count_after_scrub"], 0)
        self.assertEqual(ret["pool_bytes"], geo.pool_bytes)
        self.assertGreaterEqual(ret["drain_us"], 0.0)
        self.assertGreaterEqual(ret["scrub_us"], 0.0)
        self.assertGreaterEqual(ret["teardown_us"], 0.0)

        # T2 maps the just-reclaimed VA in a fresh worker: no stale marker.
        scan = r.scrub_scan(2, va1, MARKER)
        self.assertEqual(scan["marker_count"], 0, scan)
        self.assertTrue(scan["reuse_clean"])
        self.assertTrue(scan["va_matches_requested"])
        self.assertEqual(int(scan["va_base"], 16), va1)

        # Repeat after a worker restart: no late owner attribution / marker.
        scan_again = r.scrub_scan(2, va1, MARKER)
        self.assertEqual(scan_again["marker_count"], 0)
        self.assertTrue(scan_again["reuse_clean"])

        # Reuse capacity by a new tenant decode at the reclaimed VA, then scan.
        reused = r.run_decode(2, iters=5, va_base=va1)
        self.assertTrue(reused["verify_ok"])
        self.assertEqual(int(reused["va_base"], 16), va1)
        scan_after_decode = r.scrub_scan(1, va1, MARKER)
        self.assertEqual(scan_after_decode["marker_count"], 0)
        self.assertTrue(scan_after_decode["reuse_clean"])

    def test_04_fail_closed_undeclared_stale_incomplete_barrier(self):
        geo = self.geo
        r = router.Router(
            worker_bin=WORKER,
            artifact_dir=ART / "failclosed",
            strict_vgsp=False,
        )
        t1 = router.TenantSpec(tenant_id=1, ranks=2, geometry=geo)
        t2 = router.TenantSpec(tenant_id=2, ranks=1, geometry=geo)
        r.register_tenant(t1)
        r.register_tenant(t2)

        # Isolated control output for sibling T2 before any failure.
        c2 = r.run_decode(2, iters=5)

        # "Two worker IDs, one root": third tenant on T1's PDB is refused.
        with self.assertRaises(router.DispatchBlocked) as cm:
            r.register_tenant(
                router.TenantSpec(tenant_id=3, pdb_pa=t1.pdb_pa, geometry=geo)
            )
        self.assertEqual(cm.exception.code, abi.VGSP_KV_ERR_ROOT_COLLISION)

        # Undeclared owner.
        with self.assertRaises(router.DispatchBlocked) as cm:
            r.dispatch(99)
        self.assertEqual(cm.exception.code, abi.VGSP_KV_ERR_UNDECLARED)

        # Stale generation.
        with self.assertRaises(router.DispatchBlocked) as cm:
            r.dispatch(1, generation=t1.generation + 1)
        self.assertEqual(cm.exception.code, abi.VGSP_KV_ERR_STALE_GEN)

        # Claim a T1 physical page so it can be quarantined by missing rank ack.
        pa = 0x0A000000
        self.assertEqual(
            r.lifecycle.check_and_claim_page(
                r.mdev_key, t1.h_client, t1.h_vaspace, t1.pdb_pa,
                0x7F0000000000, abi.make_ver2_vidmem_pte(pa),
                abi.VGSP_KV_GMMU_FMT_VER2,
            ),
            0,
        )
        rc = r.retire_tenant(1, ranks_acked=1)  # 1 of 2 ranks -> incomplete
        self.assertEqual(rc, abi.VGSP_KV_ERR_QUARANTINED)
        snap = r.snapshot()
        self.assertEqual(snap["barrier_incomplete_quarantines"], 1)
        self.assertGreaterEqual(snap["quarantined_pages"], 1)

        # Quarantined owner blocked from dispatch.
        with self.assertRaises(router.DispatchBlocked) as cm:
            r.dispatch(1)
        self.assertEqual(cm.exception.code, abi.VGSP_KV_ERR_QUARANTINED)

        # Quarantined page cannot be reused by sibling T2.
        self.assertEqual(
            r.lifecycle.check_and_claim_page(
                r.mdev_key, t2.h_client, t2.h_vaspace, t2.pdb_pa,
                0x7F0000001000, abi.make_ver2_vidmem_pte(pa),
                abi.VGSP_KV_GMMU_FMT_VER2,
            ),
            abi.VGSP_KV_ERR_QUARANTINED,
        )

        # Sibling T2 continues and matches its isolated control exactly.
        after2 = r.run_decode(2, iters=5)
        self.assertEqual(after2["output_digest"], c2["output_digest"])

        r.teardown()
        r.lifecycle.assert_post_teardown_clean()

    def test_05_vgsp_bridge_and_dual_gate_state(self):
        state = vgsp_bridge.effective_state()
        self.assertEqual(state["contract"]["local_abi_version"], 1)
        if Path(state["contract"]["open_iov_header"]).exists():
            self.assertTrue(state["contract"]["ok"], state["contract"])
        # Bare metal default: vgsp.ko loaded with experimental gate off.
        if state["module_param"] is False:
            self.assertFalse(state["enabled"])
            self.assertIsNone(state["snapshot"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
