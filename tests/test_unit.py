#!/usr/bin/env python3
"""Unit tests for vllm-fort ABI, allocator, lifecycle, bridge, and router."""

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from vllm_fort import abi, allocator, lifecycle, router, vgsp_bridge  # noqa: E402


class TestABI(unittest.TestCase):
    def test_crc32_and_sizes(self):
        self.assertEqual(abi.HEADER_SIZE, 64)
        self.assertEqual(abi.RECORD_SIZE, 80)
        self.assertEqual(abi.crc32_ieee(b"123456789"), 0xCBF43926)

    def test_header_roundtrip(self):
        hdr = abi.MailboxHeader(
            ring_capacity=64,
            producer_seq=2,
            tenant_id=7,
            worker_id=1,
            generation=3,
        )
        raw = hdr.pack()
        self.assertEqual(len(raw), 64)
        out = abi.MailboxHeader.unpack(raw)
        self.assertEqual(out.tenant_id, 7)
        self.assertEqual(out.producer_seq, 2)
        self.assertEqual(out.record_size, 80)

    def test_record_roundtrip_and_bad_crc(self):
        rec = abi.make_record(
            abi.VGSP_KV_REC_TAG_RANGE,
            seq=2,
            tenant_id=7,
            worker_id=1,
            generation=3,
            gpu_va=0x700000000000,
            size=2 * 1024 * 1024,
            access=abi.VGSP_KV_ACCESS_READ | abi.VGSP_KV_ACCESS_WRITE,
            flags=abi.VGSP_KV_FLAG_KV_BLOCK,
            tag_cookie=0x1234,
        )
        self.assertEqual(rec.validate(), abi.VGSP_KV_OK)
        raw = bytearray(rec.pack())
        raw[-1] ^= 0x01
        parsed = abi.MailboxRecord.unpack(bytes(raw), verify=False)
        self.assertEqual(parsed.validate(), abi.VGSP_KV_ERR_BAD_CRC)

    def test_share_refused(self):
        rec = abi.make_record(
            abi.VGSP_KV_REC_SHARE,
            seq=1,
            tenant_id=1,
            worker_id=1,
            generation=1,
        )
        self.assertEqual(rec.validate(), abi.VGSP_KV_ERR_SHARE_DISABLED)


class TestPTEDecoder(unittest.TestCase):
    def test_ver2_vs_ver3_bit6_trap(self):
        pa = 0x12345000
        v2 = abi.make_ver2_vidmem_pte(pa)
        v2 |= 1 << 6  # VER2 read_only bit
        d2 = lifecycle.decode_pte(v2, abi.VGSP_KV_GMMU_FMT_VER2)
        self.assertEqual(d2["ver2_read_only"], 1)
        self.assertEqual(d2["ver3_pcf"], 0)
        self.assertEqual(d2["phys_addr"], pa)
        self.assertEqual(d2["ro_enforced_proven"], 0)

        v3 = abi.make_ver3_pte(pa, aperture=abi.VGSP_KV_AP_SYS_COH, pcf=0x08, kind=6)
        d3 = lifecycle.decode_pte(v3, abi.VGSP_KV_GMMU_FMT_VER3)
        self.assertEqual(d3["ver3_pcf"], 0x08)
        self.assertEqual(d3["ver2_read_only"], 0)
        self.assertEqual(d3["phys_addr"], pa)
        self.assertEqual(d3["ro_enforced_proven"], 0)


class TestAllocator(unittest.TestCase):
    def test_geometry_packing_and_padding(self):
        g = allocator.KVGeometry(num_blocks=32)
        self.assertEqual(g.block_bytes, 32768)
        self.assertEqual(g.granularity, 2 * 1024 * 1024)
        self.assertEqual(g.blocks_per_page, 64)
        self.assertEqual(g.pool_bytes, 2 * 1024 * 1024)
        self.assertEqual(g.padding_bytes, 1024 * 1024)
        g64 = allocator.KVGeometry(num_blocks=64)
        self.assertEqual(g64.pool_bytes, 2 * 1024 * 1024)
        self.assertEqual(g64.padding_bytes, 0)

    def test_geometry_rejects_page_splitting(self):
        with self.assertRaises(ValueError):
            allocator.KVGeometry(num_blocks=8, block_size=3, head_dim=64)
        with self.assertRaises(ValueError):
            allocator.KVGeometry(num_blocks=8, granularity=4096, block_size=64)

    def test_tenant_va_pools_disjoint_and_recycled_ids(self):
        g = allocator.KVGeometry(num_blocks=64)
        t1 = allocator.TenantKVAllocator(1, 1, 1, g)
        t2 = allocator.TenantKVAllocator(2, 1, 1, g)
        self.assertEqual(t1.base_va, allocator.tenant_va_base(1))
        self.assertEqual(t2.base_va, allocator.tenant_va_base(2))
        self.assertTrue(t1.va_ranges_disjoint(t2))
        t1.assert_owner_exclusive(t2)
        b0 = t1.allocate()
        for _ in range(63):
            t1.allocate()
        with self.assertRaises(MemoryError):
            t1.allocate()
        t1.free(b0)
        b_reused = t1.allocate()
        self.assertEqual(b_reused, b0)
        self.assertGreaterEqual(t1.reused_blocks, 1)
        for blk in t1.allocated_blocks:
            off = t1.offset_of_block(blk)
            self.assertLessEqual(off + g.block_bytes, g.granularity)
            self.assertTrue(t1.base_va <= t1.va_of_block(blk) < t1.base_va + g.pool_bytes)


class TestLifecycle(unittest.TestCase):
    def _mgr(self):
        return lifecycle.LifecycleManager()

    def test_root_collision_and_cross_tenant_pa(self):
        m = self._mgr()
        mdev, pdb1, pdb2 = 11, 0x10000000, 0x20000000
        self.assertEqual(m.bind_vas(mdev, 1, 10, pdb1, 1, 1, 1), 0)
        # Two tenant IDs, one root -> refused.
        self.assertEqual(
            m.bind_vas(mdev, 2, 20, pdb1, 2, 2, 1),
            abi.VGSP_KV_ERR_ROOT_COLLISION,
        )
        self.assertEqual(m.stats["root_collision_rejects"], 1)
        self.assertEqual(m.bind_vas(mdev, 2, 20, pdb2, 2, 2, 1), 0)
        self.assertEqual(m.snapshot()["distinct_pdb_roots"], 2)

        pa1, pa2 = 0x04000000, 0x08000000
        self.assertEqual(
            m.check_and_claim_page(mdev, 1, 10, pdb1, 0x7F0000000000,
                                   abi.make_ver2_vidmem_pte(pa1),
                                   abi.VGSP_KV_GMMU_FMT_VER2),
            0,
        )
        self.assertEqual(
            m.check_and_claim_page(mdev, 2, 20, pdb2, 0x7F0000000000,
                                   abi.make_ver2_vidmem_pte(pa2),
                                   abi.VGSP_KV_GMMU_FMT_VER2),
            0,
        )
        self.assertEqual(
            m.check_and_claim_page(mdev, 2, 20, pdb2, 0x7F0000001000,
                                   abi.make_ver2_vidmem_pte(pa1),
                                   abi.VGSP_KV_GMMU_FMT_VER2),
            abi.VGSP_KV_ERR_CROSS_TENANT_PA,
        )
        self.assertEqual(m.stats["cross_tenant_pa_rejects"], 1)
        # Same numeric VA on disjoint PA OK; both page sets tracked.
        self.assertEqual(m.snapshot()["owned_pages"], 2)
        m.purge_mdev(mdev)
        m.assert_post_teardown_clean()

    def test_mailbox_crc_seq_and_share(self):
        m = self._mgr()
        mdev, pdb = 12, 0x30000000
        rec = abi.make_record(
            abi.VGSP_KV_REC_BIND, seq=1, tenant_id=10, worker_id=1, generation=1
        )
        bad = abi.MailboxRecord(**{**rec.__dict__, "crc32": rec.crc32 ^ 1})
        self.assertEqual(
            m.ingest_mailbox_record(mdev, 1, 2, pdb, bad),
            abi.VGSP_KV_ERR_BAD_CRC,
        )
        self.assertEqual(m.ingest_mailbox_record(mdev, 1, 2, pdb, rec), 0)
        self.assertEqual(
            m.ingest_mailbox_record(mdev, 1, 2, pdb, rec),
            abi.VGSP_KV_ERR_BAD_SEQ,
        )
        tag = abi.make_record(
            abi.VGSP_KV_REC_TAG_RANGE,
            seq=2,
            tenant_id=10,
            worker_id=1,
            generation=1,
            gpu_va=0x700000000000,
            size=2 * 1024 * 1024,
            access=abi.VGSP_KV_ACCESS_READ | abi.VGSP_KV_ACCESS_WRITE,
            flags=abi.VGSP_KV_FLAG_KV_BLOCK,
            tag_cookie=0xFEEDFACE,
        )
        self.assertEqual(m.ingest_mailbox_record(mdev, 1, 2, pdb, tag), 0)
        self.assertEqual(m.snapshot()["active_ranges"], 1)
        share = abi.make_record(
            abi.VGSP_KV_REC_SHARE, seq=3, tenant_id=10, worker_id=1, generation=1
        )
        self.assertEqual(
            m.ingest_mailbox_record(mdev, 1, 2, pdb, share),
            abi.VGSP_KV_ERR_SHARE_DISABLED,
        )
        self.assertEqual(m.stats["share_rejects"], 1)

    def test_retirement_and_incomplete_barrier_quarantine(self):
        m = self._mgr()
        mdev, pdb1, pdb2 = 13, 0x40000000, 0x50000000
        self.assertEqual(m.bind_vas(mdev, 1, 10, pdb1, 1, 1, 1, 2), 0)
        self.assertEqual(m.bind_channel(mdev, 1, 0x100, 10, 1, 1, 1), 0)
        self.assertEqual(m.bind_vas(mdev, 2, 20, pdb2, 2, 2, 1, 1), 0)
        self.assertEqual(m.bind_channel(mdev, 2, 0x200, 20, 2, 2, 1), 0)
        self.assertEqual(m.check_dispatch(mdev, 1, 0x100, 10, pdb1, 1), 0)
        self.assertEqual(
            m.check_dispatch(mdev, 1, 0x100, 10, pdb1, 2),
            abi.VGSP_KV_ERR_STALE_GEN,
        )

        pa_reclaim, pa_q, pa_ctrl = 0x09000000, 0x0A000000, 0x0B000000
        for cli, vas, pdb, pa in (
            (1, 10, pdb1, pa_reclaim),
            (2, 20, pdb2, pa_ctrl),
        ):
            self.assertEqual(
                m.check_and_claim_page(mdev, cli, vas, pdb, 0x100000,
                                       abi.make_ver2_vidmem_pte(pa),
                                       abi.VGSP_KV_GMMU_FMT_VER2),
                0,
            )
        # Complete retirement for T1.
        self.assertEqual(m.retire_begin(mdev, 1, 10), 0)
        self.assertEqual(
            m.check_dispatch(mdev, 1, 0x100, 10, pdb1, 1),
            abi.VGSP_KV_ERR_STALE_GEN,
        )
        self.assertEqual(m.retire_ack_rank(mdev, 1, 10), 0)
        self.assertEqual(m.retire_ack_rank(mdev, 1, 10), 0)
        self.assertEqual(m.retire_ack_inval(mdev, 1, 10, True, True), 0)
        self.assertEqual(m.retire_ack_scrub(mdev, 1, 10), 0)
        self.assertEqual(m.retire_finalize(mdev, 1, 10), 0)
        self.assertEqual(m.stats["retirements_completed"], 1)
        self.assertEqual(m.stats["scrubs_completed"], 1)
        # T2 may now own reclaimed page.
        self.assertEqual(
            m.check_and_claim_page(mdev, 2, 20, pdb2, 0x200000,
                                   abi.make_ver2_vidmem_pte(pa_reclaim),
                                   abi.VGSP_KV_GMMU_FMT_VER2),
            0,
        )
        # Rebind T1 gen2, claim quarantine page, retire with 1 of 2 ranks.
        self.assertEqual(m.bind_vas(mdev, 1, 10, pdb1, 1, 1, 2, 2), 0)
        self.assertEqual(m.bind_channel(mdev, 1, 0x100, 10, 1, 1, 2), 0)
        self.assertEqual(
            m.check_and_claim_page(mdev, 1, 10, pdb1, 0x300000,
                                   abi.make_ver2_vidmem_pte(pa_q),
                                   abi.VGSP_KV_GMMU_FMT_VER2),
            0,
        )
        self.assertEqual(m.retire_begin(mdev, 1, 10), 0)
        self.assertEqual(m.retire_ack_rank(mdev, 1, 10), 0)
        self.assertEqual(m.retire_ack_inval(mdev, 1, 10, True, True), 0)
        self.assertEqual(m.retire_ack_scrub(mdev, 1, 10), 0)
        self.assertEqual(
            m.retire_finalize(mdev, 1, 10), abi.VGSP_KV_ERR_QUARANTINED
        )
        self.assertEqual(m.stats["barrier_incomplete_quarantines"], 1)
        self.assertGreaterEqual(m.snapshot()["quarantined_pages"], 1)
        self.assertEqual(
            m.check_and_claim_page(mdev, 2, 20, pdb2, 0x400000,
                                   abi.make_ver2_vidmem_pte(pa_q),
                                   abi.VGSP_KV_GMMU_FMT_VER2),
            abi.VGSP_KV_ERR_QUARANTINED,
        )
        # Sibling T2 still dispatches.
        self.assertEqual(m.check_dispatch(mdev, 2, 0x200, 20, pdb2, 1), 0)
        # Other mdev independent.
        self.assertEqual(m.bind_vas(mdev + 1, 1, 10, pdb1, 1, 1, 1, 1), 0)
        self.assertEqual(
            m.check_and_claim_page(mdev + 1, 1, 10, pdb1, 0x300000,
                                   abi.make_ver2_vidmem_pte(pa_q),
                                   abi.VGSP_KV_GMMU_FMT_VER2),
            0,
        )
        m.purge_mdev(mdev)
        m.purge_mdev(mdev + 1)
        m.assert_post_teardown_clean()


class TestBridgeAndRouter(unittest.TestCase):
    def test_snapshot_parse_and_contract(self):
        text = "\n".join(
            [
                "abi_version=1",
                "enabled=1",
                "active_bindings=2",
                "distinct_pdb_roots=2",
                "active_ranges=2",
                "owned_pages=4",
                "quarantined_pages=0",
                "retirements_started=0",
                "retirements_completed=0",
                "scrubs_completed=0",
            ]
        )
        snap = vgsp_bridge.parse_snapshot(text)
        self.assertEqual(snap["abi_version"], 1)
        self.assertTrue(vgsp_bridge.post_teardown_clean(snap) is False)
        snap2 = {
            k: 0
            for k in (
                "active_bindings",
                "active_ranges",
                "owned_pages",
                "quarantined_pages",
                "distinct_pdb_roots",
            )
        }
        self.assertTrue(vgsp_bridge.post_teardown_clean(snap2))
        contract = vgsp_bridge.verify_contract()
        self.assertEqual(contract["local_abi_version"], 1)
        if Path(contract["open_iov_header"]).exists():
            self.assertTrue(contract["ok"], contract)

    def test_router_fail_closed(self):
        geo = allocator.KVGeometry(num_blocks=64)
        r = router.Router(
            worker_bin=ROOT / "build" / "vllm_kv_worker",
            artifact_dir=ROOT / "artifacts" / "unit-router",
        )
        t1 = router.TenantSpec(tenant_id=1, ranks=2, geometry=geo)
        t2 = router.TenantSpec(tenant_id=2, ranks=1, geometry=geo)
        r.register_tenant(t1)
        r.register_tenant(t2)
        r.dispatch(1)
        r.dispatch(2)

        # Two tenant IDs, one root -> refused.
        bad = router.TenantSpec(tenant_id=3, pdb_pa=t1.pdb_pa, geometry=geo)
        with self.assertRaises(router.DispatchBlocked) as cm:
            r.register_tenant(bad)
        self.assertEqual(cm.exception.code, abi.VGSP_KV_ERR_ROOT_COLLISION)

        # Undeclared owner.
        with self.assertRaises(router.DispatchBlocked) as cm:
            r.dispatch(99)
        self.assertEqual(cm.exception.code, abi.VGSP_KV_ERR_UNDECLARED)

        # Stale generation.
        with self.assertRaises(router.DispatchBlocked) as cm:
            r.dispatch(1, generation=99)
        self.assertEqual(cm.exception.code, abi.VGSP_KV_ERR_STALE_GEN)

        # Claim a T1 page, then incomplete rank barrier -> quarantine.
        pa = 0x0A000000
        self.assertEqual(
            r.lifecycle.check_and_claim_page(
                r.mdev_key, t1.h_client, t1.h_vaspace, t1.pdb_pa,
                0x7F0000000000, abi.make_ver2_vidmem_pte(pa),
                abi.VGSP_KV_GMMU_FMT_VER2,
            ),
            0,
        )
        rc = r.retire_tenant(1, ranks_acked=1)
        self.assertEqual(rc, abi.VGSP_KV_ERR_QUARANTINED)
        with self.assertRaises(router.DispatchBlocked) as cm:
            r.dispatch(1)
        self.assertEqual(cm.exception.code, abi.VGSP_KV_ERR_QUARANTINED)
        # Sibling T2 page claim of quarantined PA refused.
        self.assertEqual(
            r.lifecycle.check_and_claim_page(
                r.mdev_key, t2.h_client, t2.h_vaspace, t2.pdb_pa,
                0x7F0000001000, abi.make_ver2_vidmem_pte(pa),
                abi.VGSP_KV_GMMU_FMT_VER2,
            ),
            abi.VGSP_KV_ERR_QUARANTINED,
        )
        r.dispatch(2)  # sibling continues
        r.teardown()
        r.lifecycle.assert_post_teardown_clean()


if __name__ == "__main__":
    unittest.main(verbosity=2)
