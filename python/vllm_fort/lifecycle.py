"""Control-plane mirror of vgsp_kv_isolation_core.h lifecycle & ownership rules."""

from __future__ import annotations

import dataclasses
from collections import Counter
from typing import Dict, List, Optional, Tuple

from . import abi

PAGE_SIZE = 4096
PAGE_MASK = ~(PAGE_SIZE - 1)

MAX_BINDINGS = 64
MAX_CHANNELS = 256
MAX_RANGES = 256
MAX_PAGES = 4096

STAT_KEYS = [
    "active_bindings",
    "distinct_pdb_roots",
    "active_ranges",
    "owned_pages",
    "quarantined_pages",
    "retirements_started",
    "retirements_completed",
    "scrubs_completed",
    "mailbox_records_ok",
    "mailbox_crc_errors",
    "mailbox_seq_errors",
    "root_collision_rejects",
    "cross_tenant_pa_rejects",
    "quarantine_rejects",
    "undeclared_rejects",
    "stale_gen_rejects",
    "share_rejects",
    "barrier_incomplete_quarantines",
    "dispatch_checks_ok",
    "pte_checks_ok",
]


@dataclasses.dataclass
class TenantBinding:
    mdev_key: int
    h_client: int
    h_vaspace: int
    pdb_pa: int
    tenant_id: int
    worker_id: int
    generation: int
    state: int = abi.VGSP_KV_STATE_ACTIVE
    ranks_expected: int = 1
    ranks_drained: int = 0
    inval_acked: bool = False
    bar1_aliases_zapped: bool = False
    scrubbed: bool = False
    last_seq: int = 0


@dataclasses.dataclass
class ChannelBinding:
    mdev_key: int
    h_client: int
    h_channel: int
    h_vaspace: int
    tenant_id: int
    worker_id: int
    generation: int
    pdb_pa: int


@dataclasses.dataclass
class RangeTag:
    mdev_key: int
    h_client: int
    tenant_id: int
    worker_id: int
    generation: int
    gpu_va: int
    size: int
    access: int
    flags: int
    tag_cookie: int
    state: int = abi.VGSP_KV_STATE_ACTIVE


@dataclasses.dataclass
class PageOwner:
    mdev_key: int
    aperture: int
    pa_page: int
    tenant_id: int
    worker_id: int
    generation: int
    pdb_pa: int
    state: int = abi.VGSP_KV_STATE_ACTIVE
    refcnt: int = 1


def decode_pte(raw_pte: int, fmt: int) -> Dict[str, int]:
    """Architecture-aware GMMU leaf decoder (VER2 vs VER3 bit 6 trap guarded)."""
    out = {
        "fmt": fmt,
        "valid": raw_pte & 1,
        "aperture": (raw_pte >> 1) & 0x3,
        "kind": 0,
        "ver2_volatile": 0,
        "ver2_encrypted": 0,
        "ver2_privilege": 0,
        "ver2_read_only": 0,
        "ver2_atomic_disable": 0,
        "ver3_pcf": 0,
        "ro_enforced_proven": 0,
        "phys_addr": 0,
    }
    if fmt == abi.VGSP_KV_GMMU_FMT_VER2:
        out["ver2_volatile"] = (raw_pte >> 3) & 1
        out["ver2_encrypted"] = (raw_pte >> 4) & 1
        out["ver2_privilege"] = (raw_pte >> 5) & 1
        out["ver2_read_only"] = (raw_pte >> 6) & 1
        out["ver2_atomic_disable"] = (raw_pte >> 7) & 1
        out["kind"] = (raw_pte >> 56) & 0xFF
        if out["aperture"] == abi.VGSP_KV_AP_VIDMEM:
            out["phys_addr"] = ((raw_pte >> 8) & 0xFFFFFFF) << 12
        else:
            out["phys_addr"] = ((raw_pte >> 8) & 0xFFFFFFFFF) << 12
        return out
    if fmt == abi.VGSP_KV_GMMU_FMT_VER3:
        out["ver3_pcf"] = (raw_pte >> 3) & 0x1F
        out["kind"] = (raw_pte >> 8) & 0xF
        out["phys_addr"] = raw_pte & 0x000FFFFFFFFFF000
        return out
    raise ValueError("unknown GMMU format")


class LifecycleManager:
    """Mirrors kernel/vgsp_kv_isolation_core.h fail-closed policy."""

    def __init__(self) -> None:
        self.bindings: Dict[Tuple[int, int, int], TenantBinding] = {}
        self.channels: Dict[Tuple[int, int, int], ChannelBinding] = {}
        self.ranges: List[RangeTag] = []
        self.pages: Dict[Tuple[int, int, int], PageOwner] = {}
        self.stats: Counter = Counter({k: 0 for k in STAT_KEYS})

    @staticmethod
    def _bkey(mdev_key: int, h_client: int, h_vaspace: int) -> Tuple[int, int, int]:
        return (mdev_key, h_client, h_vaspace)

    def _recompute_roots(self) -> None:
        roots = {
            (b.mdev_key, b.pdb_pa)
            for b in self.bindings.values()
            if b.pdb_pa
        }
        self.stats["distinct_pdb_roots"] = len(roots)

    def bind_vas(
        self,
        mdev_key: int,
        h_client: int,
        h_vaspace: int,
        pdb_pa: int,
        tenant_id: int,
        worker_id: int,
        generation: int,
        ranks_expected: int = 1,
    ) -> int:
        if not mdev_key or not tenant_id or not generation or not pdb_pa:
            return abi.VGSP_KV_ERR_INVAL
        # Root-collision check: two distinct tenants may not share one PDB.
        for b in self.bindings.values():
            if (
                b.mdev_key == mdev_key
                and b.pdb_pa == pdb_pa
                and b.tenant_id != tenant_id
            ):
                self.stats["root_collision_rejects"] += 1
                return abi.VGSP_KV_ERR_ROOT_COLLISION

        key = self._bkey(mdev_key, h_client, h_vaspace)
        existing = self.bindings.get(key)
        if existing is not None:
            if existing.state == abi.VGSP_KV_STATE_QUARANTINED:
                self.stats["quarantine_rejects"] += 1
                return abi.VGSP_KV_ERR_QUARANTINED
            if existing.tenant_id != tenant_id:
                self.stats["root_collision_rejects"] += 1
                return abi.VGSP_KV_ERR_ROOT_COLLISION
            if generation < existing.generation:
                self.stats["stale_gen_rejects"] += 1
                return abi.VGSP_KV_ERR_STALE_GEN
            existing.worker_id = worker_id
            existing.generation = generation
            existing.pdb_pa = pdb_pa
            existing.state = abi.VGSP_KV_STATE_ACTIVE
            existing.ranks_expected = max(1, ranks_expected)
            existing.ranks_drained = 0
            existing.inval_acked = False
            existing.bar1_aliases_zapped = False
            existing.scrubbed = False
            self._recompute_roots()
            return abi.VGSP_KV_OK

        if len(self.bindings) >= MAX_BINDINGS:
            return abi.VGSP_KV_ERR_CAPACITY
        self.bindings[key] = TenantBinding(
            mdev_key=mdev_key,
            h_client=h_client,
            h_vaspace=h_vaspace,
            pdb_pa=pdb_pa,
            tenant_id=tenant_id,
            worker_id=worker_id,
            generation=generation,
            ranks_expected=max(1, ranks_expected),
        )
        self.stats["active_bindings"] = len(self.bindings)
        self._recompute_roots()
        return abi.VGSP_KV_OK

    def bind_channel(
        self,
        mdev_key: int,
        h_client: int,
        h_channel: int,
        h_vaspace: int,
        tenant_id: int,
        worker_id: int,
        generation: int,
    ) -> int:
        if not mdev_key or not h_channel or not tenant_id or not generation:
            return abi.VGSP_KV_ERR_INVAL
        b = self.bindings.get(self._bkey(mdev_key, h_client, h_vaspace))
        if b is None or b.tenant_id != tenant_id:
            self.stats["undeclared_rejects"] += 1
            return abi.VGSP_KV_ERR_UNDECLARED
        if b.state == abi.VGSP_KV_STATE_QUARANTINED:
            self.stats["quarantine_rejects"] += 1
            return abi.VGSP_KV_ERR_QUARANTINED
        if b.state != abi.VGSP_KV_STATE_ACTIVE or b.generation != generation:
            self.stats["stale_gen_rejects"] += 1
            return abi.VGSP_KV_ERR_STALE_GEN
        ckey = (mdev_key, h_client, h_channel)
        existing = self.channels.get(ckey)
        if existing is not None:
            if existing.tenant_id != tenant_id:
                self.stats["root_collision_rejects"] += 1
                return abi.VGSP_KV_ERR_ROOT_COLLISION
            existing.h_vaspace = h_vaspace
            existing.worker_id = worker_id
            existing.generation = generation
            existing.pdb_pa = b.pdb_pa
            return abi.VGSP_KV_OK
        if len(self.channels) >= MAX_CHANNELS:
            return abi.VGSP_KV_ERR_CAPACITY
        self.channels[ckey] = ChannelBinding(
            mdev_key=mdev_key,
            h_client=h_client,
            h_channel=h_channel,
            h_vaspace=h_vaspace,
            tenant_id=tenant_id,
            worker_id=worker_id,
            generation=generation,
            pdb_pa=b.pdb_pa,
        )
        return abi.VGSP_KV_OK

    def check_dispatch(
        self,
        mdev_key: int,
        h_client: int,
        h_channel: int,
        h_vaspace: int,
        pdb_pa: int,
        expected_generation: int = 0,
    ) -> int:
        if not mdev_key:
            return abi.VGSP_KV_ERR_INVAL
        c = self.channels.get((mdev_key, h_client, h_channel))
        if c is None:
            self.stats["undeclared_rejects"] += 1
            return abi.VGSP_KV_ERR_UNDECLARED
        b = self.bindings.get(self._bkey(mdev_key, h_client, h_vaspace))
        if b is None or b.tenant_id != c.tenant_id:
            self.stats["undeclared_rejects"] += 1
            return abi.VGSP_KV_ERR_UNDECLARED
        if b.state == abi.VGSP_KV_STATE_QUARANTINED:
            self.stats["quarantine_rejects"] += 1
            return abi.VGSP_KV_ERR_QUARANTINED
        if (
            b.state != abi.VGSP_KV_STATE_ACTIVE
            or b.generation != c.generation
            or (expected_generation and b.generation != expected_generation)
        ):
            self.stats["stale_gen_rejects"] += 1
            return abi.VGSP_KV_ERR_STALE_GEN
        if not pdb_pa or b.pdb_pa != pdb_pa or c.pdb_pa != pdb_pa:
            self.stats["root_collision_rejects"] += 1
            return abi.VGSP_KV_ERR_ROOT_COLLISION
        self.stats["dispatch_checks_ok"] += 1
        return abi.VGSP_KV_OK

    def check_and_claim_page(
        self,
        mdev_key: int,
        h_client: int,
        h_vaspace: int,
        pdb_pa: int,
        gpu_va: int,
        raw_pte: int,
        gmmu_fmt: int,
    ) -> int:
        del gpu_va
        if not mdev_key:
            return abi.VGSP_KV_ERR_INVAL
        try:
            dec = decode_pte(raw_pte, gmmu_fmt)
        except ValueError:
            return abi.VGSP_KV_ERR_INVAL
        if not dec["valid"]:
            return abi.VGSP_KV_ERR_INVAL
        if dec["aperture"] == abi.VGSP_KV_AP_PEER:
            return abi.VGSP_KV_ERR_CROSS_TENANT_PA
        b = self.bindings.get(self._bkey(mdev_key, h_client, h_vaspace))
        if b is None:
            self.stats["undeclared_rejects"] += 1
            return abi.VGSP_KV_ERR_UNDECLARED
        if b.state == abi.VGSP_KV_STATE_QUARANTINED:
            self.stats["quarantine_rejects"] += 1
            return abi.VGSP_KV_ERR_QUARANTINED
        if b.state != abi.VGSP_KV_STATE_ACTIVE:
            self.stats["stale_gen_rejects"] += 1
            return abi.VGSP_KV_ERR_STALE_GEN
        if b.pdb_pa != pdb_pa:
            self.stats["root_collision_rejects"] += 1
            return abi.VGSP_KV_ERR_ROOT_COLLISION

        pa_page = dec["phys_addr"] & PAGE_MASK
        pkey = (mdev_key, dec["aperture"], pa_page)
        p = self.pages.get(pkey)
        if p is not None:
            if p.state == abi.VGSP_KV_STATE_QUARANTINED:
                self.stats["quarantine_rejects"] += 1
                return abi.VGSP_KV_ERR_QUARANTINED
            if p.tenant_id != b.tenant_id:
                self.stats["cross_tenant_pa_rejects"] += 1
                return abi.VGSP_KV_ERR_CROSS_TENANT_PA
            if p.generation != b.generation:
                self.stats["stale_gen_rejects"] += 1
                return abi.VGSP_KV_ERR_STALE_GEN
            p.refcnt += 1
            self.stats["pte_checks_ok"] += 1
            return abi.VGSP_KV_OK
        if len(self.pages) >= MAX_PAGES:
            return abi.VGSP_KV_ERR_CAPACITY
        self.pages[pkey] = PageOwner(
            mdev_key=mdev_key,
            aperture=dec["aperture"],
            pa_page=pa_page,
            tenant_id=b.tenant_id,
            worker_id=b.worker_id,
            generation=b.generation,
            pdb_pa=b.pdb_pa,
        )
        self.stats["owned_pages"] += 1
        self.stats["pte_checks_ok"] += 1
        return abi.VGSP_KV_OK

    def release_page(self, mdev_key: int, aperture: int, pa: int) -> None:
        pkey = (mdev_key, aperture, pa & PAGE_MASK)
        p = self.pages.get(pkey)
        if p is None:
            return
        if p.state == abi.VGSP_KV_STATE_QUARANTINED:
            return
        if p.refcnt > 1:
            p.refcnt -= 1
            return
        del self.pages[pkey]
        self.stats["owned_pages"] = max(0, self.stats["owned_pages"] - 1)

    def ingest_mailbox_record(
        self,
        mdev_key: int,
        h_client: int,
        h_vaspace: int,
        pdb_pa: int,
        rec: abi.MailboxRecord,
    ) -> int:
        if not mdev_key or rec is None:
            return abi.VGSP_KV_ERR_INVAL
        if (
            rec.magic != abi.VGSP_KV_MAILBOX_REC_MAGIC
            or rec.abi_version != abi.VGSP_KV_ABI_VERSION
        ):
            return abi.VGSP_KV_ERR_INVAL
        if rec.computed_crc() != rec.crc32:
            self.stats["mailbox_crc_errors"] += 1
            return abi.VGSP_KV_ERR_BAD_CRC
        if not rec.seq or not rec.tenant_id or not rec.generation:
            return abi.VGSP_KV_ERR_INVAL
        if (
            rec.record_type == abi.VGSP_KV_REC_SHARE
            or rec.flags & abi.VGSP_KV_FLAG_SHARED
        ):
            self.stats["share_rejects"] += 1
            return abi.VGSP_KV_ERR_SHARE_DISABLED

        key = self._bkey(mdev_key, h_client, h_vaspace)
        b = self.bindings.get(key)
        if b is not None and rec.seq <= b.last_seq:
            self.stats["mailbox_seq_errors"] += 1
            return abi.VGSP_KV_ERR_BAD_SEQ

        if rec.record_type == abi.VGSP_KV_REC_BIND:
            rc = self.bind_vas(
                mdev_key,
                h_client,
                h_vaspace,
                pdb_pa,
                rec.tenant_id,
                rec.worker_id,
                rec.generation,
                1,
            )
            if rc != abi.VGSP_KV_OK:
                return rc
            self.bindings[key].last_seq = rec.seq
            self.stats["mailbox_records_ok"] += 1
            return abi.VGSP_KV_OK
        if rec.record_type == abi.VGSP_KV_REC_TAG_RANGE:
            if b is None or b.tenant_id != rec.tenant_id:
                self.stats["undeclared_rejects"] += 1
                return abi.VGSP_KV_ERR_UNDECLARED
            if b.generation != rec.generation:
                self.stats["stale_gen_rejects"] += 1
                return abi.VGSP_KV_ERR_STALE_GEN
            if (
                not rec.size
                or rec.gpu_va & (PAGE_SIZE - 1)
                or rec.size & (PAGE_SIZE - 1)
                or not rec.access
            ):
                return abi.VGSP_KV_ERR_INVAL
            if len(self.ranges) >= MAX_RANGES:
                return abi.VGSP_KV_ERR_CAPACITY
            self.ranges.append(
                RangeTag(
                    mdev_key=mdev_key,
                    h_client=h_client,
                    tenant_id=rec.tenant_id,
                    worker_id=rec.worker_id,
                    generation=rec.generation,
                    gpu_va=rec.gpu_va,
                    size=rec.size,
                    access=rec.access,
                    flags=rec.flags,
                    tag_cookie=rec.tag_cookie,
                )
            )
            self.stats["active_ranges"] += 1
            b.last_seq = rec.seq
            self.stats["mailbox_records_ok"] += 1
            return abi.VGSP_KV_OK
        if rec.record_type == abi.VGSP_KV_REC_UNTAG_RANGE:
            if b is None or b.tenant_id != rec.tenant_id:
                self.stats["undeclared_rejects"] += 1
                return abi.VGSP_KV_ERR_UNDECLARED
            new_ranges = []
            for r in self.ranges:
                if (
                    r.mdev_key == mdev_key
                    and r.h_client == h_client
                    and r.tenant_id == rec.tenant_id
                    and r.gpu_va == rec.gpu_va
                    and r.size == rec.size
                ):
                    self.stats["active_ranges"] = max(
                        0, self.stats["active_ranges"] - 1
                    )
                    continue
                new_ranges.append(r)
            self.ranges = new_ranges
            b.last_seq = rec.seq
            self.stats["mailbox_records_ok"] += 1
            return abi.VGSP_KV_OK
        if rec.record_type == abi.VGSP_KV_REC_QUARANTINE:
            if b is None:
                self.stats["undeclared_rejects"] += 1
                return abi.VGSP_KV_ERR_UNDECLARED
            b.state = abi.VGSP_KV_STATE_QUARANTINED
            b.last_seq = rec.seq
            for p in self.pages.values():
                if (
                    p.mdev_key == mdev_key
                    and p.tenant_id == b.tenant_id
                    and p.state != abi.VGSP_KV_STATE_QUARANTINED
                ):
                    p.state = abi.VGSP_KV_STATE_QUARANTINED
                    self.stats["quarantined_pages"] += 1
            self.stats["barrier_incomplete_quarantines"] += 1
            self.stats["mailbox_records_ok"] += 1
            return abi.VGSP_KV_OK
        return abi.VGSP_KV_ERR_INVAL

    def retire_begin(self, mdev_key: int, h_client: int, h_vaspace: int) -> int:
        b = self.bindings.get(self._bkey(mdev_key, h_client, h_vaspace))
        if b is None:
            self.stats["undeclared_rejects"] += 1
            return abi.VGSP_KV_ERR_UNDECLARED
        if b.state == abi.VGSP_KV_STATE_QUARANTINED:
            self.stats["quarantine_rejects"] += 1
            return abi.VGSP_KV_ERR_QUARANTINED
        b.state = abi.VGSP_KV_STATE_STOP_ADMISSION
        b.ranks_drained = 0
        b.inval_acked = False
        b.bar1_aliases_zapped = False
        b.scrubbed = False
        self.stats["retirements_started"] += 1
        return abi.VGSP_KV_OK

    def retire_ack_rank(self, mdev_key: int, h_client: int, h_vaspace: int) -> int:
        b = self.bindings.get(self._bkey(mdev_key, h_client, h_vaspace))
        if b is None:
            return abi.VGSP_KV_ERR_UNDECLARED
        if b.state not in (
            abi.VGSP_KV_STATE_STOP_ADMISSION,
            abi.VGSP_KV_STATE_DRAINING,
        ):
            return abi.VGSP_KV_ERR_INVAL
        b.state = abi.VGSP_KV_STATE_DRAINING
        b.ranks_drained += 1
        return abi.VGSP_KV_OK

    def retire_ack_inval(
        self,
        mdev_key: int,
        h_client: int,
        h_vaspace: int,
        gpu_tlb_inval: bool,
        bar1_aliases_zapped: bool,
    ) -> int:
        b = self.bindings.get(self._bkey(mdev_key, h_client, h_vaspace))
        if b is None:
            return abi.VGSP_KV_ERR_UNDECLARED
        b.inval_acked = bool(gpu_tlb_inval)
        b.bar1_aliases_zapped = bool(bar1_aliases_zapped)
        if gpu_tlb_inval and bar1_aliases_zapped:
            b.state = abi.VGSP_KV_STATE_UNMAPPED
        return abi.VGSP_KV_OK

    def retire_ack_scrub(self, mdev_key: int, h_client: int, h_vaspace: int) -> int:
        b = self.bindings.get(self._bkey(mdev_key, h_client, h_vaspace))
        if b is None:
            return abi.VGSP_KV_ERR_UNDECLARED
        if b.state != abi.VGSP_KV_STATE_UNMAPPED:
            return abi.VGSP_KV_ERR_INVAL
        b.scrubbed = True
        b.state = abi.VGSP_KV_STATE_SCRUBBED
        self.stats["scrubs_completed"] += 1
        return abi.VGSP_KV_OK

    def retire_finalize(self, mdev_key: int, h_client: int, h_vaspace: int) -> int:
        key = self._bkey(mdev_key, h_client, h_vaspace)
        b = self.bindings.get(key)
        if b is None:
            return abi.VGSP_KV_ERR_UNDECLARED
        complete = (
            b.ranks_drained >= b.ranks_expected
            and b.inval_acked
            and b.bar1_aliases_zapped
            and b.scrubbed
        )
        if not complete:
            b.state = abi.VGSP_KV_STATE_QUARANTINED
            for p in self.pages.values():
                if (
                    p.mdev_key == mdev_key
                    and p.tenant_id == b.tenant_id
                    and p.generation == b.generation
                    and p.state != abi.VGSP_KV_STATE_QUARANTINED
                ):
                    p.state = abi.VGSP_KV_STATE_QUARANTINED
                    self.stats["quarantined_pages"] += 1
            self.stats["barrier_incomplete_quarantines"] += 1
            return abi.VGSP_KV_ERR_QUARANTINED

        for pkey in list(self.pages):
            p = self.pages[pkey]
            if (
                p.mdev_key == mdev_key
                and p.tenant_id == b.tenant_id
                and p.generation == b.generation
                and p.state != abi.VGSP_KV_STATE_QUARANTINED
            ):
                del self.pages[pkey]
                self.stats["owned_pages"] = max(
                    0, self.stats["owned_pages"] - 1
                )
        kept_ranges = []
        for r in self.ranges:
            if (
                r.mdev_key == mdev_key
                and r.h_client == h_client
                and r.tenant_id == b.tenant_id
                and r.generation == b.generation
            ):
                self.stats["active_ranges"] = max(
                    0, self.stats["active_ranges"] - 1
                )
                continue
            kept_ranges.append(r)
        self.ranges = kept_ranges
        for ckey in list(self.channels):
            c = self.channels[ckey]
            if (
                c.mdev_key == mdev_key
                and c.h_client == h_client
                and c.h_vaspace == h_vaspace
                and c.tenant_id == b.tenant_id
                and c.generation == b.generation
            ):
                del self.channels[ckey]
        del self.bindings[key]
        self.stats["active_bindings"] = len(self.bindings)
        self.stats["retirements_completed"] += 1
        self._recompute_roots()
        return abi.VGSP_KV_OK

    def purge_mdev(self, mdev_key: int) -> None:
        for key in list(self.bindings):
            b = self.bindings[key]
            if b.mdev_key == mdev_key:
                del self.bindings[key]
        for ckey in list(self.channels):
            if self.channels[ckey].mdev_key == mdev_key:
                del self.channels[ckey]
        kept = []
        for r in self.ranges:
            if r.mdev_key == mdev_key:
                self.stats["active_ranges"] = max(
                    0, self.stats["active_ranges"] - 1
                )
            else:
                kept.append(r)
        self.ranges = kept
        for pkey in list(self.pages):
            p = self.pages[pkey]
            if p.mdev_key == mdev_key:
                if p.state == abi.VGSP_KV_STATE_QUARANTINED:
                    self.stats["quarantined_pages"] = max(
                        0, self.stats["quarantined_pages"] - 1
                    )
                del self.pages[pkey]
                self.stats["owned_pages"] = max(
                    0, self.stats["owned_pages"] - 1
                )
        self.stats["active_bindings"] = len(self.bindings)
        self._recompute_roots()

    def snapshot(self) -> Dict[str, int]:
        snap = {k: int(self.stats[k]) for k in STAT_KEYS}
        snap["active_bindings"] = len(self.bindings)
        snap["active_ranges"] = len(self.ranges)
        snap["owned_pages"] = len(self.pages)
        snap["quarantined_pages"] = sum(
            1
            for p in self.pages.values()
            if p.state == abi.VGSP_KV_STATE_QUARANTINED
        )
        self._recompute_roots()
        snap["distinct_pdb_roots"] = int(self.stats["distinct_pdb_roots"])
        return snap

    def assert_post_teardown_clean(self) -> None:
        snap = self.snapshot()
        for key in (
            "active_bindings",
            "active_ranges",
            "owned_pages",
            "quarantined_pages",
            "distinct_pdb_roots",
        ):
            if snap[key] != 0:
                raise AssertionError(f"{key}={snap[key]} after teardown")
