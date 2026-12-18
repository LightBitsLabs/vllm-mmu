"""ABI v1 wire codec for the vllm-fort <-> vGSP interface contract."""

from __future__ import annotations

import dataclasses
import struct
import zlib
from pathlib import Path
from typing import Iterable, List, Tuple

VGSP_KV_ABI_VERSION = 1

VGSP_KV_MAILBOX_HDR_MAGIC = 0x4F495648
VGSP_KV_MAILBOX_REC_MAGIC = 0x4F495631

VGSP_KV_REC_BIND = 1
VGSP_KV_REC_TAG_RANGE = 2
VGSP_KV_REC_UNTAG_RANGE = 3
VGSP_KV_REC_SHARE = 4
VGSP_KV_REC_RETIRE = 5
VGSP_KV_REC_QUARANTINE = 6

VGSP_KV_ACCESS_READ = 1 << 0
VGSP_KV_ACCESS_WRITE = 1 << 1

VGSP_KV_FLAG_SHARED = 1 << 0
VGSP_KV_FLAG_EVICTABLE = 1 << 1
VGSP_KV_FLAG_PINNED = 1 << 2
VGSP_KV_FLAG_KV_BLOCK = 1 << 3
VGSP_KV_FLAG_BLOCK_TABLE = 1 << 4
VGSP_KV_FLAG_SCRUBBED = 1 << 5
VGSP_KV_FLAG_BARRIER_OK = 1 << 6
VGSP_KV_FLAG_INVAL_OK = 1 << 7

VGSP_KV_CTRL_TENANT_BIND = 0x90F10120
VGSP_KV_CTRL_TENANT_TAG_RANGE = 0x90F10121
VGSP_KV_CTRL_TENANT_UNTAG_RANGE = 0x90F10122
VGSP_KV_CTRL_TENANT_SHARE = 0x90F10123
VGSP_KV_CTRL_AGENT_CHANNEL_BIND = 0x90F10124
VGSP_KV_CTRL_TAG_QUERY = 0x90F10125

VGSP_KV_GMMU_FMT_VER2 = 2
VGSP_KV_GMMU_FMT_VER3 = 3

VGSP_KV_AP_VIDMEM = 0
VGSP_KV_AP_PEER = 1
VGSP_KV_AP_SYS_COH = 2
VGSP_KV_AP_SYS_NCOH = 3

VGSP_KV_STATE_FREE = 0
VGSP_KV_STATE_ACTIVE = 1
VGSP_KV_STATE_STOP_ADMISSION = 2
VGSP_KV_STATE_DRAINING = 3
VGSP_KV_STATE_UNMAPPED = 4
VGSP_KV_STATE_SCRUBBED = 5
VGSP_KV_STATE_QUARANTINED = 6

VGSP_KV_OK = 0
VGSP_KV_ERR_INVAL = -22
VGSP_KV_ERR_UNDECLARED = -13
VGSP_KV_ERR_STALE_GEN = -116
VGSP_KV_ERR_ROOT_COLLISION = -17
VGSP_KV_ERR_CROSS_TENANT_PA = -1
VGSP_KV_ERR_QUARANTINED = -16
VGSP_KV_ERR_SHARE_DISABLED = -95
VGSP_KV_ERR_BAD_CRC = -74
VGSP_KV_ERR_BAD_SEQ = -71
VGSP_KV_ERR_CAPACITY = -28

HEADER_SIZE = 64
RECORD_SIZE = 80
HEADER_STRUCT = struct.Struct("<IIIIQQQQQII")
RECORD_STRUCT = struct.Struct("<IIQQQQQQIIQII")
assert HEADER_STRUCT.size == HEADER_SIZE
assert RECORD_STRUCT.size == RECORD_SIZE


def crc32_ieee(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


@dataclasses.dataclass
class MailboxHeader:
    magic: int = VGSP_KV_MAILBOX_HDR_MAGIC
    abi_version: int = VGSP_KV_ABI_VERSION
    ring_capacity: int = 64
    record_size: int = RECORD_SIZE
    producer_seq: int = 0
    consumer_seq: int = 0
    tenant_id: int = 0
    worker_id: int = 0
    generation: int = 0
    flags: int = 0
    crc32: int = 0

    def _fields(self, crc: int) -> tuple:
        return (
            self.magic,
            self.abi_version,
            self.ring_capacity,
            self.record_size,
            self.producer_seq,
            self.consumer_seq,
            self.tenant_id,
            self.worker_id,
            self.generation,
            self.flags,
            crc,
        )

    def computed_crc(self) -> int:
        return crc32_ieee(HEADER_STRUCT.pack(*self._fields(0)))

    def pack(self) -> bytes:
        self.magic = VGSP_KV_MAILBOX_HDR_MAGIC
        self.abi_version = VGSP_KV_ABI_VERSION
        self.record_size = RECORD_SIZE
        self.crc32 = self.computed_crc()
        return HEADER_STRUCT.pack(*self._fields(self.crc32))

    @classmethod
    def unpack(cls, data: bytes) -> "MailboxHeader":
        if len(data) < HEADER_SIZE:
            raise ValueError("short header")
        vals = HEADER_STRUCT.unpack(data[:HEADER_SIZE])
        hdr = cls(*vals)
        if hdr.magic != VGSP_KV_MAILBOX_HDR_MAGIC:
            raise ValueError("bad header magic")
        if hdr.abi_version != VGSP_KV_ABI_VERSION:
            raise ValueError("bad header abi_version")
        if hdr.computed_crc() != hdr.crc32:
            raise ValueError("bad header crc32")
        return hdr


@dataclasses.dataclass
class MailboxRecord:
    magic: int = VGSP_KV_MAILBOX_REC_MAGIC
    record_type: int = 0
    seq: int = 0
    tenant_id: int = 0
    worker_id: int = 0
    generation: int = 0
    gpu_va: int = 0
    size: int = 0
    access: int = 0
    flags: int = 0
    tag_cookie: int = 0
    abi_version: int = VGSP_KV_ABI_VERSION
    crc32: int = 0

    def _fields(self, crc: int) -> tuple:
        return (
            self.magic,
            self.record_type,
            self.seq,
            self.tenant_id,
            self.worker_id,
            self.generation,
            self.gpu_va,
            self.size,
            self.access,
            self.flags,
            self.tag_cookie,
            self.abi_version,
            crc,
        )

    def computed_crc(self) -> int:
        return crc32_ieee(RECORD_STRUCT.pack(*self._fields(0)))

    def pack(self) -> bytes:
        self.magic = VGSP_KV_MAILBOX_REC_MAGIC
        self.abi_version = VGSP_KV_ABI_VERSION
        self.crc32 = self.computed_crc()
        return RECORD_STRUCT.pack(*self._fields(self.crc32))

    @classmethod
    def unpack(cls, data: bytes, verify: bool = True) -> "MailboxRecord":
        if len(data) < RECORD_SIZE:
            raise ValueError("short record")
        vals = RECORD_STRUCT.unpack(data[:RECORD_SIZE])
        rec = cls(*vals)
        if verify:
            if rec.magic != VGSP_KV_MAILBOX_REC_MAGIC:
                raise ValueError("bad record magic")
            if rec.abi_version != VGSP_KV_ABI_VERSION:
                raise ValueError("bad record abi_version")
            if rec.computed_crc() != rec.crc32:
                raise ValueError("bad record crc32")
        return rec

    def validate(self) -> int:
        if self.magic != VGSP_KV_MAILBOX_REC_MAGIC:
            return VGSP_KV_ERR_INVAL
        if self.abi_version != VGSP_KV_ABI_VERSION:
            return VGSP_KV_ERR_INVAL
        if self.computed_crc() != self.crc32:
            return VGSP_KV_ERR_BAD_CRC
        if not self.seq or not self.tenant_id or not self.generation:
            return VGSP_KV_ERR_INVAL
        if self.record_type == VGSP_KV_REC_SHARE or (
            self.flags & VGSP_KV_FLAG_SHARED
        ):
            return VGSP_KV_ERR_SHARE_DISABLED
        return VGSP_KV_OK


def make_record(
    record_type: int,
    *,
    seq: int,
    tenant_id: int,
    worker_id: int,
    generation: int,
    gpu_va: int = 0,
    size: int = 0,
    access: int = 0,
    flags: int = 0,
    tag_cookie: int = 0,
) -> MailboxRecord:
    rec = MailboxRecord(
        record_type=record_type,
        seq=seq,
        tenant_id=tenant_id,
        worker_id=worker_id,
        generation=generation,
        gpu_va=gpu_va,
        size=size,
        access=access,
        flags=flags,
        tag_cookie=tag_cookie,
    )
    rec.pack()
    return rec


@dataclasses.dataclass
class MailboxRing:
    tenant_id: int
    worker_id: int
    generation: int
    ring_capacity: int = 64
    records: List[MailboxRecord] = dataclasses.field(default_factory=list)
    seq: int = 0

    def append(self, record_type: int, **kwargs) -> MailboxRecord:
        self.seq += 1
        rec = make_record(
            record_type,
            seq=self.seq,
            tenant_id=kwargs.get("tenant_id", self.tenant_id),
            worker_id=kwargs.get("worker_id", self.worker_id),
            generation=kwargs.get("generation", self.generation),
            gpu_va=kwargs.get("gpu_va", 0),
            size=kwargs.get("size", 0),
            access=kwargs.get("access", 0),
            flags=kwargs.get("flags", 0),
            tag_cookie=kwargs.get("tag_cookie", 0),
        )
        self.records.append(rec)
        return rec

    def to_bytes(self) -> bytes:
        hdr = MailboxHeader(
            ring_capacity=self.ring_capacity,
            producer_seq=self.seq,
            consumer_seq=0,
            tenant_id=self.tenant_id,
            worker_id=self.worker_id,
            generation=self.generation,
        )
        return hdr.pack() + b"".join(r.pack() for r in self.records)


def parse_mailbox_bytes(data: bytes) -> Tuple[MailboxHeader, List[MailboxRecord]]:
    hdr = MailboxHeader.unpack(data)
    body = data[HEADER_SIZE:]
    if len(body) % RECORD_SIZE != 0:
        raise ValueError("mailbox body is not a multiple of 80 bytes")
    recs = [
        MailboxRecord.unpack(body[i : i + RECORD_SIZE])
        for i in range(0, len(body), RECORD_SIZE)
    ]
    return hdr, recs


def parse_mailbox_file(path: str | Path) -> Tuple[MailboxHeader, List[MailboxRecord]]:
    return parse_mailbox_bytes(Path(path).read_bytes())


def make_ver2_vidmem_pte(pa: int, kind: int = 0x06) -> int:
    if pa & 0xFFF:
        raise ValueError("PA must be 4 KiB aligned")
    return 0x1 | ((pa >> 12) << 8) | ((kind & 0xFF) << 56)


def make_ver2_sysmem_pte(pa: int, kind: int = 0x06) -> int:
    if pa & 0xFFF:
        raise ValueError("PA must be 4 KiB aligned")
    return 0x1 | (VGSP_KV_AP_SYS_COH << 1) | ((pa >> 12) << 8) | (
        (kind & 0xFF) << 56
    )


def make_ver3_pte(
    pa: int, *, aperture: int = VGSP_KV_AP_SYS_COH, pcf: int = 0, kind: int = 0x06
) -> int:
    if pa & 0xFFF:
        raise ValueError("PA must be 4 KiB aligned")
    return (
        0x1
        | ((aperture & 0x3) << 1)
        | ((pcf & 0x1F) << 3)
        | ((kind & 0xF) << 8)
        | (pa & 0x000FFFFFFFFFF000)
    )
