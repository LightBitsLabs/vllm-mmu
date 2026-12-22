# SPDX-License-Identifier: Apache-2.0
"""Open KV Cache: proposed GPU-domain TLV. Only the provider grants a lease."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import secrets
import struct
from zlib import crc32

from . import device

PROBE, PREPARE, COMMIT, AUDIT, STOP, ABORT = range(6)
IDLE, PREPARED, ACTIVE, DRAINING, QUARANTINED = range(5)
_STATE = (IDLE, PREPARED, ACTIVE, ACTIVE, DRAINING, QUARANTINED)
_HEADER = struct.Struct("<4sIQQIHHQ")
_RESULT = struct.Struct("<4siQQIIHHHHII")
_DOMAIN = 0xF601
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Session:
    """Effective handles assigned by the trusted service, never by a request."""

    tenant_id: int
    agent_session_id: int
    logical_namespace: int
    epoch: int
    generation: int

    def __post_init__(self):
        if any(type(x) is not int or not 0 < x < 2**64 for x in vars(self).values()):
            raise ValueError("session handles, epoch and generation must be positive u64s")

    def tlv(self, spans, *, rank=0, ranks=1, pid=None, metadata=b"") -> bytes:
        """Encode one private domain; carry unrelated metadata byte-for-byte."""
        pid = os.getpid() if pid is None else pid
        if (any(type(x) is not int for x in (pid, rank, ranks)) or
                not 0 < pid < 2**32 or not 0 <= rank < ranks <= 64):
            raise ValueError("invalid worker or rank")
        value = bytearray(struct.pack("<IQQQQQHHI", pid, self.tenant_id, self.agent_session_id,
                                      self.logical_namespace, self.epoch, self.generation, rank, ranks, 0))
        previous = total = 0
        for va, size in spans:
            if (type(va) is not int or type(size) is not int or va <= 0 or size <= 0 or
                    (va | size) & 4095 or va < previous or va + size > 1 << 53):
                raise ValueError("expected ordered non-overlapping page-aligned GPU spans")
            previous = va + size
            total += size
            value.extend(struct.pack("<QQ", va, size))
            if len(value) > 468 or total > 16 << 30:
                raise ValueError("GPU domain exceeds v1 capacity")
        if not total or not isinstance(metadata, bytes) or len(value) + len(metadata) > 468:
            raise ValueError("missing cache or invalid metadata size")
        i = 0
        while i < len(metadata):
            if len(metadata) - i < 4:
                raise ValueError("truncated TLV")
            tag, length = struct.unpack_from("<HH", metadata, i)
            i += 4 + length
            if tag in (0, _DOMAIN) or i > len(metadata):
                raise ValueError("invalid or duplicate GPU TLV")
        return struct.pack("<HH", _DOMAIN, len(value)) + bytes(value) + metadata


def _packet(op, tlv, seq, lease, mask, nonce):
    data = _HEADER.pack(b"OKV1", 0, nonce, lease, seq, op, len(tlv), mask) + tlv.ljust(472, b"\0")
    return data[:4] + struct.pack("<I", crc32(data)) + data[8:]


@dataclass(frozen=True)
class Receipt:
    transport: int
    state: int
    lease: int
    pages: int
    compute: int
    copy: int
    submissions: int


def _exchange(port, op, tlv=b"", seq=0, mask=0, pages=0, last=None):
    nonce = secrets.randbits(64) or 1
    request = _packet(op, tlv, seq, last.lease if last else 0, mask, nonce)
    raw = port.exchange(request)
    if len(raw) != _RESULT.size:
        raise RuntimeError("incomplete vGSP receipt")
    magic, rc, echo, lease, check, count, gr, ce, state, route, submits, crc = _RESULT.unpack(raw)
    if (magic != b"OKVR" or crc != crc32(raw[:-4]) or echo != nonce or
            check != int.from_bytes(request[4:8], "little") or route != port.transport or
            route not in (device.HOST, device.GUEST)):
        raise RuntimeError("invalid or unrelated vGSP receipt")
    if rc:
        raise RuntimeError(f"vGSP refused command {op}: status {rc}")
    if state != _STATE[op] or count != pages:
        raise RuntimeError("wrong vGSP state or incomplete page coverage")
    if op == PROBE:
        if lease or gr or ce or submits:
            raise RuntimeError("probe returned an unexpected lease")
    elif not lease or not gr or not ce or (op in (PREPARE, COMMIT) and submits):
        raise RuntimeError("missing or inconsistent GPU evidence")
    if last and (lease != last.lease or route != last.transport or submits < last.submissions or
                 gr < last.compute or ce < last.copy):
        raise RuntimeError("vGSP lease or channel evidence changed")
    return Receipt(route, state, lease, count, gr, ce, submits)


def probe(pci=None):
    """Confirm the command path only. This never registers a cache."""
    port = device.open_device(pci)
    try:
        return _exchange(port, PROBE)
    finally:
        port.close()


class Binding:
    """One-shot worker registration. STOP cannot certify physical retirement."""

    def __init__(self, port, tlv, pages, ranks, agree):
        self._port, self._tlv, self._pages = port, tlv, pages
        self._pid, self._agree, self._ranks = os.getpid(), agree, ranks
        self._seq, self._closed = 0, False
        self.receipt: Receipt | None = None

    @property
    def admitted(self):
        return (not self._closed and self._pid == os.getpid() and
                self.receipt is not None and self.receipt.state == ACTIVE)

    def _send(self, op):
        if self._closed or os.getpid() != self._pid:
            raise RuntimeError("closed or inherited binding")
        self._seq += 1
        mask = (1 << self._ranks) - 1 if op in (COMMIT, STOP) else 0
        self.receipt = _exchange(self._port, op, self._tlv, self._seq, mask, self._pages, self.receipt)
        return self.receipt

    def audit(self):
        if not self.admitted:
            raise RuntimeError("no active vGSP binding")
        try:
            return self._send(AUDIT)
        except BaseException:
            self.abort()
            raise

    def _close(self):
        self._closed = True
        if self._port is not None:
            self._port.close()

    def abort(self):
        if self._closed:
            return
        try:
            if self.receipt and self._pid == os.getpid():
                self._send(ABORT)
        except (RuntimeError, OSError):
            _LOG.error("vGSP quarantine unconfirmed; reserve this domain for operator review")
        finally:
            self._close()

    def stop(self):
        if self._closed:
            return
        try:
            if self._port is not None:
                self.audit()
                self._agree("drained")
                self._send(STOP)
        except BaseException:
            self.abort()
            raise
        finally:
            if not self._closed:
                self._close()


def bind(session: Session, spans, *, policy="required", pci=None, metadata=b"",
         rank=0, ranks=1, agree=None) -> Binding:
    """Validate all local spans first. `agree` must fence the actual TP group."""
    if policy not in ("required", "optional"):
        raise ValueError("policy must be required or optional")
    spans = tuple(spans)
    tlv = session.tlv(spans, rank=rank, ranks=ranks, metadata=metadata)
    if ranks > 1 and not callable(agree):
        raise ValueError("a rank collective is required for TP")

    def fence(phase):
        if ranks == 1:
            return
        seen = tuple(agree(phase))
        if any(type(r) is not int for r in seen) or sorted(seen) != list(range(ranks)):
            raise RuntimeError(f"incomplete TP barrier: {phase}")

    try:
        port = device.open_device(pci)
    except device.ProviderAbsent:
        if policy != "optional":
            raise
        fence("absent")
        _LOG.warning("UNPROTECTED: optional Open KV Cache provider absent")
        return Binding(None, tlv, 0, ranks, fence)
    b = Binding(port, tlv, sum(n for _, n in spans) // 4096, ranks, fence)
    try:
        b._send(PREPARE)
        fence(f"prepared:{port.transport}")
        b._send(COMMIT)
        fence(f"committed:{port.transport}")
        return b
    except BaseException:
        b.abort()
        raise
