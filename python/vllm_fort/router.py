"""Trusted per-tenant router: one process/address space per tenant/rank."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from . import abi, vgsp_bridge
from .allocator import KVGeometry
from .lifecycle import LifecycleManager


class DispatchBlocked(RuntimeError):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"dispatch blocked rc={code}: {message}")
        self.code = code
        self.message = message


@dataclasses.dataclass
class TenantSpec:
    tenant_id: int
    worker_id: int = 1
    generation: int = 1
    ranks: int = 1
    geometry: KVGeometry = dataclasses.field(
        default_factory=lambda: KVGeometry(num_blocks=32)
    )
    num_seqs: int = 4
    pdb_pa: int = 0
    h_client: int = 0
    h_vaspace: int = 0
    h_channel: int = 0

    def __post_init__(self) -> None:
        if not self.tenant_id or not self.generation:
            raise ValueError("tenant_id and generation must be positive")
        if not self.pdb_pa:
            # Synthetic distinct PDB root per tenant for control-plane tests.
            self.pdb_pa = 0x10000000 + (self.tenant_id << 20)
        if not self.h_client:
            self.h_client = 0x100 + self.tenant_id
        if not self.h_vaspace:
            self.h_vaspace = 0x200 + self.tenant_id
        if not self.h_channel:
            self.h_channel = 0x1000 + self.tenant_id


class Router:
    """Trusted control plane: binds identities, dispatches within one domain."""

    def __init__(
        self,
        *,
        worker_bin: Optional[str | Path] = None,
        artifact_dir: Optional[str | Path] = None,
        mdev_key: int = 1,
        lifecycle: Optional[LifecycleManager] = None,
        strict_vgsp: bool = False,
    ) -> None:
        self.worker_bin = Path(worker_bin or (vgsp_bridge.repo_root() / "build" / "vllm_kv_worker"))
        self.artifact_dir = Path(artifact_dir or (vgsp_bridge.repo_root() / "artifacts"))
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.mdev_key = mdev_key
        self.lifecycle = lifecycle or LifecycleManager()
        self.strict_vgsp = strict_vgsp
        self.specs: Dict[int, TenantSpec] = {}

    def register_tenant(self, spec: TenantSpec) -> None:
        if spec.tenant_id in self.specs:
            raise ValueError(f"tenant {spec.tenant_id} already registered")
        rc = self.lifecycle.bind_vas(
            self.mdev_key,
            spec.h_client,
            spec.h_vaspace,
            spec.pdb_pa,
            spec.tenant_id,
            spec.worker_id,
            spec.generation,
            spec.ranks,
        )
        if rc != abi.VGSP_KV_OK:
            raise DispatchBlocked(rc, "bind_vas failed")
        rc = self.lifecycle.bind_channel(
            self.mdev_key,
            spec.h_client,
            spec.h_channel,
            spec.h_vaspace,
            spec.tenant_id,
            spec.worker_id,
            spec.generation,
        )
        if rc != abi.VGSP_KV_OK:
            raise DispatchBlocked(rc, "bind_channel failed")
        self.specs[spec.tenant_id] = spec

    def dispatch(
        self, tenant_id: int, generation: Optional[int] = None, rank: int = 0
    ) -> TenantSpec:
        del rank
        spec = self.specs.get(tenant_id)
        if spec is None:
            self.lifecycle.stats["undeclared_rejects"] += 1
            raise DispatchBlocked(
                abi.VGSP_KV_ERR_UNDECLARED, f"tenant {tenant_id} undeclared"
            )
        gen = spec.generation if generation is None else generation
        rc = self.lifecycle.check_dispatch(
            self.mdev_key,
            spec.h_client,
            spec.h_channel,
            spec.h_vaspace,
            spec.pdb_pa,
            gen,
        )
        if rc != abi.VGSP_KV_OK:
            raise DispatchBlocked(rc, f"tenant {tenant_id} generation {gen}")
        return spec

    def _new_path(self, stem: str) -> Path:
        return self.artifact_dir / f"{stem}-{uuid.uuid4().hex[:12]}.json"

    def _decode_args(
        self, spec: TenantSpec, iters: int, *, mailbox: Optional[Path], va_base: Optional[int]
    ) -> List[str]:
        g = spec.geometry
        args = [
            "--mode", "decode",
            "--tenant-id", str(spec.tenant_id),
            "--worker-id", str(spec.worker_id),
            "--generation", str(spec.generation),
            "--num-blocks", str(g.num_blocks),
            "--block-size", str(g.block_size),
            "--head-dim", str(g.head_dim),
            "--seq-len", str(g.block_size * 2),
            "--num-seqs", str(spec.num_seqs),
            "--iters", str(iters),
        ]
        if mailbox is not None:
            args += ["--mailbox", str(mailbox)]
        if va_base:
            args += ["--va-base", str(va_base)]
        return args

    def _run(self, args: List[str], json_path: Path, timeout: float = 120.0) -> Dict[str, Any]:
        cmd = [str(self.worker_bin)] + args + ["--json", str(json_path)]
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"worker failed rc={proc.returncode}: {proc.stderr.strip()} {proc.stdout.strip()}"
            )
        if not json_path.exists():
            raise RuntimeError("worker produced no JSON")
        return json.loads(json_path.read_text())

    def run_decode(
        self,
        tenant_id: int,
        *,
        iters: int = 100,
        va_base: Optional[int] = None,
        write_mailbox: bool = False,
    ) -> Dict[str, Any]:
        spec = self.dispatch(tenant_id)
        jp = self._new_path(f"decode-t{tenant_id}")
        mailbox = (
            self.artifact_dir / f"mailbox-t{tenant_id}-{uuid.uuid4().hex[:8]}.bin"
            if write_mailbox
            else None
        )
        result = self._run(self._decode_args(spec, iters, mailbox=mailbox, va_base=va_base), jp)
        if not result.get("verify_ok"):
            raise RuntimeError(f"decode verify_ok false for tenant {tenant_id}")
        if mailbox is not None:
            hdr, recs = abi.parse_mailbox_file(mailbox)
            if not recs or recs[0].tenant_id != spec.tenant_id:
                raise RuntimeError("mailbox tenant mismatch")
            result["mailbox_path"] = str(mailbox)
        return result

    def run_isolated_cohort(self, tenant_ids: Iterable[int], *, iters: int = 100) -> Dict[int, Dict[str, Any]]:
        ids = list(tenant_ids)
        specs = {tid: self.dispatch(tid) for tid in ids}
        procs = []
        for tid in ids:
            spec = specs[tid]
            jp = self._new_path(f"cohort-t{tid}")
            mailbox = self.artifact_dir / f"mailbox-cohort-t{tid}-{uuid.uuid4().hex[:8]}.bin"
            args = self._decode_args(spec, iters, mailbox=mailbox, va_base=None)
            proc = subprocess.Popen(
                [str(self.worker_bin)] + args + ["--json", str(jp)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            procs.append((tid, proc, jp, mailbox))
        results: Dict[int, Dict[str, Any]] = {}
        for tid, proc, jp, mailbox in procs:
            out, err = proc.communicate(timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(f"tenant {tid} worker failed: {err} {out}")
            res = json.loads(jp.read_text())
            if not res.get("verify_ok"):
                raise RuntimeError(f"tenant {tid} verify_ok false")
            res["mailbox_path"] = str(mailbox)
            results[tid] = res
        return results

    def run_shared_decode(
        self, tenant_a: int, tenant_b: int, *, iters: int = 100
    ) -> Dict[str, Any]:
        for tid in (tenant_a, tenant_b):
            self.dispatch(tid)
        jp = self._new_path("shared-decode")
        args = [
            "--mode", "shared-decode",
            "--tenant-id", str(tenant_a),
            "--other-tenant-id", str(tenant_b),
            "--iters", str(iters),
        ]
        return self._run(args, jp)

    def attack(
        self, tenant_id: int, foreign_va: int, *, write: bool = False, probe_n: int = 256
    ) -> Dict[str, Any]:
        self.dispatch(tenant_id)
        jp = self._new_path(f"attack-t{tenant_id}")
        args = [
            "--mode", "attack-write" if write else "attack-read",
            "--tenant-id", str(tenant_id),
            "--foreign-va", hex(foreign_va),
            "--probe-n", str(probe_n),
        ]
        return self._run(args, jp)

    def scrub_retire(self, tenant_id: int, marker: int) -> Dict[str, Any]:
        self.dispatch(tenant_id)
        jp = self._new_path(f"scrub-retire-t{tenant_id}")
        args = [
            "--mode", "scrub-retire",
            "--tenant-id", str(tenant_id),
            "--marker", hex(marker),
        ]
        return self._run(args, jp)

    def scrub_scan(self, tenant_id: int, va_base: int, marker: int) -> Dict[str, Any]:
        jp = self._new_path(f"scrub-scan-t{tenant_id}")
        args = [
            "--mode", "scrub-scan",
            "--tenant-id", str(tenant_id),
            "--va-base", hex(va_base),
            "--marker", hex(marker),
        ]
        return self._run(args, jp)

    def retire_tenant(
        self,
        tenant_id: int,
        *,
        ranks_acked: Optional[int] = None,
        gpu_tlb_inval: bool = True,
        bar1_aliases_zapped: bool = True,
        scrubbed: bool = True,
    ) -> int:
        spec = self.specs.get(tenant_id)
        if spec is None:
            self.lifecycle.stats["undeclared_rejects"] += 1
            return abi.VGSP_KV_ERR_UNDECLARED
        key = (self.mdev_key, spec.h_client, spec.h_vaspace)
        rc = self.lifecycle.retire_begin(*key)
        if rc != abi.VGSP_KV_OK:
            return rc
        n = spec.ranks if ranks_acked is None else ranks_acked
        for _ in range(n):
            self.lifecycle.retire_ack_rank(*key)
        self.lifecycle.retire_ack_inval(*key, gpu_tlb_inval, bar1_aliases_zapped)
        if gpu_tlb_inval and bar1_aliases_zapped:
            self.lifecycle.retire_ack_scrub(*key)
        rc = self.lifecycle.retire_finalize(*key)
        if rc == abi.VGSP_KV_OK:
            self.specs.pop(tenant_id, None)
        return rc

    def quarantine_via_mailbox(self, tenant_id: int, seq: Optional[int] = None) -> int:
        spec = self.dispatch(tenant_id)
        b = self.lifecycle.bindings[(self.mdev_key, spec.h_client, spec.h_vaspace)]
        s = seq if seq is not None else max(1, b.last_seq + 1)
        rec = abi.make_record(
            abi.VGSP_KV_REC_QUARANTINE,
            seq=s,
            tenant_id=spec.tenant_id,
            worker_id=spec.worker_id,
            generation=spec.generation,
        )
        return self.lifecycle.ingest_mailbox_record(
            self.mdev_key, spec.h_client, spec.h_vaspace, spec.pdb_pa, rec
        )

    def snapshot(self) -> Dict[str, int]:
        return self.lifecycle.snapshot()

    def teardown(self) -> None:
        self.lifecycle.purge_mdev(self.mdev_key)
        self.specs.clear()
