"""Read-only bridge to the dual-gated vGSP kv-isolation enforcement surface."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

DEBUGFS_PATH = "/sys/kernel/debug/vgsp/kv-isolation"
MODULE_PARAM_PATH = "/sys/module/vgsp/parameters/vgsp_exp_kv_isolation"
ABI_VERSION = 1


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def local_header_path() -> Path:
    return repo_root() / "include" / "vllm_fort_vgsp_abi.h"


def open_iov_header_path(open_iov_root: Optional[str | Path] = None) -> Path:
    root = Path(open_iov_root) if open_iov_root else repo_root().parent / "open-iov"
    return root / "kernel" / "include" / "vgsp_kv_isolation_abi.h"


def parse_snapshot(text: str) -> Dict[str, int]:
    snap: Dict[str, int] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"bad snapshot line: {line!r}")
        k, v = line.split("=", 1)
        snap[k.strip()] = int(v.strip(), 0)
    return snap


def read_snapshot(path: str | Path = DEBUGFS_PATH) -> Optional[Dict[str, int]]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return None
    return parse_snapshot(text)


def read_module_param(path: str | Path = MODULE_PARAM_PATH) -> Optional[bool]:
    try:
        raw = Path(path).read_text(encoding="utf-8").strip().lower()
    except OSError:
        return None
    if raw in ("y", "1", "true", "on"):
        return True
    if raw in ("n", "0", "false", "off"):
        return False
    return None


def read_open_iov_abi_version(
    open_iov_root: Optional[str | Path] = None,
) -> Optional[int]:
    path = open_iov_header_path(open_iov_root)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r"#define\s+VGSP_KV_ABI_VERSION\s+(\d+)", text)
    return int(m.group(1)) if m else None


def verify_contract(
    open_iov_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    local = local_header_path()
    remote = open_iov_header_path(open_iov_root)
    local_bytes = local.read_bytes() if local.exists() else b""
    remote_bytes = remote.read_bytes() if remote.exists() else b""
    ok = bool(local_bytes) and local_bytes == remote_bytes
    return {
        "ok": ok,
        "local_header": str(local),
        "open_iov_header": str(remote),
        "local_sha256": hashlib.sha256(local_bytes).hexdigest() if local_bytes else None,
        "open_iov_sha256": hashlib.sha256(remote_bytes).hexdigest() if remote_bytes else None,
        "local_abi_version": ABI_VERSION,
        "open_iov_abi_version": read_open_iov_abi_version(open_iov_root),
    }


def post_teardown_clean(snap: Dict[str, int]) -> bool:
    return all(
        snap.get(k, 0) == 0
        for k in (
            "active_bindings",
            "active_ranges",
            "owned_pages",
            "quarantined_pages",
            "distinct_pdb_roots",
        )
    )


def vgsp_enabled(
    *, snapshot_path: str | Path = DEBUGFS_PATH,
    param_path: str | Path = MODULE_PARAM_PATH,
) -> bool:
    if not read_module_param(param_path):
        return False
    snap = read_snapshot(snapshot_path)
    return bool(
        snap
        and snap.get("abi_version") == ABI_VERSION
        and snap.get("enabled") == 1
    )


def effective_state(
    *, snapshot_path: str | Path = DEBUGFS_PATH,
    param_path: str | Path = MODULE_PARAM_PATH,
    open_iov_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    snap = read_snapshot(snapshot_path)
    param = read_module_param(param_path)
    contract = verify_contract(open_iov_root)
    return {
        "module_loaded": os.path.exists("/sys/module/vgsp"),
        "module_param": param,
        "snapshot_present": snap is not None,
        "snapshot": snap,
        "enabled": bool(
            param and snap and snap.get("abi_version") == ABI_VERSION
            and snap.get("enabled") == 1
        ),
        "contract": contract,
    }
