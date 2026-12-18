"""vllm-fort: tenant-exclusive PagedAttention KV cache for Open-IOV vGSP."""

from .abi import (
    VGSP_KV_ABI_VERSION,
    MailboxHeader,
    MailboxRecord,
    MailboxRing,
    parse_mailbox_bytes,
    parse_mailbox_file,
)
from .allocator import KVGeometry, TenantKVAllocator, tenant_va_base
from .lifecycle import LifecycleManager
from .router import Router, TenantSpec, DispatchBlocked
from . import vgsp_bridge

__all__ = [
    "VGSP_KV_ABI_VERSION",
    "MailboxHeader",
    "MailboxRecord",
    "MailboxRing",
    "parse_mailbox_bytes",
    "parse_mailbox_file",
    "KVGeometry",
    "TenantKVAllocator",
    "tenant_va_base",
    "LifecycleManager",
    "Router",
    "TenantSpec",
    "DispatchBlocked",
    "vgsp_bridge",
]
