"""Tenant-local CUDA VMM PagedAttention KV allocator geometry."""

from __future__ import annotations

import dataclasses
from typing import Dict, Set

VMM_GRANULARITY_MIN_DEFAULT = 2 * 1024 * 1024
VA_REGION_BASE = 0x200000000000
TENANT_VA_STRIDE = 0x1000000000  # 64 GiB per tenant
PAGE_SIZE = 4096


def tenant_va_base(tenant_id: int) -> int:
    """Deterministic tenant VA subtree base (64 GiB stride, 32 TiB region)."""
    if tenant_id <= 0:
        raise ValueError("tenant_id must be positive")
    return VA_REGION_BASE + ((tenant_id & 0x3FF) * TENANT_VA_STRIDE)


@dataclasses.dataclass(frozen=True)
class KVGeometry:
    """KV block geometry and owner-exclusive hardware page packing."""

    num_blocks: int
    block_size: int = 64
    head_dim: int = 64
    granularity: int = VMM_GRANULARITY_MIN_DEFAULT
    layers: int = 1
    rank: int = 0

    def __post_init__(self) -> None:
        if min(
            self.num_blocks, self.block_size, self.head_dim, self.layers
        ) <= 0:
            raise ValueError("geometry fields must be positive")
        if self.granularity < PAGE_SIZE or self.granularity & (PAGE_SIZE - 1):
            raise ValueError("granularity must be page aligned")
        if self.block_bytes % PAGE_SIZE != 0:
            raise ValueError("block_bytes must be 4 KiB aligned")
        if self.granularity % self.block_bytes != 0:
            raise ValueError(
                "granularity must be a multiple of block_bytes so a hardware "
                "page is never split across tenants"
            )

    @property
    def block_bytes(self) -> int:
        """Bytes per KV block (K+V) for one layer on one rank."""
        return self.block_size * self.head_dim * 4 * 2

    @property
    def blocks_per_page(self) -> int:
        return self.granularity // self.block_bytes

    @property
    def total_slots(self) -> int:
        return self.num_blocks * self.layers

    @property
    def total_kv_bytes(self) -> int:
        return self.total_slots * self.block_bytes

    @property
    def pages_required(self) -> int:
        return (
            self.total_kv_bytes + self.granularity - 1
        ) // self.granularity

    @property
    def pool_bytes(self) -> int:
        return self.pages_required * self.granularity

    @property
    def padding_bytes(self) -> int:
        return self.pool_bytes - self.total_kv_bytes

    def layout(self) -> Dict[str, int]:
        return {
            "num_blocks": self.num_blocks,
            "layers": self.layers,
            "rank": self.rank,
            "block_size": self.block_size,
            "head_dim": self.head_dim,
            "block_bytes": self.block_bytes,
            "granularity": self.granularity,
            "blocks_per_page": self.blocks_per_page,
            "kv_bytes": self.total_kv_bytes,
            "pool_bytes": self.pool_bytes,
            "padding_bytes": self.padding_bytes,
        }


class TenantKVAllocator:
    """Per-tenant block allocator packed into owner-exclusive VMM pages."""

    def __init__(
        self,
        tenant_id: int,
        worker_id: int,
        generation: int,
        geometry: KVGeometry,
    ) -> None:
        if not tenant_id or not generation:
            raise ValueError("tenant_id and generation must be positive")
        self.tenant_id = tenant_id
        self.worker_id = worker_id
        self.generation = generation
        self.geometry = geometry
        self.base_va = tenant_va_base(tenant_id)
        self._free = list(range(geometry.num_blocks))
        self._allocated: Dict[int, int] = {}  # block_id -> layer
        self._ever_used: Set[int] = set()
        self._pages: Set[int] = set(range(geometry.pages_required))
        self.reused_blocks = 0

    def page_of_block(self, block_id: int, layer: int = 0) -> int:
        if layer < 0 or layer >= self.geometry.layers:
            raise ValueError("bad layer")
        slot = layer * self.geometry.num_blocks + block_id
        return slot // self.geometry.blocks_per_page

    def offset_of_block(self, block_id: int, layer: int = 0) -> int:
        slot = layer * self.geometry.num_blocks + block_id
        return (slot % self.geometry.blocks_per_page) * self.geometry.block_bytes

    def va_of_block(self, block_id: int, layer: int = 0) -> int:
        return self.base_va + self.offset_of_block(block_id, layer)

    def allocate(self) -> int:
        if not self._free:
            raise MemoryError("tenant KV block pool exhausted")
        block_id = self._free.pop(0)
        if block_id in self._ever_used:
            self.reused_blocks += 1
        else:
            self._ever_used.add(block_id)
        self._allocated[block_id] = 0
        return block_id

    def free(self, block_id: int) -> None:
        if block_id not in self._allocated:
            raise KeyError("block not allocated")
        del self._allocated[block_id]
        self._free.append(block_id)

    def recycle(self) -> int:
        """Evict/free all blocks and re-allocate a block ID for immediate reuse."""
        ids = sorted(self._allocated)
        for bid in ids:
            self.free(bid)
        self._free.sort()
        return self.allocate()

    @property
    def allocated_blocks(self) -> Set[int]:
        return set(self._allocated)

    @property
    def owned_pages(self) -> Set[int]:
        return set(self._pages)

    def va_ranges_disjoint(self, other: "TenantKVAllocator") -> bool:
        """True when the two tenants' deterministic VA subtrees do not overlap."""
        return (
            self.base_va + self.geometry.pool_bytes <= other.base_va
            or other.base_va + other.geometry.pool_bytes <= self.base_va
        )

    def assert_owner_exclusive(self, other: "TenantKVAllocator") -> None:
        if self.tenant_id == other.tenant_id:
            raise AssertionError("shared tenant ID")
        if not self.va_ranges_disjoint(other):
            raise AssertionError("overlapping tenant VA pools")
        if self.geometry.granularity != other.geometry.granularity:
            raise AssertionError("mixed VMM granularity")
