# vllm-fort ↔ vGSP Interface Contract (ABI v1)

> **Status: experimental research interface (Design A / M6), dual-gated.**
> This is **vllm-fort's side** of the versioned contract with Open-IOV
> `vgsp.ko`. The matching host-vEP description lives in
> `open-iov/docs/03-architecture/17-vllm-fort-interface-contract.md`.
>
> **Canonical C ABI header:** `include/vllm_fort_vgsp_abi.h`
> (byte-for-byte parity with `open-iov/kernel/include/vgsp_kv_isolation_abi.h`).

---

## 1. Purpose and Boundary

vllm-fort protects PagedAttention KV cache memory across tenants. Each tenant
gets one trusted routing decision, one worker process, and one independently
verified GPU address space (CUDA context + GMMU page-directory root) on every
rank. Batches never cross protection domains.

| Principal | Responsibility | Trust |
|---|---|---|
| vllm-fort router | Assigns `(tenant_id, worker_id, generation)`, binds workers/ranks, disables cross-tenant prefix cache/IPC/offload, blocks dispatch on missing/ambiguous binding | Trusted guest control plane |
| vllm-fort worker | Allocates owner-exclusive KV pools via stock CUDA VMM APIs (`cuMemCreate`/`cuMemMap`), publishes mailbox metadata, runs PagedAttention kernels | Cannot read/write another tenant's pages; block tables, streams and VA ranges are not isolation |
| Guest GPU driver | Stock `nvidia.ko`; unmodified in Design A | Trusted guest kernel |
| Host vGSP (`vgsp.ko`) | Independently enforces root uniqueness, disjoint physical page ownership, generation-scoped dispatch, ordered retirement and quarantine | Host enforcement plane |

**Contract rule:** mailbox records are metadata, never enforcement. vGSP
independently walks/decodes GMMU tables and verifies ownership against observed
`guest_pdb_pa` roots and physical page sets.

## 2. Dual-Gate Activation

| Gate | Mechanism | Default |
|---|---|---|
| Host compile-time | `make -C open-iov/kernel VGSP_EXP_KV_ISOLATION=1` (`CONFIG_VFIO_VGSP_EXP_KV_ISOLATION`) | `0` |
| Host runtime | `insmod vgsp.ko vgsp_exp_kv_isolation=1` | `false` |
| vllm-fort | `vgsp_bridge.vgsp_enabled()` verifies both gates + ABI version | off unless explicitly enabled |

vllm-fort may run in `unprotected-control` mode for comparison/benchmark only;
all isolation claims require `vgsp_exp_kv_isolation=1` and a verified vGSP
enforcement snapshot.

## 3. ABI v1 Wire Layout

All fields little-endian, 8-byte aligned, zero implicit padding. Both repos
assert structure sizes at compile time.

### 3.1 Constants

| Name | Value | Meaning |
|---|---|---|
| `VGSP_KV_ABI_VERSION` | `1` | Version |
| `VGSP_KV_MAILBOX_HDR_MAGIC` | `0x4f495648` (`'OIVH'`) | Header magic |
| `VGSP_KV_MAILBOX_REC_MAGIC` | `0x4f495631` (`'OIV1'`) | Record magic |
| CRC32 | reflected IEEE 802.3 (`0xedb88320`), field zeroed during computation | Integrity |
| `VGSP_KV_ACCESS_READ` | `0x1` | Read access |
| `VGSP_KV_ACCESS_WRITE` | `0x2` | Write access |
| `VGSP_KV_FLAG_KV_BLOCK` | `0x8` | KV block pool range |
| `VGSP_KV_FLAG_BLOCK_TABLE` | `0x10` | Block table range |
| `VGSP_KV_FLAG_SCRUBBED` | `0x20` | Scrub completion acknowledgement |
| `VGSP_KV_FLAG_BARRIER_OK` | `0x40` | Multi-rank barrier completion |
| `VGSP_KV_FLAG_INVAL_OK` | `0x80` | GPU TLB + BAR1 alias invalidation completion |

### 3.2 Record Types

| Constant | Value | Direction | Semantics |
|---|---|---|---|
| `VGSP_KV_REC_BIND` | `1` | vllm-fort → vGSP | Bind `(tenant_id, worker_id, generation)` to `(h_client, h_vaspace, pdb_pa)` |
| `VGSP_KV_REC_TAG_RANGE` | `2` | vllm-fort → vGSP | Declare owner-exclusive GPU VA pool range (`gpu_va`, `size`, `access`, `flags`, `tag_cookie`) |
| `VGSP_KV_REC_UNTAG_RANGE` | `3` | vllm-fort → vGSP | Remove range tag |
| `VGSP_KV_REC_SHARE` | `4` | reserved | Refused in v1 (`VGSP_KV_ERR_SHARE_DISABLED`) until M7 proves hardware RO enforcement; vllm-fort uses private copies for prefixes |
| `VGSP_KV_REC_RETIRE` | `5` | vllm-fort → vGSP | Request retirement transition |
| `VGSP_KV_REC_QUARANTINE` | `6` | vllm-fort → vGSP | Quarantine binding + owned pages on incomplete barrier/scrub |

### 3.3 Mailbox Header — `struct vgsp_kv_mailbox_header` (64 bytes)

| Offset | Type | Field | Contract |
|---|---|---|---|
| `0x00` | `u32` | `magic` | `0x4f495648` |
| `0x04` | `u32` | `abi_version` | `1` |
| `0x08` | `u32` | `ring_capacity` | Number of 80-byte slots (`>= 1`) |
| `0x0c` | `u32` | `record_size` | `80` |
| `0x10` | `u64` | `producer_seq` | Latest written record sequence |
| `0x18` | `u64` | `consumer_seq` | Latest vGSP-verified sequence |
| `0x20` | `u64` | `tenant_id` | Non-zero VM-scoped tenant ID |
| `0x28` | `u64` | `worker_id` | Worker/agent ID |
| `0x30` | `u64` | `generation` | Non-zero monotonic ownership generation |
| `0x38` | `u32` | `flags` | Reserved (`0` in v1) |
| `0x3c` | `u32` | `crc32` | IEEE 802.3 CRC32 with `crc32 = 0` |

### 3.4 Mailbox Record — `struct vgsp_kv_mailbox_record` (80 bytes)

| Offset | Type | Field | Contract |
|---|---|---|---|
| `0x00` | `u32` | `magic` | `0x4f495631` |
| `0x04` | `u32` | `record_type` | `1..6` |
| `0x08` | `u64` | `seq` | Strictly increasing (`> last_seq`, `!= 0`) |
| `0x10` | `u64` | `tenant_id` | Non-zero |
| `0x18` | `u64` | `worker_id` | Worker ID |
| `0x20` | `u64` | `generation` | Non-zero |
| `0x28` | `u64` | `gpu_va` | Page-aligned GPU VA (VMM-granularity aligned for KV pools) |
| `0x30` | `u64` | `size` | Page-aligned length (`> 0` for `TAG_RANGE`) |
| `0x38` | `u32` | `access` | `READ | WRITE` bitmask (non-zero for `TAG_RANGE`) |
| `0x3c` | `u32` | `flags` | `VGSP_KV_FLAG_*` |
| `0x40` | `u64` | `tag_cookie` | Opaque allocator cookie |
| `0x48` | `u32` | `abi_version` | `1` |
| `0x4c` | `u32` | `crc32` | IEEE 802.3 CRC32 with `crc32 = 0` |

### 3.5 Error Codes

| Name | Value | Meaning |
|---|---|---|
| `VGSP_KV_OK` | `0` | Allowed |
| `VGSP_KV_ERR_INVAL` | `-22` | Malformed record/range |
| `VGSP_KV_ERR_UNDECLARED` | `-13` | Undeclared owner/channel |
| `VGSP_KV_ERR_STALE_GEN` | `-116` | Stale generation / non-active state |
| `VGSP_KV_ERR_ROOT_COLLISION` | `-17` | Two tenants share one PDB root |
| `VGSP_KV_ERR_CROSS_TENANT_PA` | `-1` | PTE references foreign physical page |
| `VGSP_KV_ERR_QUARANTINED` | `-16` | Page/pool quarantined |
| `VGSP_KV_ERR_SHARE_DISABLED` | `-95` | Sharing refused until M7 |
| `VGSP_KV_ERR_BAD_CRC` | `-74` | CRC32 mismatch |
| `VGSP_KV_ERR_BAD_SEQ` | `-71` | Non-monotonic sequence |

### 3.6 GMMU PTE Formats

| Format | GPUs | Bit layout contract |
|---|---|---|
| `VGSP_KV_GMMU_FMT_VER2 (2)` | Turing / Ampere / Ada | valid `[0]`, aperture `[2:1]`, VOL `[3]`, encrypted `[4]`, privilege `[5]`, **read_only `[6]`**, atomic_disable `[7]`, PA in `[35:8]<<4` (vidmem) / `[39:8]<<4` (sysmem), kind `[63:56]` |
| `VGSP_KV_GMMU_FMT_VER3 (3)` | Blackwell / GB10 / GB202 | valid `[0]`, aperture `[2:1]`, **PCF `[7:3]`**, kind `[11:8]`, PA/IOVA `[51:12]` |

**Trap:** Turing VER2 bit 6 is `read_only`; GB10 VER3 bit 6 is part of PCF
`[7:3]`. Never use a portable bit-6 access policy. `ro_enforced_proven` stays
`0` until M7 proves hardware RO enforcement.

## 4. vllm-fort Behavior Required by the Contract

### 4.1 Tenant-Local VMM Allocator
- Query `cuMemGetAllocationGranularity(CU_MEM_ALLOC_GRANULARITY_MINIMUM)`.
- Never split a hardware VMM page across tenants: each tenant maps its own
  `cuMemCreate` handle(s) at a deterministic tenant VA base; KV blocks are
  packed inside owner-exclusive pages; report block bytes per layer/rank,
  mapping granularity, alignment, padding, and total bytes.
- Cross-tenant prefix caching, IPC aliases, remote cache, migration, and offload
  are disabled. Prefix reuse uses private per-tenant copies until M7.

### 4.2 Ownership and Dispatch
- Router binds `(tenant_id, worker_id, generation)` to one engine, address-space
  root, and compute/copy channels per rank.
- Channels, block tables, pools, staging, graph captures and completions are
  scoped by `(mdev, client, tenant, generation)`.
- Missing/ambiguous binding, wrong generation, or non-active/ quarantined state
  blocks dispatch. Batches stay within one protection domain.

### 4.3 Ordered Retirement and Quarantine
```
ACTIVE -> STOP_ADMISSION -> DRAINING (all ranks ack)
       -> UNMAP_AND_INVAL (GPU TLB + BAR1 alias invalidation)
       -> SCRUB (zero/poison verified)
       -> FINALIZE (release pages, increment retirements_completed)
```
If any rank ack, invalidation, or scrub ack is missing at `FINALIZE`, the
binding and all owned pages become `QUARANTINED` and cannot be reused by any
tenant until mdev teardown. Sibling tenants on disjoint roots/pages continue
unaffected. Reassignment uses a new generation after scrub.

## 5. Host Observability Consumed by vllm-fort

`vgsp.ko` exposes read-only `key=value` at `/sys/kernel/debug/vgsp/kv-isolation`:

```
abi_version=1
enabled=1
active_bindings=... distinct_pdb_roots=... active_ranges=...
owned_pages=... quarantined_pages=...
retirements_started=... retirements_completed=... scrubs_completed=...
mailbox_records_ok=... mailbox_crc_errors=... mailbox_seq_errors=...
root_collision_rejects=... cross_tenant_pa_rejects=... quarantine_rejects=...
undeclared_rejects=... stale_gen_rejects=... share_rejects=...
barrier_incomplete_quarantines=... dispatch_checks_ok=... pte_checks_ok=...
```

vllm-fort's `vgsp_bridge` parses this snapshot and requires:
- `abi_version == 1`, `enabled == 1`
- post-teardown: `active_bindings == 0`, `active_ranges == 0`,
  `owned_pages == 0`, `quarantined_pages == 0`, `distinct_pdb_roots == 0`
- expected rejection counters incremented for every negative test.

## 6. Compatibility Evidence

- `tests/test_abi_contract.c` and `tests/test_abi_parity.py` compare sizes,
  offsets, constants, and CRC32 vectors against
  `open-iov/kernel/include/vgsp_kv_isolation_abi.h`.
- `make test-isolation` drives live hardware MMU fault, recycled block ID,
  scrub/reuse, fail-closed and quarantine scenarios.
- `make test-speed` runs ≥ 3 paired isolated-vs-shared benchmarks and compares
  against the recorded budget in `tests/speed_budget.json`.
