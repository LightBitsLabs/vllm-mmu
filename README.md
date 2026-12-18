# vllm-fort 🇨🇦

**vLLM is paged attention. _Fort_ means both _a safe place_ and _strong_ in French.**
A fitting name for a serving runtime where every tenant's PagedAttention KV
cache has its own fortified place in GPU memory — and where isolation is
proven, not assumed.

vllm-fort is an experimental, stock-driver-compatible PagedAttention serving
runtime that interoperates with the Open-IOV `vgsp.ko` host vEP through a
versioned ABI (v1). It builds each tenant a tenant-local CUDA VMM KV allocator
whose blocks are packed into **owner-exclusive hardware pages**, runs attention
decode in **one worker process with an independently verified GPU address space
per tenant on every rank**, and reports ownership, generations, drain barriers,
and scrub completions to `vgsp.ko` for independent enforcement.

> **Status: experimental research (Design A / M6).** Dual-gated on the vGSP
> side (`CONFIG_VFIO_VGSP_EXP_KV_ISOLATION` + `vgsp_exp_kv_isolation=1`).
> Baseline vgsp builds are unaffected. Guest GPU drivers stay stock; guest
> kernel/driver/host are trusted for this model. Timing, denial of service,
> compromised guest kernels and host confidentiality are out of scope.

---

## What "fort" means here

- **English:** a fortified, safe place — a protection domain.
- **French (Canada 🇨🇦):** *fort* = strong, robust, resilient.
- **PagedAttention:** vLLM's KV cache is a pool of fixed-size blocks referenced
  by a per-sequence block table. Block indices are allocator offsets — not
  hardware pages, permissions, or tenant IDs. vllm-fort makes the hardware page
  tables themselves tenant-exclusive.

Two requests in the same CUDA address space can read each other's KV blocks
even with separate streams, prefixes, or numeric VA ranges. vllm-fort therefore
never treats streams, allocation ranges, or worker labels as isolation.

## Architecture

```
                 trusted control plane (one route per tenant)
                               │
                ┌──────────────┴──────────────┐
                │   vllm-fort router (Python)  │
                │  tenant/worker/generation    │
                └──────┬───────────────┬───────┘
                       │               │
             ┌─────────▼─────┐   ┌─────▼─────────┐
             │ worker T1     │   │ worker T2     │   one process + one CUDA
             │ VA pool R1    │   │ VA pool R2    │   context per tenant/rank
             │ VMM pages     │   │ VMM pages     │
             └───────┬───────┘   └───────┬───────┘
                     │ Design A mailbox  │
                     │ (ABI v1 records)  │
         ┌───────────▼───────────────────▼───────────┐
         │ Open-IOV vgsp.ko host vEP (dual-gated)    │
         │ distinct PDB roots · disjoint page owners │
         │ dispatch checks · retire/scrub/quarantine │
         └───────────────────────────────────────────┘
```

### Included components

| Path | Purpose |
|---|---|
| `include/vllm_fort_vgsp_abi.h` | Canonical ABI v1 wire header (mirrors `open-iov/kernel/include/vgsp_kv_isolation_abi.h`) |
| `src/kv_worker.c` | Stock-driver CUDA VMM tenant-local KV allocator + PagedAttention decode worker (dlopen `libcuda.so.1`, embedded PTX) |
| `src/paged_attn_kernel.cu` | PagedAttention decode, probe-read/write attack, and scrub kernels (compiled to PTX for JIT) |
| `src/vllm_fort_core.h` | Shared CCRC/ABI encode-validate helpers |
| `python/vllm_fort/abi.py` | ABI v1 pack/unpack, CRC32, mailbox ring encoding |
| `python/vllm_fort/allocator.py` | KV geometry, owner-exclusive VMM pooling, padding & deterministic tenant VA pools |
| `python/vllm_fort/lifecycle.py` | Generation lifecycle, ordered drain/invalidate/scrub retirement, fail-closed quarantine |
| `python/vllm_fort/vgsp_bridge.py` | Reads `/sys/kernel/debug/vgsp/kv-isolation`, verifies module gate + ABI parity |
| `python/vllm_fort/router.py` | One trusted routing decision per tenant; spawns isolated workers; batches stay within a protection domain |
| `docs/VGSP-INTERFACE-CONTRACT.md` | **vllm-fort's documented interface contract to vgsp** |
| `docs/TESTING.md` | Isolation & speed-regression test methodology and gates |

The vGSP side documents its half of the same contract in
`open-iov/docs/03-architecture/17-vllm-fort-interface-contract.md`.

## Build

```bash
make            # builds worker + PTX + C ABI test
make test-unit  # ABI parity, Python unit tests, vGSP kernel-core tests
```

Requirements: `gcc`, `python3`, `nvcc` (for PTX generation), `libcuda.so.1`
at runtime, Linux. No CUDA runtime headers are needed by the worker.

## Test

```bash
make test-unit       # no root or GPU required
make test-isolation  # live GPU: contradiction, HW MMU fault, scrub/reuse, fail-closed
make test-speed      # live GPU: 3 paired runs per mode, p50/p99 TTFT, decode tok/s, mem/padding/drain gates
make test            # all of the above
```

The test suite enforces:

1. **Isolation:** shared-context cross-tenant read succeeds (proving the
   vulnerability), isolated per-tenant contexts fault at the hardware MMU on
   foreign VA access, T2 continues unaffected and matches its isolated control,
   identical prefixes and recycled block IDs produce tenant-local exact outputs,
   reclaim scrubs former owner markers to zero across worker restarts, and
   undeclared owner / stale generation / incomplete rank barrier fail closed
   with quarantine while sibling tenants continue.
2. **Speed:** paired isolated-vs-shared runs (≥ 3 pairs) gate decode throughput,
   p50/p99 first-token latency, peak memory, padding, mapping and drain cost
   against an explicit recorded budget (`tests/speed_budget.json`). A regression
   beyond budget fails the test.

## Interface Summary (ABI v1)

- Mailbox header: 64 bytes (`'OIVH'`), record: 80 bytes (`'OIV1'`), little-endian,
  IEEE 802.3 CRC32, strictly monotonic `seq`.
- Record types: `BIND(1)`, `TAG_RANGE(2)`, `UNTAG_RANGE(3)`, `SHARE(4 — refused
  in v1 until M7 proves hardware RO enforcement)`, `RETIRE(5)`, `QUARANTINE(6)`.
- Keys: `(mdev, h_client, h_vaspace)` → `(tenant_id, worker_id, generation,
  pdb_pa)`; distinct page-directory roots per tenant; owner-exclusive physical
  pages.
- Fail-closed: two tenant IDs claiming one page-directory root rejected;
  foreign physical page PTE rejected; stale generation dispatch rejected;
  incomplete retirement quarantines pages.

Full details: [`docs/VGSP-INTERFACE-CONTRACT.md`](docs/VGSP-INTERFACE-CONTRACT.md).

## License

Apache-2.0. See [`LICENSE`](LICENSE).
