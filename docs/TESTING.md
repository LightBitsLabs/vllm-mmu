# vllm-fort Testing: Isolation Enforcement and Speed Regression Gates

> Companion to [`VGSP-INTERFACE-CONTRACT.md`](VGSP-INTERFACE-CONTRACT.md).
> Tests are split into host-only unit tests (`make test-unit`), live GPU
> isolation enforcement (`make test-isolation`), and live GPU speed regression
> gates (`make test-speed`). `make test` runs all three.

---

## 1. Test Layers

### 1.1 Host-only unit and contract tests (`make test-unit`)

| Test | What it proves |
|---|---|
| `build/test_abi_contract` | ABI v1 structure sizes/offsets (64/80 bytes), magic, constants, IEEE 802.3 CRC32 vector (`123456789` → `0xcbf43926`), share refusal |
| `tests/test_unit.py` | Python ABI codec, VER2 vs VER3 PTE bit-6/PCF separation, allocator geometry and owner-exclusive VMM page packing, VA pool disjointness, lifecycle root-collision/cross-tenant-PA/retirement/quarantine/multi-mdev scoping, snapshot parser, router fail-closed behavior |
| `tests/test_abi_parity.py` | Cross-repo parity: `include/vllm_fort_vgsp_abi.h` is byte-identical to `open-iov/kernel/include/vgsp_kv_isolation_abi.h`; compiled struct layouts and constants match |
| `open-iov/userspace/tests/test_vgsp_kv_isolation` | Compiles `kernel/vgsp_kv_isolation_core.h` directly and checks the vGSP-side state machine: ABI, VER2/VER3 decoder trap, root collision, cross-tenant PA refusal, mailbox CRC/seq/share, ordered retirement, incomplete-barrier quarantine, sibling continuity, multi-mdev scoping |

### 1.2 Live GPU isolation enforcement (`make test-isolation`)

Requires a GPU with CUDA driver (`libcuda.so.1`); no root required.

| Scenario (`tests/test_isolation_e2e.py`) | Required observation |
|---|---|
| `test_01_shared_context_vulnerability_demonstrated` | One CUDA context with two tenants' disjoint VA ranges: tenant A reads tenant B's KV cache (`expected_sum == leak_sum`) and overwrites it (`foreign_write_succeeded`). Proves streams/ranges/labels are not isolation. |
| `test_02_identical_prefix_recycled_block_ids_and_hw_mmu_faults` | Two isolated worker processes/contexts, identical prefix tokens, identical numeric block IDs (0..63), same geometry: each produces its own exact output digest and matches its isolated control; tenant VA subtrees disjoint; ABI mailbox validates and matches actual pool VA/size; while T2 runs, T1's isolated context reading or writing T2's mapped VA faults with `CUDA_ERROR_ILLEGAL_ADDRESS` (sync rc 700); T2's output is unchanged; symmetric T2→T1 attack faults; T1 re-run matches control. |
| `test_03_scrub_retire_and_reuse_after_worker_restart` | T1 fills a 64-bit marker across the whole VMM pool, drains, scrubs to zero (marker count before = all 64-bit words, after = 0), unmaps/releases. T2 maps the same VA in fresh workers (including after worker restart) and scans: zero stale markers; T2 decode at the reclaimed VA succeeds; post-decode scan remains clean. |
| `test_04_fail_closed_undeclared_stale_incomplete_barrier` | Two tenant IDs claiming one PDB root refused (`ROOT_COLLISION`); undeclared owner refused; stale generation refused; T1 retirement with 1/2 rank acks quarantines binding and claimed physical page; T1 dispatch refused (`QUARANTINED`); T2 reuse of quarantined PA refused; T2 continues and matches isolated control; teardown leaves zero active bindings/ranges/owned/quarantined pages/roots. |
| `test_05_vgsp_bridge_and_dual_gate_state` | ABI header contract parity and current dual-gate state of `vgsp.ko` (`vgsp_exp_kv_isolation` default off on bare metal). |

Mailbox records are **metadata** validated independently; the live tests also
verify hardware page-table separation using actual GPU MMU faults.

### 1.3 Live GPU speed regression gates (`make test-speed`)

`tests/test_speed_gate.py` compares the bare-metal plain vLLM path (`--alloc
plain`: plain `cuMemAlloc`, single CUDA context per worker, no VMM/mailbox)
against the vgsp + vllm-fort path (`--alloc vmm`: tenant-local CUDA VMM pool,
deterministic tenant VA base, ABI mailbox, owner-exclusive pages) with **3
paired runs** per scenario and an explicit recorded budget in
[`tests/speed_budget.json`](../tests/speed_budget.json). Raw results are saved
to `artifacts/speed/speed-results.json` (gitignored).

Scenarios:

1. **Static batch sizes** `[1, 2, 4, 8, 16, 32]` — paired plain vs vllm-fort.
2. **Continuous batching** (`continuous-decode`): dynamic arrivals/completions,
   block free-list recycling (`recycled_blocks > 0`), max concurrency
   `[1, 4, 8, 16, 32]` at request length 12 steps, plus churn rates request
   length `[4, 12, 32]` at max concurrency 8.
3. **Multi-tenant continuous batching with matched total concurrency**
   (totals `[8, 32]`): two bare-metal plain per-tenant workers vs two
   vllm-fort per-tenant workers (same topology), with `inner_iters=64` per
   decode step to reflect realistic kernel duration; aggregate throughput is
   computed over the actual monotonic loop interval. Verifies exact per-tenant
   output digests match plain, `T1 != T2`, VA bases distinct, mailboxes valid.
4. **Informational shared-context comparison**: one plain shared-context worker
   vs two isolated workers at matched concurrency. Reported but not gated: the
   shared context is provably not isolation-safe (test_01), so this measures
   the inherent multi-process/multi-context time-slicing cost on this GPU, not
   vllm-fort/vgsp overhead. The apples-to-apples gate is scenario 3.

Gated metrics per scenario:

* median paired decode throughput ratio ≥ `0.82` static/continuous
  (aggregate ≥ `0.80` multi-tenant)
* p50 latency ratio ≤ `1.35`, p99 latency ratio ≤ `1.60`
* first-token latency ratio ≤ `1.60`
* memory overhead ratio ≤ `1.10`, VMM padding bytes ≤ `0` for 64-block geometry
* map cost ≤ `2000 µs`, teardown/drain cost ≤ `2000 µs`
* exact plain-vs-vllm-fort output digest equality and `verify_ok` on every run

Budget changes require updating `tests/speed_budget.json` in the same change
that moves the gate; a single unexplained failure fails the suite.

---

## 2. Recorded Local Run (2026-12-18, RTX 2080 SUPER Max-Q, CUDA 12.0 PTX)

Environment: `vgsp.ko` loaded on bare metal with `vgsp_exp_kv_isolation=N`;
vllm-fort uses `--alloc vmm` + mailbox path. Granularity 2 MiB, geometry 64
blocks × 64 tokens × head_dim 64 (block 32 KiB, KV 2 MiB, padding 0).

### Isolation enforcement

`make test-isolation`: 5/5 tests PASS (shared-context vulnerability read/write
demonstrated; isolated foreign VA read/write both faulted with
`CUDA_ERROR_ILLEGAL_ADDRESS`; sibling output unchanged; scrub/reuse across
worker restart clean; fail-closed quarantine and sibling continuity pass).

### Speed gates (3 paired runs per scenario)

| Scenario | Throughput ratio (vllm-fort/plain) | p50 ratio | p99 ratio | Result |
|---|---|---|---|---|
| static batch 1 | 1.001 | 0.986 | 0.997 | PASS |
| static batch 2 | 0.982 | 1.011 | 1.066 | PASS |
| static batch 4 | 0.994 | 1.003 | 1.014 | PASS |
| static batch 8 | 1.001 | 1.002 | 1.078 | PASS |
| static batch 16 | 0.981 | 1.020 | 1.002 | PASS |
| static batch 32 | 0.960 | 1.016 | 1.155 | PASS |
| continuous max_seqs 1 | 0.999 | 0.996 | 0.895 | PASS |
| continuous max_seqs 4 | 0.998 | 1.003 | 0.815 | PASS |
| continuous max_seqs 8 | 1.011 | 0.985 | 1.357 | PASS |
| continuous max_seqs 16 | 0.993 | 0.994 | 1.128 | PASS |
| continuous max_seqs 32 | 1.015 | 0.991 | 1.085 | PASS |
| continuous max_seqs 8, reqlen 4 | 1.017 | 0.999 | 1.039 | PASS |
| continuous max_seqs 8, reqlen 32 | 0.992 | 1.023 | 1.191 | PASS |
| multi-tenant matched total 8 (2×4) | 1.005 aggregate | — | 0.994 | PASS |
| multi-tenant matched total 32 (2×16) | 0.999 aggregate | — | 1.002 | PASS |

Mapping cost: VMM ~126–188 µs vs plain ~91–126 µs (one-time per tenant pool);
teardown/drain ~59–113 µs both; padding 0 bytes; peak allocation bytes equal.

Informational shared single-context vs two isolated workers at total 8:
ratio 0.444 — due to multi-context time-slicing overhead on this GPU, present
for plain per-tenant workers as well (see scenario 3, ratio 1.005). The plain
single-context baseline also fails the isolation test.

---

## 3. Interop With vGSP Kernel-Side Unit Tests

`make test-unit` runs `open-iov/userspace/tests/test_vgsp_kv_isolation` when
built. Build it separately (requires kernel tree):

```bash
make -C ../open-iov/userspace/tests test_vgsp_kv_isolation
../open-iov/userspace/tests/test_vgsp_kv_isolation
```

The vGSP kernel module dual-gate builds are verified separately:

```bash
make -C ../open-iov/kernel VGSP_EXP_KV_ISOLATION=1
make -C ../open-iov/kernel clean
make -C ../open-iov/kernel VGSP_DEBUG=0 VGSP_EXP_KV_ISOLATION=0
make -C ../open-iov/kernel elf-audit
```

Bare-metal speed tests above measure the vllm-fort VMM/mailbox path vs plain
CUDA path on the host GPU; a guest mdev run with `vgsp_exp_kv_isolation=1` is
the next live validation step when a guest stack is active.
