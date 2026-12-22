# Add GPU isolation to a V1 connector

The integration point is **worker cache registration**, once per GPU rank.
Keep your existing connector, batching policy, graph capture, allocation and
transfer implementation. The SDK describes memory vLLM already owns. Only
the host vGSP provider can authorize or deny a GPU mapping or submission.

**Status:** proposed Open KV Cache GPU isolation profile v1. The command
and connector tests run offline. The VM route has been observed binding a
live serving cache on a two-node GB10 pair. The host route, two concurrent
domains, an accepted page-reuse result and performance parity have not been
demonstrated. A registered connector with no GPU provider is not protected.
See [how it works](ARCHITECTURE.md) and [tests and evidence](TESTING.md).

**The interface contract is not yet defined.** This page documents the
current experiment so that connector authors can try it. Interoperation with
open source hypervisors, in upstream Linux or in release artifacts, is not
guaranteed yet. The benefits of the different approaches to isolation, their
effect on isolation per tenant, and their performance against whole-vLLM
isolation in a VM are not yet fully evaluated.

## 1. Adopt the hook

Install into the environment that already supplies your V1 connector:

```sh
python -m pip install --no-deps .
```

For an in-process connector, add the mixin first in the inheritance list.
This is the entire [OffloadingConnector sample](../python/vllm_fort/connector.py):

```python
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
from vllm_fort.v1 import OpenKVCacheMixin

class FortOffloadingConnector(OpenKVCacheMixin, OffloadingConnector):
    pass
```

Use your own module and class name in `kv_connector_module_path` and
`kv_connector`. The mixin consumes `open_kv_cache` from a copy of the
connector options and delegates the remaining options. Scheduler and
attention callbacks, including hybrid-group completion, remain inherited.
The package installs no service, engine plugin entry point, custom worker,
native Python extension, allocator or vLLM dependency. A provider may also
implement the wire profile without installing this package.

Two samples ship in the same module. `FortOffloadingConnector` keeps stock
CPU offloading. `FortDirectConnector` has no data plane at all: every transfer
hook is a no-op, so it adds the GPU profile with no CPU offload memory. Use it
when isolation is the only goal, and omit `cpu_bytes_to_use`.

For the offloading sample, pass the following JSON to stock `vllm serve` with
`--kv-transfer-config`. Keep the same model, serving flags and fixed
`--kv-cache-memory-bytes` as the control. `cpu_bytes_to_use` is the ordinary
offload budget, **not** required by the GPU API. Choose a private CPU tier
appropriate to the deployment. The example IDs illustrate a trusted service's
resolved session; issue fresh values, never copy them across users.

```json
{
  "kv_connector": "FortOffloadingConnector",
  "kv_connector_module_path": "vllm_fort.connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "cpu_bytes_to_use": 536870912,
    "open_kv_cache": {
      "tenant_id": 11, "agent_session_id": 22, "logical_namespace": 33,
      "epoch": 44, "generation": 55, "policy": "required"
    }
  }
}
```

This profile assumes **one authenticated domain per engine process and GPU
address space on every rank**. Continuous batching within that domain is
fine. Two tenants already running in one CUDA context need independent
contexts before adoption: a connector callback or VM exit cannot distinguish
the requests behind one shared page table. A TP=2 replica is one domain.
The trusted service routes requests and keeps each prefix index, CPU spill
area and storage namespace private. An HTTP field cannot establish ownership.

Use fixed CUDA storage, no MPS, sleep/remap or elastic cache resizing, one
TP group, and a trusted provider that drains its transfers in `shutdown()`.
The connector validates all declared layers, storage offsets and strided
extents. Hybrid views of the same allocation count once; distinct backing
ranges must be disjoint. The V1 adapter requests the union of whole 4 KiB
pages covering the buffers. For example, 90294 × 46080 bytes occupies
1015808 pages, including 2048 bytes of tail slack at an aligned base. It
does not access padding. vGSP must refuse any foreign alias of an edge page.
v1 supports up to 26 extents and 16 GiB per rank.
Connectors with additional GPU aliases (IPC, peer access, RDMA registration)
need corresponding revocation evidence before using this profile.

## 2. Session semantics and the extension

| Reused Open KV Cache concept | GPU profile decision |
| --- | --- |
| Effective tenant, agent session, logical namespace | All three are required, positive 64-bit handles; an application with string IDs must use a trusted, collision-free handle assignment. |
| Epoch | Fences namespace changes. A separate monotonic `generation` fences worker/allocation reuse. Neither is a hash of a prompt. |
| Metadata extensibility | Other TLVs stay opaque and ordered. The low-level API accepts `metadata=bytes`; the V1 option is `metadata_hex`. No tenant secrets or KV bytes belong in metadata. |
| Lifetime | The connector finishes outstanding stores and transfers before reporting a drain. A GPU stop receipt never completes a storage ticket or proves page reclamation. |
| **Proposed extension** | `GPU_DOMAIN` (`0xf601` experimental), a local command envelope, GPU spans, rank agreement, lease, scoped receipts, audit, stop and quarantine. These identifiers are not standard assignments. |

This is a **partial profile**, not a storage backend or a certification of
Open KV Cache Core, Prefetch, Metadata, Streaming or Full. Block identity,
data-plane calls, storage metrics and tickets remain with the data connector.
The TLV is sent at registration, not added to every token, block or remote
storage operation. Unrecognized metadata cannot grant a GPU permission.

## 3. Direct SDK path

For an independent Python client, supply sorted `(gpu_va, byte_length)`
pairs from actual live allocations. A minimal single-rank lifecycle is:

```python
from vllm_fort import Session, bind

def register(session: Session, spans, start_transfers):
    binding = bind(session, spans)  # after allocation and device synchronization
    try:
        start_transfers()
    except BaseException:
        binding.abort()
        raise
    return binding
```

Keep the binding in the same worker. Use `binding.audit()` at a quiescent
checkpoint. At shutdown stop admission, drain transfers, synchronize the
GPU, then call `binding.stop()`. On failure call `binding.abort()` and stop
serving. Do not reuse the engine under a different session. `binding.admitted`
describes the last accepted registration, not continuous remote attestation.
For TP, pass `rank`, `ranks` and `agree(phase)` returning all distinct rank
indices after comparing session and phase. The mixin uses the existing CPU
group at startup and shutdown, never a new process or per-token collective.

The [Rust crate](../rust/src/lib.rs) exposes `Session`, `Device::host()`,
`Device::guest(bdf)`, `Device::bind`, `Binding::audit` and consuming `stop`.
Rank callbacks must verify the phase and return the bit mask of distinct
acknowledging ranks (`Ok(1)` for a single rank), or return an error.
Dropping an active Rust lease requests quarantine. Both SDKs use the same
wire vector as vGSP.

**Transport.** On a host running a vGSP-mediated GPU, the SDK verifies
`/dev/vgsp-kv`, submits the 512-byte `_IOW` command `0x4200b756` and reads
one 48-byte receipt on that same file description. In a dedicated VM the
SDK uses the same command number and bytes via a vGSP-only PCI capability.
The config write to its doorbell is the intended VM exit. A Linux guest
`ioctl(2)` alone would terminate at the guest driver. This implementation
uses guest `pwrite(2)`, **not a literal guest ioctl syscall**. No guest driver,
hypervisor or GPU driver patch is installed. The config exit has been observed
on a GB10 pair with a stock guest driver. Confirm it on any other platform
with a correlated host counter, since a platform may mask the capability.
Access to PCI configuration is privileged; a
normal restricted container may not have it. Do not give arbitrary devices or
untrusted clients config access. Automatic discovery requires one unambiguous
route; use the optional `pci` BDF only for an explicit virtual device.

The current wire definition is
[`kernel/include/vgsp_open_kv.h`](https://github.com/arthurrasmusson/open-iov/blob/feat/open-kv-cache-interop/kernel/include/vgsp_open_kv.h) on
Open-IOV's [`feat/open-kv-cache-interop`](https://github.com/arthurrasmusson/open-iov/tree/feat/open-kv-cache-interop) development branch, documented
there in
[`docs/03-architecture/17-vllm-fort-interface-contract.md`](https://github.com/arthurrasmusson/open-iov/blob/feat/open-kv-cache-interop/docs/03-architecture/17-vllm-fort-interface-contract.md).
There is no runtime dependency on its source tree. The provider is experimental and
default off: build `vgsp.ko` with `VGSP_EXP_KV_ISOLATION=1` and load it with
`vgsp_exp_kv_isolation=1`. The command number, record layout and PCI
capability are provisional while vGSP's hypervisor and upstream Linux
interfaces are under development.

**Failure policy.** `required` is the default. `optional` allows the Python
connector to continue only when discovery establishes absence **before any
command**. It logs `UNPROTECTED` and `binding.admitted` is false. A loaded
but incompatible or disabled provider, inaccessible device, invalid identity,
refused command, lost lease, inconsistent rank group or partial receipt is a
hard error. Do not use `optional` in a protected measurement.

## 4. Inferra and placement

For an installed compatible Inferra V1 connector, use `FortInferraConnector`
in `vllm_fort.inferra` directly, `kv_role=kv_both`, top-level
`kv_load_failure_policy=recompute` and a domain-private `lcf_ipc_path` in
place of the sample CPU budget. The adapter supplies a scoped storage tenant
and namespace and rejects contradictory overrides. Recompute is for storage
misses only. The existing storage transport never proxies GPU control. Check
the installed connector's pending-transfer drain and session mapping before
serving. Live Inferra interoperability is outstanding.

Host and VM are placements of the same domain, not different user APIs. To
move a domain, drain it, obtain independent provider confirmation of final
revocation and scrub, then open a new generation and recompute privately.
The provider revokes, scrubs and retires a cleanly stopped binding and
quarantines any other exit. That path has no accepted live result yet, so
live migration, automatic reuse and shared immutable prefixes are **not
enabled**.

Adjacent `PRIVATE-OPEN-KV.md` is part of the private analysis when available.
