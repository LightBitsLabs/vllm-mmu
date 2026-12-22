# How vllm-fort works

vllm-fort isolates the attention KV cache of a running vLLM engine at the GPU's
own memory-management unit. The engine is not modified. A KV connector tells
the kernel which GPU memory holds the cache and which session owns it, and
[Open-IOV vGSP](https://open-iov.org/) makes the hardware keep everyone else
out. This page explains the boundaries, the control flow, the two placements
and the test topology. The [integration guide](VGSP-INTERFACE-CONTRACT.md) has
the exact options and wire format. [Tests and evidence](TESTING.md) has the
commands and the measurements.

**Status:** experimental and default off on the kernel side. The interface
contract is not yet defined and interoperation is not guaranteed. See
[the state of the contract](#7-the-state-of-the-contract) and
[what is and is not shown](#9-what-is-and-is-not-shown) before relying on it.

## 1. Three boundaries

Each layer answers one question and nothing else.

| Layer | Question it answers | Owns | Does not own |
| --- | --- | --- | --- |
| **Open KV Cache API** | Whose cache is this? | Session identity: tenant, agent session, logical namespace, epoch. Opaque metadata. Storage semantics. | GPU addresses, page tables, enforcement. |
| **vLLM** | Where is the cache and when does it live? | The engine, scheduler, PagedAttention, the KV cache tensors, the KV connector V1 interface and its lifecycle callbacks. | Tenant identity, kernel policy. |
| **vllm-fort** (this repository) | How do the two meet? | A mixin for V1 connectors, reference connectors, Python and Rust SDKs, a conformance suite, evidence tools. | Any enforcement. It only describes memory vLLM already allocated. |
| **Open-IOV vGSP** | Which bytes may this GPU context reach? | The control endpoint, the execution guard, GPU page-table mirrors, revocation, scrub, quarantine. | Authenticating a remote tenant, scheduling, storage. |
| **GPU hardware** | Does this address translate? | GMMU translation for the active context. | Policy. |

```mermaid
flowchart TB
    subgraph OKV["Open KV Cache API"]
        ID["Trusted admission service assigns<br/>tenant, agent session, logical namespace, epoch"]
    end
    subgraph VLLM["vLLM process, one per TP rank"]
        E["Engine: scheduler, PagedAttention,<br/>KV cache tensors on the GPU"]
        CON["KV connector V1 + OpenKVCacheMixin and SDK (vllm-fort)"]
        E -- "register_kv_caches, on_kv_cache_ready, shutdown<br/>cache addresses and sizes only" --> CON
    end
    subgraph KERNEL["Linux kernel: vgsp.ko"]
        EP["Control endpoint"]
        GUARD["Execution guard"]
        EP --> GUARD
    end
    subgraph HW["GPU"]
        ROOT["This context's page directory"]
        PAGES["This domain's private KV pages"]
        ROOT -- "GMMU translation" --> PAGES
    end
    ID -- "session handles in kv-transfer-config" --> CON
    CON -- "512-byte command down, 48-byte receipt back" --> EP
    GUARD -- "bind, check, revoke" --> ROOT
```

Only effective session handles and GPU virtual addresses cross into the
kernel. A page directory, a channel handle, a physical address or a permission
never does. The kernel resolves those itself from the calling worker.

## 2. What a connector has to do

The only responsibility on the vLLM side is that the KV connector V1 implements
the Open KV Cache primitives shown by the reference in this repository. For a
connector that runs in the worker process, that is one mixin placed first in
the class list:

```python
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
from vllm_fort.v1 import OpenKVCacheMixin

class FortOffloadingConnector(OpenKVCacheMixin, OffloadingConnector):
    pass
```

The mixin adds work at three existing V1 callbacks and leaves every transfer
hook inherited:

| V1 callback | Primitive | What happens |
| --- | --- | --- |
| `register_kv_caches` | **bind** = `PREPARE` then `COMMIT` | Validate every cache tensor, derive the whole 4 KiB pages that cover them, synchronize the GPU, agree across TP ranks, register with vGSP. |
| `on_kv_cache_ready` | **audit** = `AUDIT` | Recheck the active binding at a quiescent point. |
| `shutdown` | **stop** = `AUDIT` then `STOP` | Drain the connector's transfers first, synchronize, agree across ranks, then fence the binding. |
| any failure | **abort** = `ABORT` | Quarantine the binding and stop serving. |

`probe` checks the command path without registering anything. Three reference
connectors ship in [`vllm_fort.connector`](../python/vllm_fort/connector.py)
and [`vllm_fort.inferra`](../python/vllm_fort/inferra.py):

| Connector | Data plane | Use |
| --- | --- | --- |
| `FortOffloadingConnector` | Stock vLLM CPU offloading | Adding the profile to an existing offloading deployment. |
| `FortDirectConnector` | None. Every transfer hook is a no-op. | GPU isolation only, with no CPU offload memory. |
| `FortInferraConnector` | An installed Inferra V1 connector | Scoped storage tenant and namespace derived from the same session. |

The other requirement is on the machine: **vGSP has to be loaded** with the
profile enabled (section 5). A connector with no provider is not protected.

## 3. Lifecycle of one worker

```mermaid
sequenceDiagram
    autonumber
    participant S as Trusted service
    participant E as vLLM worker
    participant C as Connector + mixin
    participant K as vGSP
    participant G as GPU
    S->>E: kv-transfer-config carrying the open_kv_cache session
    E->>C: register_kv_caches
    C->>C: validate layout, derive page spans, synchronize
    C->>K: PREPARE with the GPU_DOMAIN record and spans
    K->>G: resolve worker to its address space and lanes
    K->>G: reserve backing frames, scan every mirror for aliases
    K-->>C: receipt with lease, page count, lane counts
    C->>C: TP ranks agree on prepared
    C->>K: COMMIT with the all-rank mask
    K-->>C: receipt, state ACTIVE
    C->>C: TP ranks agree on committed
    Note over E,G: Serving. vGSP checks generation, root, worker and lane on each submission. No control traffic.
    E->>C: on_kv_cache_ready
    C->>K: AUDIT
    E->>C: shutdown
    C->>C: drain transfers, synchronize, TP ranks agree on drained
    C->>K: STOP
    K->>G: revoke page-table entries, invalidate TLB, unmap DMA
    K->>G: zero and verify every protected page
    K-->>C: receipt, state DRAINING
```

The provider's view of one binding:

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> PREPARED: PREPARE
    PREPARED --> ACTIVE: COMMIT
    ACTIVE --> ACTIVE: AUDIT
    ACTIVE --> DRAINING: STOP
    DRAINING --> [*]: retired after revoke, scrub and address-space teardown
    PREPARED --> QUARANTINED: ABORT or fault
    ACTIVE --> QUARANTINED: ABORT, fault, lost lane, changed mapping
    DRAINING --> QUARANTINED: failed invalidation or scrub
```

A session is five positive 64-bit handles. Tenant, agent session, logical
namespace and epoch come from the Open KV Cache session. The profile adds a
`generation` that fences reuse of a worker or allocation. A retired generation
is refused afterwards. A domain is one engine process and one GPU address
space on every rank, so a TP=2 replica is one domain with two ranks. Two
tenants inside one CUDA context share one set of translations and cannot be
separated by this or any other page-table mechanism.

## 4. One API, two placements

Whether the worker runs on bare metal or in a virtual machine is not part of
the API. The SDK discovers the route and sends the same bytes.

```mermaid
flowchart TB
    subgraph P1["Placement 1: worker on the host"]
        W1["vLLM worker + connector"]
    end
    subgraph P2["Placement 2: worker in a dedicated VM"]
        W2["vLLM worker + connector<br/>stock guest GPU driver"]
    end
    subgraph V["vgsp.ko on the host"]
        PARSE["One parser, one transition table, one guard"]
    end
    W1 -- "ioctl on /dev/vgsp-kv<br/>_IOW 0x4200b756, then read the receipt" --> PARSE
    W2 -- "same command over the virtual GPU's<br/>PCI config capability, a trapped write" --> PARSE
    PARSE --> R1["GPU page directory of worker 1"]
    PARSE --> R2["GPU page directory of worker 2"]
```

* **Host.** The worker opens `/dev/vgsp-kv` and issues one write-direction
  `ioctl`: userspace writes a 512-byte request, the kernel reads it. The
  worker then reads one 48-byte receipt from the same file description.
* **VM.** A system call inside a guest ends at the guest kernel, so the SDK
  serializes the identical command word and request into a vendor capability
  in the virtual GPU's PCI configuration space. The final configuration write
  traps to the host, where vGSP runs the same parser. The guest runs the
  stock GPU driver. No guest kernel module, hypervisor patch or helper process
  is involved.

The receipt reports which route was used. A connector never falls back from
one route to another after discovery.

## 5. Kernel acceleration: what "vGSP is loaded" means

The connector by itself is a description. Isolation is real only when the
kernel side is present to act on it:

1. `vgsp.ko` is built with the profile (`VGSP_EXP_KV_ISOLATION=1`).
2. The operator loads it with `vgsp_exp_kv_isolation=1`. Both gates default
   off.
3. The module then exposes the control endpoint and accepts the configuration
   command on either route.

The command is **configuration, not data path**. A worker registers once.
After that the GPU's own page-table translation confines the context, and
vGSP checks the binding where it already mediates submissions. There is no
command per token, per block or per request, and nothing is added to
scheduling, sampling or attention.

If no provider is found, the default policy `required` refuses to start.
`optional` continues, logs `UNPROTECTED`, and reports `binding.admitted` as
false. A loaded but disabled or incompatible provider is always an error.

The pilot provider binds on GB10 only. The host placement additionally needs
vGSP's experimental host function.

## 6. Background: GMMU multi-tenant protection

vGSP is a Linux host module that lets virtual machines share one physical GPU
while each guest runs an unmodified stock driver. It terminates the guest's
control plane on the host and mirrors each guest GPU address space into a
separate hardware page directory. The Open-IOV article
[GMMU Multi-Tenant Protection](https://open-iov.org/index.php/GMMU_Multi-Tenant_Protection)
describes the model this profile builds on:

> A quota answers how much. A mapping answers which bytes. Retirement answers
> when those bytes can have another owner.

* **Admission** is a capacity decision made when a device is created.
* **The address-space root determines reachability.** Separate roots are not
  enough by themselves. The host must also install the right backing in each
  tree and keep the same physical page out of two of them.
* **Release is a protocol**: stop new use, retire mappings and translations,
  release backing, then check reuse.

That article names the virtual machine as the supported unit of isolation and
calls protection of attention-cache memory inside a serving engine research.
This profile is that research. It keeps the per-context page directory as the
mechanism and adds the security metadata that the kernel otherwise lacks:
which session the pages belong to, which generation is live, and which ranks
form one domain. That metadata arrives through the Open KV Cache session and
the control command above, in the same way on bare metal and in a VM.

The [vGSP launch post](https://vgpu.io/blog/open-iov-vgsp/#gb10-deepseek)
reports a same-day comparison on the two-node GB10 pair used here: prefill at
96% to 103% of bare metal, with decode at or above bare metal, which the post
reads as no overhead it could measure. This repository's later
[1017 reference](TESTING.md#measured-1017-reference-not-protected-serving)
measured the VM at 88% to 96% of native tokens per second. Neither run had
this profile enabled. A matched protected-versus-native measurement is open.

## 7. The state of the contract

An [RFC on the kernel lists](https://lore.freedesktop.org/nouveau/ej_U2pF-aqS60dreyWnTAn4m_wJ8RtfHCNK1UkBJ3cdllQDH-qVlbT3psKJkHQ7aGzKEJsbo8W536CjEHUqqwb4H8WzhDsHDjen2NYAwcj8=@vgpu.io/)
(2026-12-19) asks the VFIO and DRM maintainers how vGSP should go upstream:
as a standalone VFIO mediated-device driver, or as a client of the in-kernel
nova-core driver, for which a prototype exists. That discussion is at an early
stage and its outcome is not decided. The Open KV Cache GPU profile is not
part of that RFC. It lives on Open-IOV's
[`feat/open-kv-cache-interop`](https://github.com/arthurrasmusson/open-iov/tree/feat/open-kv-cache-interop) development branch as a default-off
experiment, with its
[provider-side description](https://github.com/arthurrasmusson/open-iov/blob/feat/open-kv-cache-interop/docs/03-architecture/17-vllm-fort-interface-contract.md)
and [wire header](https://github.com/arthurrasmusson/open-iov/blob/feat/open-kv-cache-interop/kernel/include/vgsp_open_kv.h).

This software may therefore interoperate with isolation primitives that are
still under active development for hypervisors and upstream Linux. Read the
rest of this page with three limits in mind:

* **The interface contract is not yet defined.** The command number, the
  record layout and the virtual PCI capability describe the current
  experiment, not a stable ABI.
* **Interoperation is not guaranteed yet.** That applies to open source
  hypervisors, whether the provider arrives through upstream Linux or through
  release artifacts.
* **The trade-offs are not yet fully evaluated.** The benefits of the
  different approaches to isolation, their effect on isolation per tenant,
  and their performance against the whole-vLLM isolation in a VM measured
  earlier all still need matched results.

What the design is meant to establish is the primitive. The Open KV Cache API
already carries the session a cache belongs to. Used as the primitive that
secures this boundary, it may interoperate with upstream Linux and isolate
vLLM cleanly:

* with no complex patches to vLLM, since the connector interface is already
  there,
* with no diff in the NVIDIA kernel driver, since the provider sits beside it,
* only by encouraging vendors to adopt the Open KV Cache API primitive in
  their connectors.

One such implementation may be Inferra by LightBits Labs. It may interoperate
today with a `vgsp.ko` loaded in the system, or with one present in upstream
Linux in the future. [`FortInferraConnector`](../python/vllm_fort/inferra.py)
is the adapter for it in this repository.

## 8. Test topology: two DGX Sparks

Live tests run on two NVIDIA DGX Spark systems (GB10, aarch64, about 121 GiB
of unified memory each) serving one model at tensor-parallel 2. Each Spark
hosts one dedicated VM, and each VM holds one TP rank. That is placement 2 on
both nodes, forming one domain with two ranks.

```mermaid
flowchart LR
    CLIENT["Test client<br/>soak, prefix and<br/>repeat checks"]
    subgraph S0["spark-0, head"]
        direction TB
        R0["Dedicated KVM guest<br/>vLLM rank 0 + FortDirectConnector<br/>policy required, stock NVIDIA guest driver"]
        K0["vgsp.ko, profile enabled<br/>one active guard, guest route"]
        G0["GB10 GPU"]
        R0 -- "virtual GPU (mdev)<br/>control via PCI config capability" --> K0
        K0 --> G0
    end
    subgraph S1["spark-1, worker"]
        direction TB
        R1["Dedicated KVM guest<br/>vLLM rank 1 + FortDirectConnector<br/>policy required, stock NVIDIA guest driver"]
        K1["vgsp.ko, profile enabled<br/>one active guard, guest route"]
        G1["GB10 GPU"]
        R1 -- "virtual GPU (mdev)<br/>control via PCI config capability" --> K1
        K1 --> G1
    end
    CLIENT -- "OpenAI-compatible<br/>HTTP" --> S0
    S0 <-- "TP=2 over<br/>dual-rail RoCE" --> S1
```

The two guests exchange tensor-parallel traffic over ConnectX-7 ports passed
through to each VM. The session and phase agreement that the mixin performs
uses the engine's existing CPU process group, not a new channel.

Each node contributes its own evidence, read by a trusted observer on the
host and never by the workload:

| Host file | Shows |
| --- | --- |
| `/sys/class/misc/vgsp-kv/stats` | Commands accepted per route and refusals. |
| `/sys/class/misc/vgsp-kv/evidence` | One row per active guard: lease, route, session, rank, state, pages, lanes, submissions. |
| `/sys/class/misc/vgsp-kv/retired` | Retired generations with their TLB, DMA and scrub results. |

Observed on 2026-12-22 with the pair serving `DeepSeek-V4.1-Flash-1214`:

| | spark-0 | spark-1 |
| --- | --- | --- |
| Host | Linux 7.0 aarch64, vGSP 1.0.5 with the profile enabled | same module build |
| Virtual GPU | one whole-machine GB10 mdev | same |
| Guest | KVM, 16 vCPUs, 117 GiB shared memory, no emulated display | same |
| Guard | rank 0 of 2, active, guest route | rank 1 of 2, active, guest route |
| Protected pages | 1,048,568 (4.0 GiB) | 1,048,568 (4.0 GiB) |
| Lanes checked | 8 compute, 4 copy | 8 compute, 4 copy |
| Guarded submissions so far | 148,553 | 147,214 |
| Refused commands | 0 | 0 |

Both rows carry the same tenant, session, namespace, epoch and generation,
which is how one domain spanning two machines appears to each kernel.

## 9. What is and is not shown

| Claim | State |
| --- | --- |
| Wire format agrees between the Python SDK, the Rust SDK and the provider | Shown offline by a shared golden vector. |
| A V1 connector using the mixin registers, audits, stops and fails closed correctly | Shown offline by the conformance suite, including negative controls. |
| TP ranks refuse a split session, epoch, generation or route | Shown offline with two real CPU ranks. |
| The VM route reaches the host and binds a live serving cache | Observed on the two-node pair above. |
| A stopped binding is revoked, scrubbed and refused on reuse of its generation | Implemented in the provider. Exercised once on one node during development. Not an acceptance result. |
| The host route on live hardware | Not shown. |
| Two concurrent domains on one GPU kept apart under load | Not shown. Each Spark fits one replica of the test model. |
| Performance equal to an unprotected engine | Not shown. No matched measurement exists yet. |
| Independent security review | Not done. |

Timing channels, denial of service, a compromised host or guest kernel, CPU
spill areas and remote storage are outside the profile. The host, the guest
kernel and the connector are trusted to report identity honestly. The profile
limits what a GPU context can reach. It does not authenticate a tenant.
