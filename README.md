# vllm-fort

LightBits Labs’ reference vLLM V1 connector and Open KV Cache GPU isolation SDK.
The connector registers existing cache buffers. Open-IOV vGSP owns enforcement.

**Advanced isolation research. Not currently production grade.**

```mermaid
flowchart TB
    subgraph OKV["Open KV Cache API: whose cache is this?"]
        S["Trusted service<br/>tenant, agent session, namespace, epoch"]
    end
    subgraph VLLM["vLLM: unmodified engine"]
        E["Scheduler and PagedAttention"]
        C["KV connector V1<br/>+ OpenKVCacheMixin from vllm-fort"]
    end
    subgraph VGSP["Open-IOV vGSP: kernel, owns enforcement"]
        K["Control endpoint<br/>host ioctl, or the same bytes over virtual PCI in a VM"]
        G["Execution guard"]
    end
    subgraph GPU["GPU"]
        M["GMMU page tables and this domain's private KV pages"]
    end
    S -- "session handles" --> C
    E -- "register_kv_caches, once per rank" --> C
    C -- "512-byte command, 48-byte receipt" --> K
    K --> G
    G -- "checks every submission" --> M
```

vLLM already owns the attention KV cache. At worker start the connector
describes that memory and the session it belongs to, using the Open KV Cache
session concepts, in one write-direction `ioctl`. vGSP binds the pages to the
worker's own GPU address space and refuses foreign aliases. There is no hook
on scheduling, sampling or attention, and no command per token.

Adoption is one requirement on each side:

* **Connector:** your V1 connector implements the Open KV Cache primitives
  shown by the reference here. For an in-process connector that is one mixin.
* **Host:** `vgsp.ko` is loaded with its isolation profile enabled. The same
  connector then works on bare metal and in a VM. Placement is not part of
  the API. The provider is on Open-IOV's
  [`feat/open-kv-cache-interop`](https://github.com/arthurrasmusson/open-iov/tree/feat/open-kv-cache-interop) branch.

The Open KV Cache API is the primitive that secures this boundary. It may
interoperate with upstream Linux and isolate vLLM cleanly, with no complex
patches to vLLM and no diff in the NVIDIA kernel driver, only by vendors
adopting the primitive in their connectors. One such implementation may be
Inferra by LightBits Labs, which may interoperate today with a `vgsp.ko`
loaded in the system, or with one present in upstream Linux in the future
([RFC](https://lore.freedesktop.org/nouveau/ej_U2pF-aqS60dreyWnTAn4m_wJ8RtfHCNK1UkBJ3cdllQDH-qVlbT3psKJkHQ7aGzKEJsbo8W536CjEHUqqwb4H8WzhDsHDjen2NYAwcj8=@vgpu.io/)).

> [!NOTE]
> This software may interoperate with isolation primitives that are currently
> undergoing active development for interoperability with hypervisors and
> upstream Linux. The interface contract is not yet defined. Interoperation
> with open source hypervisors, in upstream Linux or in release artifacts, is
> not guaranteed yet. The benefits of the different approaches to isolation,
> their effect on isolation per tenant, and their performance against the
> whole-vLLM isolation in a VM measured earlier are not yet fully evaluated.

[How it works](docs/ARCHITECTURE.md) · [Integrate](docs/VGSP-INTERFACE-CONTRACT.md) · [Test and reproduce](docs/TESTING.md) · [Apache-2.0](LICENSE)
