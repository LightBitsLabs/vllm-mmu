# Test the connector and vGSP independently

**Verdict as of 2026-12-22:** offline connector and provider checks pass. The
VM route is [observed in live serving](#observed-2026-12-22-vm-route-in-live-serving)
on two Sparks. An accepted isolation result with two domains, an accepted
retirement result, the host route and zero performance regression remain
open. The [integration guide](VGSP-INTERFACE-CONTRACT.md) defines exactly
which Open KV Cache profile is being tested, and [how it works](ARCHITECTURE.md)
shows the test topology.

## Connector providers: run the reusable suite

Install vllm-fort into your existing V1 environment. To reproduce the tested
upstream environment, use Python 3.12 and the optional serving requirements.
Rust 1.89+ is needed only for the Rust binding tests. From this repository:

```sh
python -m pip install -r tests/requirements-serving.txt
python -m pip install --no-deps .
cargo fetch --manifest-path rust/Cargo.toml --locked
make test PYTHON=python
python -m vllm_fort.conformance my_connector.tests:worker
```

`make test-unit` runs with the standard library alone. `make test-connector`
uses the installed V1 factory, the real OffloadingConnector subclass and a
stand-in for the transfer worker. `make test-tp` runs two real CPU Gloo ranks
on loopback; it checks phase agreement and rejects split epochs, generations
and routes. `make test-rust` runs the independent Rust wire vector offline.
None needs a GPU. No test issues a driver command by default.

### Adapt your connector

Provide a callable `worker(profile, layout, open_device)` returning a fresh
worker, or a thin test adapter around your own implementation. See
[`tests/offloading_adapter.py`](../tests/offloading_adapter.py). The adapter:

1. Passes `profile` as the connector's `open_kv_cache` options and `layout`
   as the cache config. Use a test transfer worker; do not replace the
   registration, response validation, or shutdown logic being tested.
2. Exposes `register_kv_caches(views)`, `binding.admitted` and `shutdown()`.
   Translate different method names and errors in your adapter. The views
   model the normal tensor/storage interface, including hybrid aliasing.
3. Uses `open_device(pci=None)` in place of OS I/O. It returns a port with
   `transport`, `exchange(512_byte_request) -> 48_byte_receipt` and `close()`.
   This SDK's own discovery and synchronization are already replaced **in the
   test process only**. Other implementations must inject the test port at
   their equivalent boundary. Run in an isolated CPU test environment.
4. Returns nonzero on any failure or skip. A passing result describes this
   connector's proposed GPU profile only. It does not certify the underlying
   storage provider or the device. Exercise the same installed code on a
   real provider separately.

The observer verifies every field, sequence, rank mask, scope, opaque TLV,
extent, nonce and checksum. It runs both routes and two simultaneous
registrations with identical numeric VAs. It sends refusals and stale,
truncated, malformed and mismatched receipts, including valid checksums over
wrong data. It requires explicit unprotected reporting on optional absence,
and checks failures before registration, during audit and during drain.
The self-test also runs a broken connector that reports success without any
device exchange and requires that the suite reject it.

## Provider checks

Run `make -C userspace/tests test-kv` **in the vGSP tree**, independently
of vLLM. Check interop from this tree by setting `VGSP_TEST` to that build:

```sh
make test-interop VGSP_TEST=/path/to/open-iov/userspace/tests/test_vgsp_open_kv
```

This compares complete request and receipt bytes, including the 4,160,749,568
byte example and its 1,015,808 pages. The C guard fixtures exercise duplicate
roots, late aliases in huge leaves, holes, rollback, GR/CE ownership, DMA
unmap, teardown and continued sibling operation. The legacy mailbox suite
is a separate policy regression, not a live path.

## Supervised real serving

1. Use the same GPUs, weights/revision, driver, engine image, precision, power,
   graph captures, queue limits, KV geometry, offloading configuration, network
   and storage policy. Independently verify the effective settings, not just
   the supplied command. Freeze them as JSON and set `PROFILE` to its SHA256.
   Reserve each endpoint. Record boot ID, driver and module build, system logs,
   thermal state and competing I/O. Use the fastest verified native settings;
   compare both shared native and matched worker topologies.
2. Compare native to `mode1` (host vGSP) and `mode2` (dedicated VM per domain)
   separately. Use a normal stock connector for the matched native arm. Use
   `required` for both candidates. Run each probe in the worker's placement
   **before** creating its binding. Check the corresponding host's counter
   increases by one; guest success also needs an actual VFIO config exit.

   ```sh
   python tests/isolation.py probe --expect host
   python tests/isolation.py probe --expect guest
   ```

3. Run two real, fresh domain endpoints for the prefix check. Use the same
   model on both, prefix caching on, and a new seed for each repetition. It
   checks B's cold access after A has populated the common prefix, then
   repeated concurrent private hits, exact outputs and independent counters.
   A missing positive control fails. It does not prove GPU access control.

   Collect before and after snapshots on **each** host as in step 4.

   ```sh
   python tests/isolation.py prefixes --deployment mode1 --urls http://127.0.0.1:8000 http://127.0.0.1:8100 --domains 11:22:33:44:55:2 12:23:34:44:56:2 --seed 1701 --out prefixes.json
   make test-isolation RUN=prefixes.json BEFORE='pre-0.json pre-1.json' AFTER='post-0.json post-1.json'
   ```

   A one-domain serving run cannot pass this test. Check repeatability before
   interpreting any cross-deployment difference. On a reserved endpoint run:

   ```sh
   python tests/soak_real_vllm_ab.py repeat --url "$URL" --version "$ENGINE" --seed 12181901 --out repeat.json
   ```

   This repeats two prompts three times each with generation seed 0 and
   temperature 0. The separate prompt seed keeps the responses reproducible
   to request. It records exact output hashes and first divergence, not text.

4. Run the soak on fresh services. Set `ENGINE` to the exact `/version` value
   and `URL` to a private loopback endpoint. Use `--model` to select another
   model. Run `capture` as the trusted observer **on each enforcing host**
   just before and just after candidate collection, with synchronized clocks.
   Use separate files per host, then bring those observations to the tester.

   ```sh
   python tests/soak_real_vllm_ab.py collect --deployment native --version "$ENGINE" --profile "$PROFILE" --url "$URL" --out native.json
   python tests/isolation.py capture --out before-0.json
   python tests/soak_real_vllm_ab.py collect --deployment mode1 --version "$ENGINE" --profile "$PROFILE" --url "$URL" --domain 11:22:33:44:55:2 --out candidate.json
   python tests/isolation.py capture --out after-0.json
   python tests/soak_real_vllm_ab.py compare native.json candidate.json --before before-0.json before-1.json --after after-0.json after-1.json
   ```

   `--domain` is `tenant:session:namespace:epoch:generation:ranks`. Repeat
   `--url` and `--domain` per domain, not per rank. Use the same number of
   endpoints in the paired native control. Repeat with `mode2`. The client
   never launches or reloads a driver. It only measures a running service.

5. Each arm needs ≥3 rounds and ≥180 measured seconds. Compare all seven
   cells, concurrency 1/2/4, mixed immediate refill and novel 8K/32K prefill.
   Generation counts must match **per endpoint**. Zero prefix hits and
   preemptions in the cold soak. Reject a missing or changed rank, lease,
   root, cache geometry, serving counter or output digest. Compare median
   tokens/s and requests/s at ≥1.0× native, p50/p99 TTFT, TPOT and latency at
   ≤1.0× native. Small-sample tails are observations, not an SLA. Repeat
   paired arms in alternate order; inspect per-round variance and cold starts.
   A speed verdict is not an isolation verdict.
6. Independently verify containment during cancel, preemption, worker loss,
   re-admission and recycling. Record faults, outstanding transfers, all rank
   drains, GPU/CPU/DMA alias invalidation, verified scrubs and final ownership
   counts. A missing observation or quarantine blocks acceptance. After the
   service and its address spaces are gone, capture each host again and check
   the retirement rows for every rank:

   ```sh
   python tests/isolation.py capture --out retired-0.json
   python tests/isolation.py verify-retired --deployment mode2 --domains 11:22:33:44:55:2 --snapshots retired-0.json retired-1.json
   ```

   It requires zero remaining guards, reserved pages, faults, refusals and
   quarantines, and one retired row per rank with TLB invalidation, DMA unmap
   and scrub all recorded. The host route also requires cleared CPU mappings.
   No such run has been accepted yet, so this release gate is still open.

## Observed 2026-12-22: VM route in live serving

Two GB10 Sparks, one dedicated VM each, TP=2, `FortDirectConnector` with
`policy=required`, serving `deepseek-ai/DeepSeek-V4.1-Flash-1214`. Read on
each host from `/sys/class/misc/vgsp-kv/` while the service was healthy:

| | spark-0 | spark-1 |
| --- | ---: | ---: |
| `guest_commands` / `host_commands` / `rejections` | 2 / 0 / 0 | 2 / 0 / 0 |
| Guards, state, transport | 1, active, guest | 1, active, guest |
| Rank of ranks | 0 of 2 | 1 of 2 |
| Protected 4 KiB pages | 1048568 | 1048568 |
| Compute / copy lanes | 8 / 4 | 8 / 4 |
| Submissions | 148553 | 147214 |
| Retired / quarantined | 0 / 0 | 0 / 0 |

Both guards carry the same tenant, session, namespace, epoch and generation.
This shows the guest command reaching each host, a binding per rank and GPU
work passing the guard. It is one domain, so it is **not** an isolation
verdict, and no matched native arm was run, so it is not a speed verdict.

## Measured 1017 reference, not protected serving

Two GB10 Sparks, TP=2, `deepseek-ai/DeepSeek-V4.1-Flash-1017`, EXL3 pack
`a8006e99931e7d67c4d218c66543f478b521b857`, `e16-rows`, engine
`0.1.dev20904+g179dd0fa9`. This is a model-specific development image,
not upstream 0.35.0. Each node: 500000 context, 4 sequences, 8192 batched
tokens, block size 64, 90294 blocks, FP8 cache 4160749568 bytes, graphs,
disk Engram, adaptive speculative width 5/3. Use `--deployment reference`
for the unenhanced VM arm. The three saved trials used `--seed 101700
--rounds 3 --mixed 16` and the same profile SHA256
`4a8c1a2df1bd45d76a4b47037665ca0a57a118f45f9c636d567df4cd05ea83c6`.

| Median tokens/s | Native | VM reference | VM repeat | Repeat/native |
| --- | ---: | ---: | ---: | ---: |
| Code C1 | 76.95 | 70.32 | 70.89 | 92.12% |
| Prose C1 | 43.92 | 39.14 | 39.39 | 89.69% |
| Code C2 | 109.75 | 103.26 | 101.43 | 92.43% |
| Code C4 | 154.12 | 145.30 | 144.73 | 93.91% |
| Mixed C4 | 99.21 | 92.15 | 91.43 | 92.16% |
| Prefill 8192 | 2200.32 | 1797.92 | 1934.98 | 87.94% |
| Prefill 32768 | 2946.99 | 1780.80 | 2825.82 | 95.89% |

Same 78 inputs, 126621 prompt and 23046 generated tokens; 279.68, 320.34 and
323.97 seconds. VM repeat 32K rates were 1044.89, 2825.82 and 2864.30. No
discarded first round. Only 9/78 then 8/78 outputs matched native. The two VM
trials also matched only 8/78. Even direct native repeated seed-0 requests
produced three different output hashes per prompt. No preemptions, prefix
hits or recorded physical vGSP faults. The first guest run had allocation
warnings, and background model transfers ran during the measurements.
Neither attribution to vGSP nor parity follows. These trials used one domain,
no GPU isolation endpoint, and cannot pass `compare` as protected candidates.

Of the repeat's eight matches, six were one-token prefill probes. With fixed
generation seed 0 on this unchanged VM service, three code runs shared only
the first 25 of 512 output tokens, three prose runs only 21 of 512. Each set
had three distinct hashes, no cached tokens and no preemptions. The mixed C4
native → repeated VM TTFT p50/p99 was 371.4/559.5 → 387.9/1405.8 ms; TPOT
p50/p99 was 33.26/45.08 → 35.49/50.94 ms. These 48 mixed requests per arm
are insufficient to establish a tail SLA.

Two full private replicas of this pack need at least
`2 × (97.73 GiB weights + 3.875 GiB KV) = 203.21 GiB` on **each** 121 GiB
node before workspaces. Host DRAM and GPU memory share this capacity.
Engram is already on disk. Sequential placement tests do not prove simultaneous
containment, and substituting shared weights or a different offload policy
would change the isolation or performance experiment.

Adjacent `PRIVATE-OPEN-KV.md` is part of the private analysis when available.
