# SPDX-License-Identifier: Apache-2.0
"""Black-box connector checks: python -m vllm_fort.conformance package:factory.

Tests only. The observer implements no isolation and cannot authorize a GPU.
It checks wire bytes independently of the SDK, including negative responses.
"""

import argparse
from importlib import import_module
import os
import struct
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from zlib import crc32

from . import device

SIZE = 90294 * 46080  # exact backing length; half a page below the full page cover
COVER = 4160749568
BASE = 0x200000000
OPAQUE = bytes.fromhex("e10503000077ff")
SCOPE = dict(tenant_id=11, agent_session_id=22, logical_namespace=33, epoch=44, generation=55)


class View:
    """A strided view, no allocation or CUDA execution."""

    def __init__(self, offset=0):
        self.base, self.offset = BASE, offset
        self.is_cuda, self.device = True, NS(index=0)
        self.shape = (90294, 1, 64, 8)

    def stride(self):
        return (23040, 512, 8, 1)

    def element_size(self):
        return 2

    def storage_offset(self):
        return self.offset

    def data_ptr(self):
        return self.base + self.offset * 2

    def untyped_storage(self):
        return NS(data_ptr=lambda: self.base, nbytes=lambda: SIZE)


class Observer:
    def __init__(self, case, scope, route, failure=None):
        self.case, self.scope, self.transport, self.failure = case, scope, route, failure
        self.calls, self.nonces = [], set()
        self.opens = self.closes = 0

    def open(self, pci=None):
        self.opens += 1
        self.case.assertEqual(self.opens, 1, "a rejected bind must not select another route")
        if self.failure == "absent":
            raise device.ProviderAbsent("no provider")
        if self.failure == "denied":
            raise PermissionError("not authorized")
        return self

    def close(self):
        self.closes += 1

    def exchange(self, data):
        check = self.case.assertEqual
        check(self.closes, 0)
        check(len(data), 512)
        magic, crc, nonce, lease, seq, op, used, mask = struct.unpack_from("<4sIQQIHHQ", data)
        check(magic, b"OKV1")
        check(crc, crc32(data[:4] + bytes(4) + data[8:]))
        self.case.assertNotIn(nonce, self.nonces | {0})
        self.nonces.add(nonce)
        check(seq, len(self.calls) + 1)
        check(lease, 0 if op == 1 else 123)
        check(mask, int(op in (2, 4)))
        check(used, 72 + len(OPAQUE))
        check(struct.unpack_from("<HHI5QHHIQQ", data, 40),
              (0xF601, 68, os.getpid(), *(self.scope[k] for k in SCOPE), 0, 1, 0, BASE, COVER))
        check(data[112:], OPAQUE.ljust(400, b"\0"))
        self.calls.append(op)
        self.case.assertIn(op, (1, 2, 3, 4, 5))
        # A malicious or failing provider can answer with perfectly valid CRCs.
        status = 0
        state = {1: 1, 2: 2, 3: 2, 4: 3, 5: 4}[op]
        fields = [b"OKVR", status, nonce, 123, crc, COVER // 4096, 2, 1, state, self.transport, 0, 0]
        if op == 2 and isinstance(self.failure, int):
            i = self.failure
            if i == 0:
                fields[i] = b"oops"
            elif i == 1:
                fields[i] = -13
            elif i == 6:
                fields[i] = 1
            else:
                fields[i] ^= 1
        if op == 1 and self.failure == "short":
            return bytes(47)
        if op == 1 and self.failure == "no_channels":
            fields[6] = 0
        if op == 3 and self.failure == "lost":
            raise OSError("provider lost")
        if op == 4 and self.failure == "stop":
            fields[8] = 0  # false reassurance that shutdown reclaimed the cache
        raw = struct.pack("<4siQQIIHHHHII", *fields)
        return raw[:-4] + struct.pack("<I", crc32(raw[:-4]) ^ int(op == 2 and self.failure == "crc"))


class ConnectorChecks(unittest.TestCase):
    """factory(profile, layout, open_device) -> worker, documented in the guide."""

    def worker(self, failure=None, route=1, **overrides):
        scope = {**SCOPE, "metadata_hex": OPAQUE.hex(), **overrides}
        self.port = Observer(self, dict(scope), route, failure)
        self.caches = {"k": View(), "v": View(512), "overlay": View()}
        layout = NS(num_blocks=90294, kv_cache_tensors=[
            NS(size=SIZE, layers=["k", "v"], offset=0, layer_stride=1024),
            NS(size=SIZE, layers=["overlay"], offset=0, layer_stride=1024),
        ])
        # Only replace SDK I/O in this offline test process. Alternative SDKs
        # can use the supplied open_device in their own test adapter instead.
        for target, value in (("vllm_fort.device.open_device", self.port.open),
                              ("vllm_fort.v1._sync", lambda gpu: None)):
            ctx = patch(target, value)
            ctx.start()
            self.addCleanup(ctx.stop)
        return self.factory(scope, layout, self.port.open)

    def test_routes_and_private_domains(self):
        for route in (1, 2):
            for identity in ({}, {"tenant_id": 111}, {"agent_session_id": 222},
                             {"logical_namespace": 333}, {"epoch": 444}, {"generation": 555}):
                with self.subTest(route=route, identity=identity):
                    c = self.worker(route=route, **identity)
                    c.register_kv_caches(self.caches)
                    self.assertTrue(c.binding.admitted)
                    self.assertEqual(self.port.calls, [1, 2])
                    with self.assertRaises((RuntimeError, ValueError)):
                        c.register_kv_caches(self.caches)
                    c.shutdown()
                    c.shutdown()
                    self.assertFalse(c.binding.admitted)
                    self.assertEqual(self.port.calls, [1, 2, 3, 4])
                    self.assertEqual(self.port.closes, 1)

    def test_absence_is_the_only_downgrade(self):
        for failure, policy in (("absent", "required"), ("denied", "optional")):
            c = self.worker(failure, policy=policy)
            with self.assertRaises((OSError, RuntimeError)):
                c.register_kv_caches(self.caches)
            self.assertEqual(self.port.opens, 1)
        c = self.worker("absent", policy="optional")
        with self.assertLogs(level="WARNING") as logs:
            c.register_kv_caches(self.caches)
        self.assertIn("UNPROTECTED", " ".join(logs.output))
        self.assertFalse(c.binding.admitted)
        c.shutdown()
        self.assertEqual(self.port.calls, [])

    def test_reject_incomplete_or_unrelated_receipts(self):
        for fault in ("short", "no_channels", "crc", *range(11)):
            with self.subTest(fault=fault):
                c = self.worker(fault, policy="optional")
                with self.assertRaises((ValueError, RuntimeError, OSError)):
                    c.register_kv_caches(self.caches)
                self.assertIn(1, self.port.calls)
                self.assertEqual(self.port.closes, 1)
                if 2 in self.port.calls:
                    self.assertEqual(self.port.calls, [1, 2, 5])

    def test_two_live_domains_same_numeric_addresses(self):
        a = self.worker()
        first = self.port
        a.register_kv_caches(self.caches)
        b = self.worker(tenant_id=12)
        b.register_kv_caches(self.caches)
        a.shutdown()
        self.assertTrue(b.binding.admitted)
        self.assertEqual(self.port.calls, [1, 2])
        b.shutdown()
        self.assertEqual(first.calls, self.port.calls)
        self.assertEqual(first.closes, 1)

    def test_loss_and_stop_failure(self):
        for failure in ("lost", "stop"):
            c = self.worker(failure, policy="optional")
            c.register_kv_caches(self.caches)
            with self.assertRaises((OSError, RuntimeError)):
                c.shutdown()
            self.assertFalse(c.binding.admitted)
            self.assertEqual(self.port.calls[-1], 5)
            self.assertEqual(self.port.closes, 1)

    def test_bad_session_before_contact(self):
        for key in SCOPE:
            for bad in (0, -1, True, 1 << 64):
                with self.subTest(key=key, value=bad):
                    with self.assertRaises((TypeError, ValueError)):
                        c = self.worker(**{key: bad})
                        c.register_kv_caches(self.caches)
                    self.assertEqual(self.port.opens, 0)

    def test_incomplete_layout(self):
        for fault in ("missing", "extent", "cpu", "device", "offset", "overlap"):
            with self.subTest(fault=fault):
                c = self.worker()
                v = self.caches["v"]
                if fault == "missing":
                    del self.caches["overlay"]
                elif fault == "extent":
                    v.shape = (90296, 1, 64, 8)
                elif fault == "cpu":
                    v.is_cuda = False
                elif fault == "device":
                    v.device.index = 1
                elif fault == "offset":
                    v.offset += 1
                else:
                    v.base += 4096
                with self.assertRaises((ValueError, RuntimeError)):
                    c.register_kv_caches(self.caches)
                self.assertEqual(self.port.opens, 0)


def run(factory, stream=None):
    target = type("Target", (ConnectorChecks,), {"factory": staticmethod(factory)})
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(target)
    return unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("factory", help="module:callable in your connector's test package")
    module, name = parser.parse_args().factory.split(":", 1)
    result = run(getattr(import_module(module), name))
    passed = result.wasSuccessful() and result.testsRun > 0 and not result.skipped
    print(f"Open KV Cache GPU profile v1: connector only: {'PASS' if passed else 'FAIL'}")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
