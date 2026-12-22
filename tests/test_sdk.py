# SPDX-License-Identifier: Apache-2.0
import hashlib
import io
import os
import struct
import subprocess
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from zlib import crc32

from vllm_fort import conformance, device, sdk
from vllm_fort.v1 import OpenKVCacheMixin


class Transfer:
    def __init__(self, config, role, layout):
        self.config = config

    def register_kv_caches(self, caches):
        self.seen = caches

    def shutdown(self):
        pass


class Sample(OpenKVCacheMixin, Transfer):
    pass


def factory(profile, layout, open_device):
    transfer = NS(kv_connector_extra_config={"open_kv_cache": profile})
    config = NS(kv_transfer_config=transfer, parallel_config=NS(tensor_parallel_size=1, world_size=1),
                model_config=None, cache_config=None)
    return Sample(config, NS(name="WORKER"), layout)


class TestSDK(unittest.TestCase):
    def test_reusable_suite(self):
        result = conformance.run(factory)
        self.assertTrue(result.wasSuccessful() and result.testsRun and not result.skipped)

    def test_rejects_connector_that_never_contacts_provider(self):
        def broken(*args):
            return NS(register_kv_caches=lambda caches: None, shutdown=lambda: None,
                      binding=NS(admitted=True))
        result = conformance.run(broken, stream=io.StringIO())
        self.assertGreaterEqual(len(result.failures), 4)

    def test_golden(self):
        tlv = sdk.Session(11, 22, 33, 44, 55).tlv([(0x200000000, 4160749568)], rank=1, ranks=2, pid=101)
        q = sdk._packet(1, tlv, 1, 0, 0, 0xAABBCCDD00112233)
        r = bytes.fromhex("4f4b56520000000033221100ddccbbaa09000000000000009f01573900800f00"
                          "02000100010002000000000080d7692c")
        self.assertEqual(hashlib.sha256(q + r).hexdigest(),
                         "b54f312fdf4a5159a189fad6ef056cb510132a7f536e4fdf690f998a6279ba62")
        if exe := os.environ.get("VGSP_TEST"):
            self.assertEqual(subprocess.check_output([exe, "--vector"], timeout=10), q + r)
        port = NS(transport=2, exchange=lambda data: r)
        with patch("secrets.randbits", return_value=0xAABBCCDD00112233):
            receipt = sdk._exchange(port, 1, tlv, 1, pages=1015808)
        self.assertEqual(receipt.lease, 9)

    def test_invalid_metadata_ranges_ranks(self):
        s = sdk.Session(**conformance.SCOPE)
        for bad in (b"x", b"\x00" * 4, b"\x01\xf6\x00\x00", b"\x01\x00\x03\x00!!"):
            with self.assertRaises(ValueError):
                s.tlv([(4096, 4096)], metadata=bad)
        for spans in ([], [(0, 4096)], [(1, 4096)], [(4096, 1)], [(4096, 8192), (8192, 4096)],
                      [(1 << 53, 4096)], [(4096, 1 << 35)], [(4096 * i, 4096) for i in range(1, 28)]):
            with self.assertRaises(ValueError):
                s.tlv(spans)
        for rank, count in ((0, 0), (0, 65), (1, 1), (-1, 2), (0, 2)):
            with self.assertRaises(ValueError):
                sdk.bind(s, [(4096, 4096)], rank=rank, ranks=count)

    def test_tp_disagreement_aborts(self):
        ops = []

        def exchange(q):
            op, = struct.unpack_from("<H", q, 28)
            ops.append(op)
            body = struct.pack("<4si8sQ4sIHHHHI", b"OKVR", 0, q[8:16], 42, q[4:8], 1,
                               1, 1, 1 if op == 1 else 4, 1, 0)
            return body + struct.pack("<I", crc32(body))

        def mismatch(phase):
            raise TimeoutError("rank missing")

        port = NS(transport=1, exchange=exchange, close=lambda: None)
        with patch.object(device, "open_device", return_value=port), self.assertRaises(TimeoutError):
            sdk.bind(sdk.Session(**conformance.SCOPE), [(4096, 4096)], ranks=2, agree=mismatch)
        self.assertEqual(ops, [1, 5])
        for peers in ([0, 0], [0], [0, 2], [0, True]):
            ops.clear()
            with patch.object(device, "open_device", return_value=port), self.assertRaises(RuntimeError):
                sdk.bind(sdk.Session(**conformance.SCOPE), [(4096, 4096)], ranks=2, agree=lambda phase: peers)
            self.assertEqual(ops, [1, 5])

    def test_host_and_pci_framing(self):
        data = bytes(range(256)) * 2
        with patch("os.close"), patch("fcntl.ioctl", return_value=0) as ioctl, patch("os.read", return_value=b"ok"):
            self.assertEqual(device.Device(8, device.HOST).exchange(data), b"ok")
            ioctl.assert_called_once_with(8, 0x4200B756, bytearray(data), True)
        with patch("os.close"), patch("os.pwrite", return_value=4) as wr, patch("os.pread", return_value=b"ok") as rd:
            self.assertEqual(device.Device(8, device.GUEST).exchange(data), b"ok")
            calls = [args.args for args in wr.call_args_list]
            self.assertEqual(calls[0], (8, b"OKV1", 0xC8))
            self.assertEqual(b"".join(x[1] for x in calls[1:-1] if x[2] == 0xCC), data)
            self.assertEqual(calls[-1], (8, b"\x56\xb7\x00\x42", 0xC8))
            rd.assert_called_once_with(8, 48, 0xD0)
        with patch("os.close"), patch("os.pwrite", return_value=2), self.assertRaises(OSError):
            device.Device(8, device.GUEST).exchange(data)

    def test_refuse_unrecognized_device_without_writing(self):
        with patch("os.open", return_value=12), patch("os.close"), patch("os.pwrite") as wr:
            with patch("os.pread", return_value=bytes(256)), self.assertRaises(RuntimeError):
                device.open_device("0000:01:00.0")
            cfg = bytearray(256)
            cfg[0xC4:0xC8] = b"OKV1"
            with patch("os.pread", return_value=cfg), self.assertRaises(RuntimeError):
                device._is_port(12)
            with self.assertRaises(ValueError):
                device.open_device("../fake")
            wr.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
