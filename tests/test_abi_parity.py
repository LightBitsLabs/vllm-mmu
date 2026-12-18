#!/usr/bin/env python3
"""Cross-repo ABI v1 parity test: vllm-fort header vs open-iov vGSP header."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPENIOV = ROOT.parent / "open-iov"
LOCAL_HEADER = ROOT / "include" / "vllm_fort_vgsp_abi.h"
OPENIOV_HEADER = OPENIOV / "kernel" / "include" / "vgsp_kv_isolation_abi.h"

DUMP_TEMPLATE = r"""
#include <stddef.h>
#include <stdio.h>
#include "%(header)s"
int main(void) {
    printf("%%zu %%zu %%zu %%zu %%u %%u %%u %%u %%u %%u %%u %%u %%u %%u %%u %%d %%d %%d %%d %%u %%u\n",
        sizeof(struct vgsp_kv_mailbox_header),
        sizeof(struct vgsp_kv_mailbox_record),
        offsetof(struct vgsp_kv_mailbox_header, crc32),
        offsetof(struct vgsp_kv_mailbox_record, crc32),
        VGSP_KV_ABI_VERSION,
        VGSP_KV_MAILBOX_HDR_MAGIC,
        VGSP_KV_MAILBOX_REC_MAGIC,
        VGSP_KV_REC_BIND, VGSP_KV_REC_TAG_RANGE,
        VGSP_KV_REC_UNTAG_RANGE, VGSP_KV_REC_SHARE,
        VGSP_KV_REC_RETIRE, VGSP_KV_REC_QUARANTINE,
        VGSP_KV_ACCESS_READ, VGSP_KV_ACCESS_WRITE,
        VGSP_KV_ERR_ROOT_COLLISION, VGSP_KV_ERR_CROSS_TENANT_PA,
        VGSP_KV_ERR_QUARANTINED, VGSP_KV_ERR_SHARE_DISABLED,
        VGSP_KV_GMMU_FMT_VER2, VGSP_KV_GMMU_FMT_VER3);
    return 0;
}
"""


def dump_header(include_dir: Path, header: str) -> str:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "dump.c"
        exe = Path(td) / "dump"
        src.write_text(DUMP_TEMPLATE % {"header": header})
        subprocess.run(
            ["gcc", "-O2", "-I", str(include_dir), "-o", str(exe), str(src)],
            check=True,
        )
        return subprocess.run(
            [str(exe)], check=True, capture_output=True, text=True
        ).stdout.strip()


class TestABIParity(unittest.TestCase):
    def test_headers_byte_identical(self):
        if not OPENIOV_HEADER.exists():
            self.skipTest(f"open-iov header not present at {OPENIOV_HEADER}")
        self.assertEqual(LOCAL_HEADER.read_bytes(), OPENIOV_HEADER.read_bytes())

    def test_struct_layout_and_constants_parity(self):
        if not OPENIOV_HEADER.exists():
            self.skipTest(f"open-iov header not present at {OPENIOV_HEADER}")
        local = dump_header(LOCAL_HEADER.parent, LOCAL_HEADER.name)
        remote = dump_header(OPENIOV_HEADER.parent, OPENIOV_HEADER.name)
        self.assertEqual(local, remote)
        vals = local.split()
        self.assertEqual(int(vals[0]), 64)
        self.assertEqual(int(vals[1]), 80)
        self.assertEqual(int(vals[2]), 0x3C)
        self.assertEqual(int(vals[3]), 0x4C)
        self.assertEqual(int(vals[4]), 1)

    def test_c_contract_test_dump(self):
        exe = ROOT / "build" / "test_abi_contract"
        if not exe.exists():
            self.skipTest("build/test_abi_contract not built")
        out = subprocess.run(
            [str(exe), "--dump"], check=True, capture_output=True, text=True
        ).stdout
        data = json.loads(out)
        self.assertEqual(data["hdr_size"], 64)
        self.assertEqual(data["rec_size"], 80)
        self.assertEqual(data["err_share_disabled"], -95)


if __name__ == "__main__":
    unittest.main(verbosity=2)
