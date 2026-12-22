# SPDX-License-Identifier: Apache-2.0
"""Direct Linux control transports. Never send a private command to a GPU driver."""

import fcntl
import os
from pathlib import Path
import re
import stat
import struct
import weakref

SUBMIT = 0x4200B756  # _IOW(0xb7, 0x56, 512), Linux x86-64 and arm64
HOST, GUEST = 1, 2
PCI = Path("/sys/bus/pci/devices")
CAP = b"\x09\x00\x40\x01OKV1"
FLAGS = os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK


class ProviderAbsent(RuntimeError):
    """Only discovery, before the first command, may report absence."""


def _present(path):
    try:
        path.lstat()
        return True
    except FileNotFoundError:
        return False


def _is_port(fd):
    cfg = os.pread(fd, 256, 0)
    if len(cfg) != 256:
        raise PermissionError("cannot inspect the full PCI capability list")
    if cfg[0xC4:0xC8] != b"OKV1" and cfg[0xB1] != 0xC0:
        return False
    if (cfg[:4] != b"\xde\x10\x12\x2e" or cfg[0xB0:0xB2] != b"\x11\xc0"
            or cfg[0xC0:0xC8] != CAP):
        raise RuntimeError("inconsistent or unsupported vGSP PCI capability")
    return True


def _host():
    try:
        number = Path("/sys/class/misc/vgsp-kv/dev").read_text().strip()
    except FileNotFoundError as error:
        raise RuntimeError("vGSP is present but its GPU isolation interface is unavailable") from error
    fd = os.open("/dev/vgsp-kv", os.O_RDWR | FLAGS)
    try:
        st = os.fstat(fd)
        if (not stat.S_ISCHR(st.st_mode) or st.st_uid != 0 or
                number != f"{os.major(st.st_rdev)}:{os.minor(st.st_rdev)}"):
            raise RuntimeError("vGSP control device identity mismatch")
        return Device(fd, HOST)
    except BaseException:
        os.close(fd)
        raise


def open_device(pci: str | None = None):
    """No fallback after a route is selected. Explicit BDF means a required port."""
    if pci is None:
        Path("/sys/module").stat()
        if any(_present(Path(p)) for p in ("/sys/module/vgsp", "/sys/class/misc/vgsp-kv", "/dev/vgsp-kv")):
            return _host()
        ports = []
        for dev in PCI.iterdir():
            if (dev / "vendor").read_text().strip() != "0x10de" or (dev / "device").read_text().strip() != "0x2e12":
                continue
            with (dev / "config").open("rb", buffering=0) as cfg:
                if _is_port(cfg.fileno()):
                    ports.append(dev.name)
        if not ports:
            raise ProviderAbsent("no vGSP control device or virtual PCI capability")
        if len(ports) != 1:
            raise RuntimeError("ambiguous vGSP PCI device; specify pci")
        pci, = ports
    if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", pci):
        raise ValueError("expected a lowercase PCI BDF")
    fd = os.open(PCI / pci / "config", os.O_RDWR | FLAGS)
    try:
        if not _is_port(fd):
            raise RuntimeError("device has no supported vGSP capability")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return Device(fd, GUEST)
    except BaseException:
        os.close(fd)
        raise


class Device:
    def __init__(self, fd, transport):
        self.fd, self.transport = fd, transport
        self._release = weakref.finalize(self, os.close, fd)

    def exchange(self, request: bytes) -> bytes:
        if len(request) != 512 or self.fd is None:
            raise ValueError("closed device or invalid command size")
        if self.transport == HOST:
            if fcntl.ioctl(self.fd, SUBMIT, bytearray(request), True) != 0:
                raise OSError("unexpected vGSP ioctl return")
            return os.read(self.fd, 48)

        # ioctl(2) itself cannot VM-exit. Carry the identical ioctl number on
        # the virtual PCI config doorbell. Never touch a physical GPU BAR.
        def write(reg, word):
            if os.pwrite(self.fd, word, reg) != 4:
                raise OSError("short vGSP PCI write")

        write(0xC8, b"OKV1")
        for pos in range(0, 512, 4):
            write(0xCC, request[pos:pos + 4])
        write(0xC8, struct.pack("<I", SUBMIT))
        return os.pread(self.fd, 48, 0xD0)

    def close(self):
        self.fd = None
        self._release()
