// SPDX-License-Identifier: Apache-2.0
//! Direct Linux bindings for the proposed Open KV Cache GPU isolation profile.
//! No GPU allocator, storage service, vLLM, or socket dependency.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, FileTypeExt, MetadataExt, OpenOptionsExt};

const SUBMIT: u32 = 0x4200_b756;
const PREPARE: u16 = 1;
const COMMIT: u16 = 2;
const AUDIT: u16 = 3;
const STOP: u16 = 4;
const ABORT: u16 = 5;

#[derive(Clone, Copy, Debug)]
pub struct Session {
    pub tenant_id: u64,
    pub agent_session_id: u64,
    pub logical_namespace: u64,
    pub epoch: u64,
    pub generation: u64,
    pub rank: u16,
    pub ranks: u16,
}

fn require(ok: bool, msg: &'static str) -> io::Result<()> {
    if !ok {
        return Err(io::Error::new(io::ErrorKind::InvalidData, msg));
    }
    Ok(())
}

fn crc(data: &[u8]) -> u32 {
    let mut c = u32::MAX;
    for &x in data {
        c ^= u32::from(x);
        for _ in 0..8 {
            c = (c >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(c & 1));
        }
    }
    !c
}

fn u16_at(b: &[u8], pos: usize) -> u16 {
    u16::from_le_bytes([b[pos], b[pos + 1]])
}

impl Session {
    fn tlv(&self, spans: &[(u64, u64)], metadata: &[u8], pid: u32) -> io::Result<Vec<u8>> {
        let ids = [
            self.tenant_id,
            self.agent_session_id,
            self.logical_namespace,
            self.epoch,
            self.generation,
        ];
        require(
            !ids.contains(&0) && pid > 0 && self.rank < self.ranks && self.ranks <= 64,
            "invalid session",
        )?;
        require(
            (1..=26).contains(&spans.len()) && metadata.len() <= 416 - 16 * spans.len(),
            "invalid TLV length",
        )?;
        let length = 52 + spans.len() as u16 * 16;
        let mut b = vec![1, 0xf6];
        b.extend(length.to_le_bytes());
        b.extend(pid.to_le_bytes());
        for id in ids {
            b.extend(id.to_le_bytes());
        }
        b.extend(self.rank.to_le_bytes());
        b.extend(self.ranks.to_le_bytes());
        b.extend([0; 4]);
        let mut last = 0;
        for &(va, n) in spans {
            require(
                va > 0
                    && va >= last
                    && va < 1 << 53
                    && n > 0
                    && n <= (1 << 53) - va
                    && (va | n) & 4095 == 0,
                "invalid GPU extent",
            )?;
            b.extend(va.to_le_bytes());
            b.extend(n.to_le_bytes());
            last = va + n;
        }
        require(
            spans.iter().map(|s| s.1).sum::<u64>() <= 16 << 30,
            "cache too large",
        )?;
        let mut pos = 0;
        while pos < metadata.len() {
            require(
                pos + 4 <= metadata.len() && !matches!(u16_at(metadata, pos), 0 | 0xf601),
                "bad metadata tag",
            )?;
            pos += 4 + usize::from(u16_at(metadata, pos + 2));
            require(pos <= metadata.len(), "truncated metadata")?;
        }
        b.extend(metadata);
        Ok(b)
    }
}

fn packet(tlv: &[u8], nonce: u64, lease: u64, seq: u32, op: u16, ranks: u16) -> [u8; 512] {
    let mut b = [0; 512];
    b[..4].copy_from_slice(b"OKV1");
    b[8..16].copy_from_slice(&nonce.to_le_bytes());
    b[16..24].copy_from_slice(&lease.to_le_bytes());
    b[24..28].copy_from_slice(&seq.to_le_bytes());
    b[28..30].copy_from_slice(&op.to_le_bytes());
    b[30..32].copy_from_slice(&(tlv.len() as u16).to_le_bytes());
    if matches!(op, COMMIT | STOP) {
        b[32..40].copy_from_slice(&(u64::MAX >> (64 - ranks)).to_le_bytes());
    }
    b[40..40 + tlv.len()].copy_from_slice(tlv);
    let code = crc(&b);
    b[4..8].copy_from_slice(&code.to_le_bytes());
    b
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Receipt {
    pub lease: u64,
    pub pages: u32,
    pub compute: u16,
    pub copy: u16,
    pub submissions: u32,
    pub state: u16,
}

fn receipt(raw: &[u8; 48], q: &[u8; 512], prior: Receipt, route: u16) -> io::Result<Receipt> {
    let word = |i: usize| u32::from_le_bytes(raw[i..i + 4].try_into().unwrap());
    require(
        &raw[..4] == b"OKVR"
            && word(44) == crc(&raw[..44])
            && raw[8..16] == q[8..16]
            && raw[24..28] == q[4..8]
            && u16_at(raw, 38) == route,
        "unrelated vGSP response",
    )?;
    let rc = word(4) as i32;
    if (-4095..0).contains(&rc) {
        return Err(io::Error::from_raw_os_error(-rc));
    }
    let r = Receipt {
        lease: u64::from_le_bytes(raw[16..24].try_into().unwrap()),
        pages: word(28),
        compute: u16_at(raw, 32),
        copy: u16_at(raw, 34),
        state: u16_at(raw, 36),
        submissions: word(40),
    };
    let op = u16_at(q, 28);
    require(
        rc == 0
            && r.state == [0, 1, 2, 2, 3, 4][op as usize]
            && r.pages == prior.pages
            && r.lease != 0
            && (prior.lease == 0 || prior.lease == r.lease)
            && r.compute >= prior.compute.max(1)
            && r.copy >= prior.copy.max(1)
            && r.submissions >= prior.submissions
            && (!matches!(op, PREPARE | COMMIT) || r.submissions == 0),
        "invalid lease",
    )?;
    Ok(r)
}

pub struct Device {
    file: File,
    route: u16,
}

impl Device {
    /// Fail closed. A damaged, disabled, inaccessible or rejected endpoint is not absence.
    pub fn host() -> io::Result<Self> {
        let number = fs::read_to_string("/sys/class/misc/vgsp-kv/dev")?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open("/dev/vgsp-kv")?;
        let m = file.metadata()?;
        let dev = format!("{}:{}", libc::major(m.rdev()), libc::minor(m.rdev()));
        require(
            m.file_type().is_char_device() && m.uid() == 0 && number.trim() == dev,
            "wrong device",
        )?;
        Ok(Self { file, route: 1 })
    }

    pub fn guest(bdf: &str) -> io::Result<Self> {
        require(
            bdf.len() == 12
                && bdf.bytes().enumerate().all(|(i, c)| match i {
                    4 | 7 => c == b':',
                    10 => c == b'.',
                    8 => c <= b'1' && c.is_ascii_digit(),
                    11 => (b'0'..=b'7').contains(&c),
                    _ => c.is_ascii_hexdigit() && !c.is_ascii_uppercase(),
                }),
            "invalid PCI BDF",
        )?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(format!("/sys/bus/pci/devices/{bdf}/config"))?;
        let mut cfg = [0; 256];
        file.read_exact_at(&mut cfg, 0)?;
        require(
            cfg[..4] == [0xde, 0x10, 0x12, 0x2e]
                && cfg[176..178] == [17, 192]
                && &cfg[192..200] == b"\x09\x00\x40\x01OKV1",
            "no virtual GPU capability",
        )?;
        file.try_lock()?;
        Ok(Self { file, route: 2 })
    }

    fn exchange(&mut self, q: &[u8; 512]) -> io::Result<[u8; 48]> {
        let mut r = [0; 48];
        if self.route == 1 {
            // SAFETY: fixed-size, initialized input, valid until the synchronous _IOW returns.
            if unsafe { libc::ioctl(self.file.as_raw_fd(), SUBMIT.into(), q.as_ptr()) } != 0 {
                return Err(io::Error::last_os_error());
            }
            require(self.file.read(&mut r)? == 48, "short receipt")?;
        } else {
            let write = |p, b: &[u8]| require(self.file.write_at(b, p)? == 4, "short PCI write");
            write(200, b"OKV1")?;
            for word in q.chunks_exact(4) {
                write(204, word)?;
            }
            write(200, &SUBMIT.to_le_bytes())?;
            require(self.file.read_at(&mut r, 208)? == 48, "short receipt")?;
        }
        Ok(r)
    }

    /// `agree` must fence the real distributed group for the given phase and scope.
    pub fn bind(
        self,
        session: Session,
        spans: &[(u64, u64)],
        metadata: &[u8],
        mut agree: impl FnMut(&str) -> io::Result<u64>,
    ) -> io::Result<Binding> {
        let pid = std::process::id();
        let tlv = session.tlv(spans, metadata, pid)?;
        let pages = spans.iter().map(|s| s.1 >> 12).sum::<u64>() as u32;
        let mut b = Binding {
            device: self,
            tlv,
            ranks: session.ranks,
            pid,
            seq: 0,
            last: Receipt {
                pages,
                ..Receipt::default()
            },
        };
        b.send(PREPARE)?;
        b.fence(agree(&format!("prepared:{}", b.device.route))?)?;
        b.send(COMMIT)?;
        b.fence(agree(&format!("committed:{}", b.device.route))?)?;
        Ok(b)
    }
}

pub struct Binding {
    device: Device,
    tlv: Vec<u8>,
    ranks: u16,
    pid: u32,
    seq: u32,
    last: Receipt,
}

impl Binding {
    fn fence(&self, mask: u64) -> io::Result<()> {
        require(
            mask == u64::MAX >> (64 - self.ranks),
            "incomplete TP barrier",
        )
    }

    fn send(&mut self, op: u16) -> io::Result<Receipt> {
        require(
            self.pid == std::process::id() && self.seq < u32::MAX,
            "inherited or exhausted lease",
        )?;
        let mut nonce = [0; 8];
        File::open("/dev/urandom")?.read_exact(&mut nonce)?;
        self.seq += 1;
        let q = packet(
            &self.tlv,
            u64::from_le_bytes(nonce).max(1),
            self.last.lease,
            self.seq,
            op,
            self.ranks,
        );
        let raw = self.device.exchange(&q)?;
        self.last = receipt(&raw, &q, self.last, self.device.route)?;
        Ok(self.last)
    }

    pub fn audit(&mut self) -> io::Result<Receipt> {
        require(self.last.state == 2, "inactive lease")?;
        self.send(AUDIT).inspect_err(|_| self.abort())
    }

    pub fn stop(mut self, agree: impl FnOnce(&str) -> io::Result<u64>) -> io::Result<Receipt> {
        self.audit()?;
        self.fence(agree("drained")?)?;
        self.send(STOP)
    }

    fn abort(&mut self) {
        if matches!(self.last.state, 1 | 2) {
            let _ = self.send(ABORT);
            self.last.state = 4;
        }
    }
}

impl Drop for Binding {
    fn drop(&mut self) {
        self.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_vector() {
        let s = Session {
            tenant_id: 11,
            agent_session_id: 22,
            logical_namespace: 33,
            epoch: 44,
            generation: 55,
            rank: 1,
            ranks: 2,
        };
        let t = s.tlv(&[(0x2_0000_0000, 4160749568)], &[], 101).unwrap();
        let q = packet(&t, 0xaabb_ccdd_0011_2233, 0, 1, PREPARE, 2);
        assert_eq!(&q[4..8], &0x3957_019fu32.to_le_bytes());
        let r = [
            79, 75, 86, 82, 0, 0, 0, 0, 51, 34, 17, 0, 221, 204, 187, 170, 9, 0, 0, 0, 0, 0, 0, 0,
            159, 1, 87, 57, 0, 128, 15, 0, 2, 0, 1, 0, 1, 0, 2, 0, 0, 0, 0, 0, 128, 215, 105, 44,
        ];
        let prior = Receipt {
            pages: 1015808,
            ..Receipt::default()
        };
        assert_eq!(receipt(&r, &q, prior, 2).unwrap().lease, 9);
        assert!(receipt(&r, &q, prior, 1).is_err());
        assert!(s.tlv(&[(4096, 8192), (8192, 4096)], &[], 1).is_err());
        assert!(s.tlv(&[(4096, 4096)], &[1, 246, 0, 0], 1).is_err());
    }
}
