/* SPDX-License-Identifier: BSD-3-Clause OR GPL-2.0 */
/*
 * vgsp_kv_isolation_abi.h - Versioned vGSP <-> vllm-fort Interface Contract (ABI v1)
 *
 * Canonical wire definitions shared between Open-IOV vgsp.ko (host vEP) and
 * vllm-fort (guest serving runtime). Both sides enforce compile-time layout
 * checks against this header.
 *
 * Dual-gated research interface (CONFIG_VFIO_VGSP_EXP_KV_ISOLATION +
 * vgsp_exp_kv_isolation=1). Design A keeps the guest GPU driver stock;
 * mailbox records are untrusted metadata that vGSP independently verifies
 * against observed GMMU page-directory roots and physical page ownership.
 */

#ifndef _VGSP_KV_ISOLATION_ABI_H_
#define _VGSP_KV_ISOLATION_ABI_H_

#ifdef __KERNEL__
#include <linux/types.h>
typedef u32 vgsp_kv_u32;
typedef u64 vgsp_kv_u64;
#else
#include <stdint.h>
typedef uint32_t vgsp_kv_u32;
typedef uint64_t vgsp_kv_u64;
#endif

#define VGSP_KV_ABI_VERSION		1u

/* Design A mailbox magics (little-endian ASCII 'OIVH' and 'OIV1'). */
#define VGSP_KV_MAILBOX_HDR_MAGIC	0x4f495648u
#define VGSP_KV_MAILBOX_REC_MAGIC	0x4f495631u

/* Design A mailbox record types. */
#define VGSP_KV_REC_BIND		1u
#define VGSP_KV_REC_TAG_RANGE		2u
#define VGSP_KV_REC_UNTAG_RANGE		3u
#define VGSP_KV_REC_SHARE		4u /* reserved for M7; refused in v1 */
#define VGSP_KV_REC_RETIRE		5u
#define VGSP_KV_REC_QUARANTINE		6u

/* Access mask bits (0 is invalid on TAG_RANGE). */
#define VGSP_KV_ACCESS_READ		(1u << 0)
#define VGSP_KV_ACCESS_WRITE		(1u << 1)

/* Record flag bits. */
#define VGSP_KV_FLAG_SHARED		(1u << 0)
#define VGSP_KV_FLAG_EVICTABLE		(1u << 1)
#define VGSP_KV_FLAG_PINNED		(1u << 2)
#define VGSP_KV_FLAG_KV_BLOCK		(1u << 3)
#define VGSP_KV_FLAG_BLOCK_TABLE	(1u << 4)
#define VGSP_KV_FLAG_SCRUBBED		(1u << 5)
#define VGSP_KV_FLAG_BARRIER_OK		(1u << 6)
#define VGSP_KV_FLAG_INVAL_OK		(1u << 7)

/* Reserved Design B RM Control IDs (post-1.0 research; inactive in Design A). */
#define VGSP_KV_CTRL_TENANT_BIND	0x90f10120u
#define VGSP_KV_CTRL_TENANT_TAG_RANGE	0x90f10121u
#define VGSP_KV_CTRL_TENANT_UNTAG_RANGE	0x90f10122u
#define VGSP_KV_CTRL_TENANT_SHARE	0x90f10123u
#define VGSP_KV_CTRL_AGENT_CHANNEL_BIND	0x90f10124u
#define VGSP_KV_CTRL_TAG_QUERY		0x90f10125u

/* GMMU PTE format selectors (VER2 vs VER3 bit meanings differ). */
#define VGSP_KV_GMMU_FMT_VER2		2u /* Turing / Ampere / Ada */
#define VGSP_KV_GMMU_FMT_VER3		3u /* Blackwell / GB10 / GB202 */

/* Aperture codes common to VER2 and VER3 bits [2:1]. */
#define VGSP_KV_AP_VIDMEM		0u
#define VGSP_KV_AP_PEER			1u
#define VGSP_KV_AP_SYS_COH		2u
#define VGSP_KV_AP_SYS_NCOH		3u

/* Lifecycle states for a tenant pool / physical page set. */
#define VGSP_KV_STATE_FREE		0u
#define VGSP_KV_STATE_ACTIVE		1u
#define VGSP_KV_STATE_STOP_ADMISSION	2u
#define VGSP_KV_STATE_DRAINING		3u
#define VGSP_KV_STATE_UNMAPPED		4u
#define VGSP_KV_STATE_SCRUBBED		5u
#define VGSP_KV_STATE_QUARANTINED	6u

/* Policy decision / rejection codes (0 = allowed, negative = fail-closed). */
#define VGSP_KV_OK			0
#define VGSP_KV_ERR_INVAL		(-22)  /* -EINVAL */
#define VGSP_KV_ERR_UNDECLARED		(-13)  /* -EACCES: no owner binding */
#define VGSP_KV_ERR_STALE_GEN		(-116) /* -ESTALE: generation mismatch */
#define VGSP_KV_ERR_ROOT_COLLISION	(-17)  /* -EEXIST: two tenants, one PDB */
#define VGSP_KV_ERR_CROSS_TENANT_PA	(-1)   /* -EPERM: foreign physical page */
#define VGSP_KV_ERR_QUARANTINED		(-16)  /* -EBUSY: page/pool quarantined */
#define VGSP_KV_ERR_SHARE_DISABLED	(-95)  /* -EOPNOTSUPP: M7 RO unproved */
#define VGSP_KV_ERR_BAD_CRC		(-74)  /* -EBADMSG: mailbox CRC fail */
#define VGSP_KV_ERR_BAD_SEQ		(-71)  /* -EPROTO: non-monotonic seq */
#define VGSP_KV_ERR_CAPACITY		(-28)  /* -ENOSPC: table full */

/*
 * Design A Mailbox Header (64 bytes, little-endian, zero implicit padding).
 * Placed at byte offset 0 of a guest-allocated, host-readable mailbox page.
 */
struct vgsp_kv_mailbox_header {
	vgsp_kv_u32 magic;		/* 0x00: VGSP_KV_MAILBOX_HDR_MAGIC */
	vgsp_kv_u32 abi_version;	/* 0x04: VGSP_KV_ABI_VERSION (1) */
	vgsp_kv_u32 ring_capacity;	/* 0x08: number of 80-byte slots */
	vgsp_kv_u32 record_size;	/* 0x0c: must equal 80 */
	vgsp_kv_u64 producer_seq;	/* 0x10: latest written seq */
	vgsp_kv_u64 consumer_seq;	/* 0x18: latest verified seq */
	vgsp_kv_u64 tenant_id;		/* 0x20: owning tenant (>0) */
	vgsp_kv_u64 worker_id;		/* 0x28: owning worker */
	vgsp_kv_u64 generation;		/* 0x30: current generation (>0) */
	vgsp_kv_u32 flags;		/* 0x38: reserved (0 in v1) */
	vgsp_kv_u32 crc32;		/* 0x3c: IEEE 802.3 CRC32 (crc32=0) */
};

/*
 * Design A Mailbox Record (80 bytes, little-endian, zero implicit padding).
 * Carries metadata published by vllm-fort for independent vGSP verification.
 */
struct vgsp_kv_mailbox_record {
	vgsp_kv_u32 magic;		/* 0x00: VGSP_KV_MAILBOX_REC_MAGIC */
	vgsp_kv_u32 record_type;	/* 0x04: VGSP_KV_REC_* */
	vgsp_kv_u64 seq;		/* 0x08: strictly monotonic (>0) */
	vgsp_kv_u64 tenant_id;		/* 0x10: VM-scoped tenant ID (>0) */
	vgsp_kv_u64 worker_id;		/* 0x18: worker/agent ID */
	vgsp_kv_u64 generation;		/* 0x20: ownership generation (>0) */
	vgsp_kv_u64 gpu_va;		/* 0x28: page/VMM-aligned GPU VA */
	vgsp_kv_u64 size;		/* 0x30: range length in bytes */
	vgsp_kv_u32 access;		/* 0x38: VGSP_KV_ACCESS_* */
	vgsp_kv_u32 flags;		/* 0x3c: VGSP_KV_FLAG_* */
	vgsp_kv_u64 tag_cookie;		/* 0x40: opaque allocator cookie */
	vgsp_kv_u32 abi_version;	/* 0x48: VGSP_KV_ABI_VERSION (1) */
	vgsp_kv_u32 crc32;		/* 0x4c: IEEE 802.3 CRC32 (crc32=0) */
};

/* Architecture-aware decoded GMMU leaf PTE view. */
struct vgsp_kv_pte_decoded {
	vgsp_kv_u32 fmt;		/* VGSP_KV_GMMU_FMT_VER2 or VER3 */
	vgsp_kv_u32 valid;		/* bit 0 */
	vgsp_kv_u32 aperture;		/* bits [2:1] */
	vgsp_kv_u32 kind;		/* VER2 [63:56], VER3 [11:8] */
	vgsp_kv_u32 ver2_volatile;	/* VER2 bit 3 only */
	vgsp_kv_u32 ver2_encrypted;	/* VER2 bit 4 only */
	vgsp_kv_u32 ver2_privilege;	/* VER2 bit 5 only */
	vgsp_kv_u32 ver2_read_only;	/* VER2 bit 6 only (NOT portable!) */
	vgsp_kv_u32 ver2_atomic_disable;/* VER2 bit 7 only */
	vgsp_kv_u32 ver3_pcf;		/* VER3 bits [7:3] page control field */
	vgsp_kv_u32 ro_enforced_proven;	/* 0 until M7 proves HW RO fault */
	vgsp_kv_u32 reserved;
	vgsp_kv_u64 phys_addr;		/* 4 KiB-aligned PA / SMMU IOVA */
};

/* Observability & teardown accounting counters. */
struct vgsp_kv_iso_stats {
	vgsp_kv_u64 active_bindings;
	vgsp_kv_u64 distinct_pdb_roots;
	vgsp_kv_u64 active_ranges;
	vgsp_kv_u64 owned_pages;
	vgsp_kv_u64 quarantined_pages;
	vgsp_kv_u64 retirements_started;
	vgsp_kv_u64 retirements_completed;
	vgsp_kv_u64 scrubs_completed;
	vgsp_kv_u64 mailbox_records_ok;
	vgsp_kv_u64 mailbox_crc_errors;
	vgsp_kv_u64 mailbox_seq_errors;
	vgsp_kv_u64 root_collision_rejects;
	vgsp_kv_u64 cross_tenant_pa_rejects;
	vgsp_kv_u64 quarantine_rejects;
	vgsp_kv_u64 undeclared_rejects;
	vgsp_kv_u64 stale_gen_rejects;
	vgsp_kv_u64 share_rejects;
	vgsp_kv_u64 barrier_incomplete_quarantines;
	vgsp_kv_u64 dispatch_checks_ok;
	vgsp_kv_u64 pte_checks_ok;
};

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(struct vgsp_kv_mailbox_header) == 64u,
	       "vgsp_kv_mailbox_header ABI v1 must be 64 bytes");
_Static_assert(sizeof(struct vgsp_kv_mailbox_record) == 80u,
	       "vgsp_kv_mailbox_record ABI v1 must be 80 bytes");
#endif

#endif /* _VGSP_KV_ISOLATION_ABI_H_ */
