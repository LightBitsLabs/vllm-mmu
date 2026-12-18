/* SPDX-License-Identifier: BSD-3-Clause */
/*
 * vllm_fort_core.h - Portable ABI v1 helpers shared by vllm-fort C components
 *                    (worker, ABI contract test).
 */

#ifndef _VLLM_FORT_CORE_H_
#define _VLLM_FORT_CORE_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "vllm_fort_vgsp_abi.h"

static inline uint32_t vf_crc32_ieee(const void *data, size_t len)
{
	const unsigned char *p = (const unsigned char *)data;
	uint32_t crc = 0xffffffffu;
	size_t i;

	for (i = 0; i < len; i++) {
		unsigned int b;

		crc ^= (uint32_t)p[i];
		for (b = 0; b < 8u; b++)
			crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
	}
	return ~crc;
}

static inline uint32_t
vf_mailbox_record_crc(const struct vgsp_kv_mailbox_record *rec)
{
	struct vgsp_kv_mailbox_record tmp = *rec;

	tmp.crc32 = 0u;
	return vf_crc32_ieee(&tmp, sizeof(tmp));
}

static inline uint32_t
vf_mailbox_header_crc(const struct vgsp_kv_mailbox_header *hdr)
{
	struct vgsp_kv_mailbox_header tmp = *hdr;

	tmp.crc32 = 0u;
	return vf_crc32_ieee(&tmp, sizeof(tmp));
}

static inline int
vf_mailbox_record_validate(const struct vgsp_kv_mailbox_record *rec)
{
	if (!rec)
		return VGSP_KV_ERR_INVAL;
	if (rec->magic != VGSP_KV_MAILBOX_REC_MAGIC ||
	    rec->abi_version != VGSP_KV_ABI_VERSION)
		return VGSP_KV_ERR_INVAL;
	if (vf_mailbox_record_crc(rec) != rec->crc32)
		return VGSP_KV_ERR_BAD_CRC;
	if (!rec->seq || !rec->tenant_id || !rec->generation)
		return VGSP_KV_ERR_INVAL;
	if (rec->record_type == VGSP_KV_REC_SHARE ||
	    (rec->flags & VGSP_KV_FLAG_SHARED))
		return VGSP_KV_ERR_SHARE_DISABLED;
	return VGSP_KV_OK;
}

static inline void vf_mailbox_record_finalize(struct vgsp_kv_mailbox_record *rec)
{
	rec->magic = VGSP_KV_MAILBOX_REC_MAGIC;
	rec->abi_version = VGSP_KV_ABI_VERSION;
	rec->crc32 = 0u;
	rec->crc32 = vf_mailbox_record_crc(rec);
}

static inline void vf_mailbox_header_finalize(struct vgsp_kv_mailbox_header *hdr)
{
	hdr->magic = VGSP_KV_MAILBOX_HDR_MAGIC;
	hdr->abi_version = VGSP_KV_ABI_VERSION;
	hdr->record_size = sizeof(struct vgsp_kv_mailbox_record);
	hdr->crc32 = 0u;
	hdr->crc32 = vf_mailbox_header_crc(hdr);
}

#endif /* _VLLM_FORT_CORE_H_ */
