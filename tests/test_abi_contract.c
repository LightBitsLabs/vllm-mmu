/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Self-contained ABI v1 contract assertions for vllm-fort.
 */
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "vllm_fort_vgsp_abi.h"
#include "vllm_fort_core.h"

static void dump_summary(void)
{
	printf("{\"hdr_size\":%zu,\"rec_size\":%zu,"
	       "\"hdr_crc_off\":%zu,\"rec_fields\":{"
	       "\"magic\":%zu,\"record_type\":%zu,\"seq\":%zu,"
	       "\"tenant_id\":%zu,\"worker_id\":%zu,\"generation\":%zu,"
	       "\"gpu_va\":%zu,\"size\":%zu,\"access\":%zu,\"flags\":%zu,"
	       "\"tag_cookie\":%zu,\"abi_version\":%zu,\"crc32\":%zu},"
	       "\"abi_version\":%u,"
	       "\"hdr_magic\":%u,\"rec_magic\":%u,"
	       "\"rec_bind\":%u,\"rec_tag\":%u,\"rec_untag\":%u,"
	       "\"rec_share\":%u,\"rec_retire\":%u,\"rec_quarantine\":%u,"
	       "\"access_read\":%u,\"access_write\":%u,"
	       "\"flag_kv_block\":%u,\"flag_block_table\":%u,"
	       "\"flag_scrubbed\":%u,\"flag_barrier_ok\":%u,\"flag_inval_ok\":%u,"
	       "\"err_undeclared\":%d,\"err_stale_gen\":%d,"
	       "\"err_root_collision\":%d,\"err_cross_tenant_pa\":%d,"
	       "\"err_quarantined\":%d,\"err_share_disabled\":%d,"
	       "\"err_bad_crc\":%d,\"err_bad_seq\":%d,"
	       "\"fmt_ver2\":%u,\"fmt_ver3\":%u}\n",
	       sizeof(struct vgsp_kv_mailbox_header),
	       sizeof(struct vgsp_kv_mailbox_record),
	       offsetof(struct vgsp_kv_mailbox_header, crc32),
	       offsetof(struct vgsp_kv_mailbox_record, magic),
	       offsetof(struct vgsp_kv_mailbox_record, record_type),
	       offsetof(struct vgsp_kv_mailbox_record, seq),
	       offsetof(struct vgsp_kv_mailbox_record, tenant_id),
	       offsetof(struct vgsp_kv_mailbox_record, worker_id),
	       offsetof(struct vgsp_kv_mailbox_record, generation),
	       offsetof(struct vgsp_kv_mailbox_record, gpu_va),
	       offsetof(struct vgsp_kv_mailbox_record, size),
	       offsetof(struct vgsp_kv_mailbox_record, access),
	       offsetof(struct vgsp_kv_mailbox_record, flags),
	       offsetof(struct vgsp_kv_mailbox_record, tag_cookie),
	       offsetof(struct vgsp_kv_mailbox_record, abi_version),
	       offsetof(struct vgsp_kv_mailbox_record, crc32),
	       VGSP_KV_ABI_VERSION,
	       VGSP_KV_MAILBOX_HDR_MAGIC, VGSP_KV_MAILBOX_REC_MAGIC,
	       VGSP_KV_REC_BIND, VGSP_KV_REC_TAG_RANGE,
	       VGSP_KV_REC_UNTAG_RANGE, VGSP_KV_REC_SHARE,
	       VGSP_KV_REC_RETIRE, VGSP_KV_REC_QUARANTINE,
	       VGSP_KV_ACCESS_READ, VGSP_KV_ACCESS_WRITE,
	       VGSP_KV_FLAG_KV_BLOCK, VGSP_KV_FLAG_BLOCK_TABLE,
	       VGSP_KV_FLAG_SCRUBBED, VGSP_KV_FLAG_BARRIER_OK,
	       VGSP_KV_FLAG_INVAL_OK,
	       VGSP_KV_ERR_UNDECLARED, VGSP_KV_ERR_STALE_GEN,
	       VGSP_KV_ERR_ROOT_COLLISION, VGSP_KV_ERR_CROSS_TENANT_PA,
	       VGSP_KV_ERR_QUARANTINED, VGSP_KV_ERR_SHARE_DISABLED,
	       VGSP_KV_ERR_BAD_CRC, VGSP_KV_ERR_BAD_SEQ,
	       VGSP_KV_GMMU_FMT_VER2, VGSP_KV_GMMU_FMT_VER3);
}

int main(int argc, char **argv)
{
	struct vgsp_kv_mailbox_record rec;
	struct vgsp_kv_mailbox_header hdr;

	if (argc > 1 && !strcmp(argv[1], "--dump")) {
		dump_summary();
		return 0;
	}

	assert(sizeof(struct vgsp_kv_mailbox_header) == 64u);
	assert(sizeof(struct vgsp_kv_mailbox_record) == 80u);
	assert(offsetof(struct vgsp_kv_mailbox_header, magic) == 0x00u);
	assert(offsetof(struct vgsp_kv_mailbox_header, abi_version) == 0x04u);
	assert(offsetof(struct vgsp_kv_mailbox_header, ring_capacity) == 0x08u);
	assert(offsetof(struct vgsp_kv_mailbox_header, record_size) == 0x0cu);
	assert(offsetof(struct vgsp_kv_mailbox_header, producer_seq) == 0x10u);
	assert(offsetof(struct vgsp_kv_mailbox_header, consumer_seq) == 0x18u);
	assert(offsetof(struct vgsp_kv_mailbox_header, tenant_id) == 0x20u);
	assert(offsetof(struct vgsp_kv_mailbox_header, worker_id) == 0x28u);
	assert(offsetof(struct vgsp_kv_mailbox_header, generation) == 0x30u);
	assert(offsetof(struct vgsp_kv_mailbox_header, flags) == 0x38u);
	assert(offsetof(struct vgsp_kv_mailbox_header, crc32) == 0x3cu);

	assert(offsetof(struct vgsp_kv_mailbox_record, magic) == 0x00u);
	assert(offsetof(struct vgsp_kv_mailbox_record, record_type) == 0x04u);
	assert(offsetof(struct vgsp_kv_mailbox_record, seq) == 0x08u);
	assert(offsetof(struct vgsp_kv_mailbox_record, tenant_id) == 0x10u);
	assert(offsetof(struct vgsp_kv_mailbox_record, worker_id) == 0x18u);
	assert(offsetof(struct vgsp_kv_mailbox_record, generation) == 0x20u);
	assert(offsetof(struct vgsp_kv_mailbox_record, gpu_va) == 0x28u);
	assert(offsetof(struct vgsp_kv_mailbox_record, size) == 0x30u);
	assert(offsetof(struct vgsp_kv_mailbox_record, access) == 0x38u);
	assert(offsetof(struct vgsp_kv_mailbox_record, flags) == 0x3cu);
	assert(offsetof(struct vgsp_kv_mailbox_record, tag_cookie) == 0x40u);
	assert(offsetof(struct vgsp_kv_mailbox_record, abi_version) == 0x48u);
	assert(offsetof(struct vgsp_kv_mailbox_record, crc32) == 0x4cu);

	assert(vf_crc32_ieee("123456789", 9u) == 0xcbf43926u);

	memset(&hdr, 0, sizeof(hdr));
	hdr.ring_capacity = 64u;
	hdr.producer_seq = 2u;
	hdr.tenant_id = 7u;
	hdr.worker_id = 1u;
	hdr.generation = 3u;
	vf_mailbox_header_finalize(&hdr);
	assert(hdr.magic == VGSP_KV_MAILBOX_HDR_MAGIC);
	assert(hdr.abi_version == VGSP_KV_ABI_VERSION);
	assert(hdr.record_size == 80u);
	assert(hdr.crc32 == vf_mailbox_header_crc(&hdr));

	memset(&rec, 0, sizeof(rec));
	rec.record_type = VGSP_KV_REC_BIND;
	rec.seq = 1u;
	rec.tenant_id = 7u;
	rec.worker_id = 1u;
	rec.generation = 3u;
	vf_mailbox_record_finalize(&rec);
	assert(vf_mailbox_record_validate(&rec) == VGSP_KV_OK);

	rec.crc32 ^= 1u;
	assert(vf_mailbox_record_validate(&rec) == VGSP_KV_ERR_BAD_CRC);
	rec.crc32 ^= 1u;

	rec.record_type = VGSP_KV_REC_SHARE;
	vf_mailbox_record_finalize(&rec);
	assert(vf_mailbox_record_validate(&rec) == VGSP_KV_ERR_SHARE_DISABLED);

	rec.record_type = VGSP_KV_REC_TAG_RANGE;
	rec.flags = VGSP_KV_FLAG_SHARED;
	vf_mailbox_record_finalize(&rec);
	assert(vf_mailbox_record_validate(&rec) == VGSP_KV_ERR_SHARE_DISABLED);

	printf("[PASS] vllm-fort ABI v1 layout, offsets, constants, CRC32, share refusal\n");
	return 0;
}
