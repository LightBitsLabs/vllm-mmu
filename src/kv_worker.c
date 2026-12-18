// SPDX-License-Identifier: BSD-3-Clause
/*
 * kv_worker.c - vllm-fort tenant-local CUDA VMM KV PagedAttention worker.
 *
 * Uses only the CUDA driver API (dlopen libcuda.so.1) + embedded PTX so the
 * binary needs no CUDA headers or runtime linkage. One process = one CUDA
 * context = one independently verified GPU address space per tenant/rank.
 *
 * Modes:
 *   probe         device/granularity query
 *   decode        VMM tenant-local KV pool + PagedAttention decode + timings
 *   vuln-shared   demonstrates cross-tenant read/write inside ONE context
 *   attack-read   attempt foreign-VA read from this isolated context
 *   attack-write  attempt foreign-VA write from this isolated context
 *   scrub-retire  fill marker, sync, scrub to zero, verify, unmap/release
 *   scrub-scan    map pool at --va-base and count former owner markers
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "vllm_fort_core.h"
#include "../build/paged_attn_ptx.h"

/* ---- Minimal CUDA driver API (layout verified against CUDA 12 cuda.h) --- */
typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef unsigned long long CUmemGenericAllocationHandle;

#define CUDA_SUCCESS 0
#define CU_MEM_ALLOCATION_TYPE_PINNED 1
#define CU_MEM_HANDLE_TYPE_NONE 0
#define CU_MEM_LOCATION_TYPE_DEVICE 1
#define CU_MEM_ACCESS_FLAGS_PROT_READWRITE 3
#define CU_MEM_ALLOC_GRANULARITY_MINIMUM 0

typedef struct {
	int type;
	int id;
} CUmemLocation;

typedef struct {
	int type;
	int requestedHandleTypes;
	CUmemLocation location;
	void *win32HandleMetaData;
	struct {
		unsigned char compressionType;
		unsigned char gpuDirectRDMACapable;
		unsigned short usage;
		unsigned char reserved[4];
	} allocFlags;
} CUmemAllocationProp;

typedef struct {
	CUmemLocation location;
	int flags;
} CUmemAccessDesc;

_Static_assert(sizeof(CUmemAllocationProp) == 32u, "CUmemAllocationProp");
_Static_assert(sizeof(CUmemLocation) == 8u, "CUmemLocation");
_Static_assert(sizeof(CUmemAccessDesc) == 12u, "CUmemAccessDesc");

typedef struct {
	void *lib;
	CUdevice dev;
	CUcontext ctx;
	CUmodule mod;
	CUfunction fn_decode;
	CUfunction fn_probe_read;
	CUfunction fn_probe_write;
	CUfunction fn_fill_marker;
	CUfunction fn_scan_marker;
	size_t min_granularity;

	CUresult (*cuInit)(unsigned int);
	CUresult (*cuDeviceGet)(CUdevice *, int);
	CUresult (*cuDeviceGetName)(char *, int, CUdevice);
	CUresult (*cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
	CUresult (*cuCtxDestroy)(CUcontext);
	CUresult (*cuCtxSynchronize)(void);
	CUresult (*cuMemGetInfo)(size_t *, size_t *);
	CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
	CUresult (*cuMemFree)(CUdeviceptr);
	CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
	CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
	CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, size_t);
	CUresult (*cuMemGetAllocationGranularity)(size_t *,
						  const CUmemAllocationProp *,
						  int);
	CUresult (*cuMemCreate)(CUmemGenericAllocationHandle *, size_t,
				const CUmemAllocationProp *,
				unsigned long long);
	CUresult (*cuMemAddressReserve)(CUdeviceptr *, size_t, size_t,
					CUdeviceptr, unsigned long long);
	CUresult (*cuMemAddressFree)(CUdeviceptr, size_t);
	CUresult (*cuMemMap)(CUdeviceptr, size_t, size_t,
			     CUmemGenericAllocationHandle,
			     unsigned long long);
	CUresult (*cuMemUnmap)(CUdeviceptr, size_t);
	CUresult (*cuMemRelease)(CUmemGenericAllocationHandle);
	CUresult (*cuMemSetAccess)(CUdeviceptr, size_t,
				   const CUmemAccessDesc *, size_t);
	CUresult (*cuModuleLoadData)(CUmodule *, const void *);
	CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
	CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int,
				   unsigned int, unsigned int, unsigned int,
				   unsigned int, unsigned int, void *, void **,
				   void **);
	CUresult (*cuGetErrorName)(CUresult, const char **);
	CUresult (*cuGetErrorString)(CUresult, const char **);
} gpu_t;

#define MAX_CHUNKS 16

typedef struct {
	CUdeviceptr base;
	CUdeviceptr requested_base;
	size_t total_size;
	size_t gran;
	int nchunks;
	size_t chunk_size;
	CUmemGenericAllocationHandle handles[MAX_CHUNKS];
	double map_us;
} vmm_pool_t;

typedef struct {
	const char *mode;
	uint64_t tenant_id;
	uint64_t worker_id;
	uint64_t generation;
	uint64_t other_tenant_id;
	uint64_t va_base_hint;
	uint64_t marker;
	uint64_t foreign_va;
	uint64_t tag_cookie;
	uint32_t num_blocks;
	uint32_t block_size;
	uint32_t head_dim;
	uint32_t seq_len;
	uint32_t num_seqs;
	uint32_t iters;
	uint32_t chunks;
	uint32_t probe_n;
	size_t chunk_bytes;
	bool alloc_plain;
	uint32_t steps;
	uint32_t max_seqs;
	uint32_t request_len;
	uint32_t num_requests;
	uint32_t k_repeats;
	uint32_t inner_iters;
	const char *mailbox_path;
	const char *json_path;
} opts_t;

static uint64_t now_ns(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b)
{
	const double da = *(const double *)a;
	const double db = *(const double *)b;

	return (da > db) - (da < db);
}

static const char *cuda_err_name(gpu_t *g, CUresult rc)
{
	const char *name = NULL;

	if (g && g->cuGetErrorName)
		g->cuGetErrorName(rc, &name);
	return name ? name : "CUDA_ERROR_UNKNOWN";
}

static const char *cuda_err_string(gpu_t *g, CUresult rc)
{
	const char *str = NULL;

	if (g && g->cuGetErrorString)
		g->cuGetErrorString(rc, &str);
	return str ? str : "";
}

static void *need_sym(void *h, const char *a, const char *b)
{
	void *p = dlsym(h, a);

	if (!p && b)
		p = dlsym(h, b);
	return p;
}

#define LOAD_REQ(field, sym) do { \
	void *p_ = need_sym(lib, sym, NULL); \
	if (!p_) { fprintf(stderr, "missing %s\n", sym); goto err; } \
	memcpy(&g->field, &p_, sizeof(p_)); \
} while (0)

#define LOAD_ANY(field, sym1, sym2) do { \
	void *p_ = need_sym(lib, sym1, sym2); \
	if (!p_) { fprintf(stderr, "missing %s/%s\n", sym1, sym2); goto err; } \
	memcpy(&g->field, &p_, sizeof(p_)); \
} while (0)

static int gpu_init(gpu_t *g)
{
	void *lib;
	void *p;
	CUmemAllocationProp prop;
	CUresult rc;

	memset(g, 0, sizeof(*g));
	lib = dlopen("libcuda.so.1", RTLD_NOW);
	if (!lib)
		lib = dlopen("libcuda.so", RTLD_NOW);
	if (!lib) {
		fprintf(stderr, "dlopen libcuda failed: %s\n", dlerror());
		return -1;
	}
	g->lib = lib;

	LOAD_REQ(cuInit, "cuInit");
	LOAD_REQ(cuDeviceGet, "cuDeviceGet");
	LOAD_REQ(cuDeviceGetName, "cuDeviceGetName");
	LOAD_ANY(cuCtxCreate, "cuCtxCreate_v2", "cuCtxCreate");
	LOAD_ANY(cuCtxDestroy, "cuCtxDestroy_v2", "cuCtxDestroy");
	LOAD_REQ(cuCtxSynchronize, "cuCtxSynchronize");
	LOAD_ANY(cuMemGetInfo, "cuMemGetInfo_v2", "cuMemGetInfo");
	LOAD_ANY(cuMemAlloc, "cuMemAlloc_v2", "cuMemAlloc");
	LOAD_ANY(cuMemFree, "cuMemFree_v2", "cuMemFree");
	LOAD_ANY(cuMemcpyHtoD, "cuMemcpyHtoD_v2", "cuMemcpyHtoD");
	LOAD_ANY(cuMemcpyDtoH, "cuMemcpyDtoH_v2", "cuMemcpyDtoH");
	LOAD_ANY(cuMemsetD8, "cuMemsetD8_v2", "cuMemsetD8");
	LOAD_REQ(cuMemGetAllocationGranularity, "cuMemGetAllocationGranularity");
	LOAD_REQ(cuMemCreate, "cuMemCreate");
	LOAD_REQ(cuMemAddressReserve, "cuMemAddressReserve");
	LOAD_REQ(cuMemAddressFree, "cuMemAddressFree");
	LOAD_REQ(cuMemMap, "cuMemMap");
	LOAD_REQ(cuMemUnmap, "cuMemUnmap");
	LOAD_REQ(cuMemRelease, "cuMemRelease");
	LOAD_REQ(cuMemSetAccess, "cuMemSetAccess");
	LOAD_REQ(cuModuleLoadData, "cuModuleLoadData");
	LOAD_REQ(cuModuleGetFunction, "cuModuleGetFunction");
	LOAD_REQ(cuLaunchKernel, "cuLaunchKernel");
	p = need_sym(lib, "cuGetErrorName", NULL);
	memcpy(&g->cuGetErrorName, &p, sizeof(p));
	p = need_sym(lib, "cuGetErrorString", NULL);
	memcpy(&g->cuGetErrorString, &p, sizeof(p));

	rc = g->cuInit(0);
	if (rc != CUDA_SUCCESS) {
		fprintf(stderr, "cuInit failed: %d\n", rc);
		return -1;
	}
	rc = g->cuDeviceGet(&g->dev, 0);
	if (rc != CUDA_SUCCESS) {
		fprintf(stderr, "cuDeviceGet failed: %d\n", rc);
		return -1;
	}
	rc = g->cuCtxCreate(&g->ctx, 0, g->dev);
	if (rc != CUDA_SUCCESS) {
		fprintf(stderr, "cuCtxCreate failed: %d\n", rc);
		return -1;
	}
	rc = g->cuModuleLoadData(&g->mod, VLLM_FORT_PTX_SRC);
	if (rc != CUDA_SUCCESS) {
		fprintf(stderr, "cuModuleLoadData failed: %d (%s)\n", rc,
			cuda_err_name(g, rc));
		return -1;
	}
#define GET_FN(var, name) do { \
	rc = g->cuModuleGetFunction(&g->var, g->mod, name); \
	if (rc != CUDA_SUCCESS) { \
		fprintf(stderr, "cuModuleGetFunction(%s) failed: %d\n", name, rc); \
		return -1; \
	} \
} while (0)
	GET_FN(fn_decode, "pa_decode_kernel");
	GET_FN(fn_probe_read, "probe_read_kernel");
	GET_FN(fn_probe_write, "probe_write_kernel");
	GET_FN(fn_fill_marker, "fill_marker_kernel");
	GET_FN(fn_scan_marker, "scan_marker_kernel");
#undef GET_FN

	memset(&prop, 0, sizeof(prop));
	prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
	prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
	prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
	prop.location.id = g->dev;
	rc = g->cuMemGetAllocationGranularity(&g->min_granularity, &prop,
					      CU_MEM_ALLOC_GRANULARITY_MINIMUM);
	if (rc != CUDA_SUCCESS) {
		fprintf(stderr, "cuMemGetAllocationGranularity failed: %d\n", rc);
		return -1;
	}
	return 0;
err:
	dlclose(lib);
	g->lib = NULL;
	return -1;
}

static void gpu_fini(gpu_t *g)
{
	if (g->ctx && g->cuCtxDestroy)
		g->cuCtxDestroy(g->ctx);
	if (g->lib)
		dlclose(g->lib);
	memset(g, 0, sizeof(*g));
}

static uint64_t deterministic_va_base(uint64_t tenant_id)
{
	/* 32 TiB region, 64 GiB stride per tenant (fits Turing 49-bit VA). */
	return 0x200000000000ULL + ((tenant_id & 0x3ffULL) * 0x1000000000ULL);
}

static size_t round_up_size(size_t v, size_t align)
{
	return (v + align - 1u) & ~(align - 1u);
}

static int pool_create(gpu_t *g, const opts_t *o, uint64_t tenant_id,
		       vmm_pool_t *p, char *err, size_t errlen)
{
	CUmemAllocationProp prop;
	CUmemAccessDesc ad;
	CUdeviceptr req_base;
	size_t chunk_size, total, gran;
	int i, rc;
	uint64_t t0, t1;

	memset(p, 0, sizeof(*p));
	gran = g->min_granularity;
	chunk_size = o->chunk_bytes ? o->chunk_bytes : gran;
	if (chunk_size < gran)
		chunk_size = gran;
	chunk_size = round_up_size(chunk_size, gran);
	if (o->chunks < 1u || o->chunks > MAX_CHUNKS) {
		snprintf(err, errlen, "chunks out of range (1..%d)", MAX_CHUNKS);
		return -1;
	}
	total = chunk_size * (size_t)o->chunks;
	req_base = o->va_base_hint ? o->va_base_hint :
		   deterministic_va_base(tenant_id);
	req_base = (CUdeviceptr)round_up_size((size_t)req_base, gran);

	memset(&prop, 0, sizeof(prop));
	prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
	prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
	prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
	prop.location.id = g->dev;

	t0 = now_ns();
	rc = g->cuMemAddressReserve(&p->base, total, gran, req_base, 0);
	if (rc != CUDA_SUCCESS) {
		snprintf(err, errlen,
			 "cuMemAddressReserve total=%zu hint=0x%llx rc=%d (%s)",
			 total, (unsigned long long)req_base, rc,
			 cuda_err_name(g, rc));
		return -1;
	}
	p->requested_base = req_base;
	p->total_size = total;
	p->gran = gran;
	p->nchunks = (int)o->chunks;
	p->chunk_size = chunk_size;

	for (i = 0; i < p->nchunks; i++) {
		rc = g->cuMemCreate(&p->handles[i], chunk_size, &prop, 0);
		if (rc != CUDA_SUCCESS) {
			snprintf(err, errlen,
				 "cuMemCreate chunk=%d size=%zu rc=%d (%s)",
				 i, chunk_size, rc, cuda_err_name(g, rc));
			goto fail;
		}
		rc = g->cuMemMap(p->base + (CUdeviceptr)i * chunk_size,
				 chunk_size, 0, p->handles[i], 0);
		if (rc != CUDA_SUCCESS) {
			snprintf(err, errlen, "cuMemMap chunk=%d rc=%d (%s)",
				 i, rc, cuda_err_name(g, rc));
			g->cuMemRelease(p->handles[i]);
			p->handles[i] = 0;
			goto fail;
		}
	}

	memset(&ad, 0, sizeof(ad));
	ad.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
	ad.location.id = g->dev;
	ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
	rc = g->cuMemSetAccess(p->base, total, &ad, 1);
	if (rc != CUDA_SUCCESS) {
		snprintf(err, errlen, "cuMemSetAccess rc=%d (%s)",
			 rc, cuda_err_name(g, rc));
		goto fail;
	}
	t1 = now_ns();
	p->map_us = (double)(t1 - t0) / 1000.0;
	return 0;
fail:
	for (i = 0; i < p->nchunks; i++) {
		if (p->handles[i]) {
			g->cuMemUnmap(p->base + (CUdeviceptr)i * chunk_size,
				      chunk_size);
			g->cuMemRelease(p->handles[i]);
			p->handles[i] = 0;
		}
	}
	g->cuMemAddressFree(p->base, total);
	p->base = 0;
	return -1;
}

static double pool_destroy(gpu_t *g, vmm_pool_t *p)
{
	uint64_t t0 = now_ns();
	int i;

	for (i = 0; i < p->nchunks; i++) {
		g->cuMemUnmap(p->base + (CUdeviceptr)i * p->chunk_size,
			      p->chunk_size);
		if (p->handles[i])
			g->cuMemRelease(p->handles[i]);
	}
	g->cuMemAddressFree(p->base, p->total_size);
	return (double)(now_ns() - t0) / 1000.0;
}

static float pat_k(uint32_t block, uint32_t lt, uint32_t d,
		   uint32_t prefix_blocks, uint32_t tenant_id)
{
	int base = (int)(((uint64_t)block * 131u + (uint64_t)lt * 7u +
			  (uint64_t)d * 3u) % 13u);
	int region = (block < prefix_blocks) ? 0 : (int)tenant_id;

	return (float)(base + region * 100);
}

static float pat_v(uint32_t block, uint32_t lt, uint32_t d,
		   uint32_t prefix_blocks, uint32_t tenant_id)
{
	int base = (int)(((uint64_t)block * 197u + (uint64_t)lt * 5u +
			  (uint64_t)d * 11u) % 17u);
	int region = (block < prefix_blocks) ? 0 : (int)tenant_id;

	return (float)(base + region * 200);
}

typedef struct {
	uint32_t num_blocks;
	uint32_t block_size;
	uint32_t head_dim;
	uint32_t seq_len;
	uint32_t max_blocks;
	uint32_t prefix_blocks;
	size_t nfloats;
	size_t k_bytes;
	size_t kv_bytes;
	float *k_host;
	float *v_host;
} kv_tensors_t;

static void kv_tensors_free(kv_tensors_t *kv)
{
	free(kv->k_host);
	free(kv->v_host);
	kv->k_host = NULL;
	kv->v_host = NULL;
}

static int build_kv_host(const opts_t *o, uint64_t tenant_id,
			 kv_tensors_t *kv)
{
	uint32_t b, lt, d;

	memset(kv, 0, sizeof(*kv));
	kv->num_blocks = o->num_blocks;
	kv->block_size = o->block_size;
	kv->head_dim = o->head_dim;
	kv->seq_len = o->seq_len;
	if (!o->block_size || !o->head_dim || !o->num_blocks || !o->seq_len)
		return -1;
	kv->max_blocks = (o->seq_len + o->block_size - 1u) / o->block_size;
	if (kv->max_blocks > o->num_blocks || kv->max_blocks < 2u)
		return -1;
	kv->prefix_blocks = kv->max_blocks / 2u;
	if (!kv->prefix_blocks || kv->prefix_blocks >= o->num_blocks)
		return -1;
	kv->nfloats = (size_t)o->num_blocks * o->block_size * o->head_dim;
	kv->k_bytes = kv->nfloats * sizeof(float);
	kv->kv_bytes = kv->k_bytes * 2u;
	kv->k_host = calloc(kv->nfloats, sizeof(float));
	kv->v_host = calloc(kv->nfloats, sizeof(float));
	if (!kv->k_host || !kv->v_host) {
		kv_tensors_free(kv);
		return -1;
	}
	for (b = 0; b < o->num_blocks; b++) {
		for (lt = 0; lt < o->block_size; lt++) {
			for (d = 0; d < o->head_dim; d++) {
				size_t idx = ((size_t)b * o->block_size + lt) *
					     o->head_dim + d;

				kv->k_host[idx] = pat_k(b, lt, d,
							kv->prefix_blocks,
							(uint32_t)tenant_id);
				kv->v_host[idx] = pat_v(b, lt, d,
							kv->prefix_blocks,
							(uint32_t)tenant_id);
			}
		}
	}
	return 0;
}

static int pool_fill_kv(gpu_t *g, const vmm_pool_t *p, const kv_tensors_t *kv)
{
	CUresult rc;

	if (kv->kv_bytes > p->total_size)
		return -1;
	rc = g->cuMemcpyHtoD(p->base, kv->k_host, kv->k_bytes);
	if (rc != CUDA_SUCCESS)
		return -1;
	rc = g->cuMemcpyHtoD(p->base + kv->k_bytes, kv->v_host, kv->k_bytes);
	if (rc != CUDA_SUCCESS)
		return -1;
	rc = g->cuCtxSynchronize();
	return rc == CUDA_SUCCESS ? 0 : -1;
}

static int build_block_tables(const opts_t *o, const kv_tensors_t *kv,
			      int32_t **out_host)
{
	uint32_t s, lb, tail = o->num_blocks - kv->prefix_blocks;
	size_t n = (size_t)o->num_seqs * kv->max_blocks;
	int32_t *bt = calloc(n, sizeof(int32_t));

	if (!bt)
		return -1;
	for (s = 0; s < o->num_seqs; s++) {
		for (lb = 0; lb < kv->max_blocks; lb++) {
			uint32_t blk;

			if (lb < kv->prefix_blocks)
				blk = lb % o->num_blocks;
			else
				blk = kv->prefix_blocks +
				      ((s * 3u + (lb - kv->prefix_blocks)) %
				       tail);
			bt[s * kv->max_blocks + lb] = (int32_t)blk;
		}
	}
	*out_host = bt;
	return 0;
}

static void compute_expected(const opts_t *o, const kv_tensors_t *kv,
			     const int32_t *bt, float *exp)
{
	uint32_t s, d, t;

	for (s = 0; s < o->num_seqs; s++) {
		for (d = 0; d < o->head_dim; d++) {
			float sum = 0.0f;

			for (t = 0; t < o->seq_len; t++) {
				int blk = bt[s * kv->max_blocks +
					     (t / o->block_size)];
				uint32_t lt = t % o->block_size;
				size_t idx = ((size_t)blk * o->block_size + lt) *
					     o->head_dim + d;

				sum += (kv->v_host[idx] + kv->k_host[idx]);
			}
			exp[s * o->head_dim + d] = sum / (float)o->seq_len;
		}
	}
}

static uint64_t fnv1a_64(const void *data, size_t n)
{
	const unsigned char *p = data;
	uint64_t h = 0xcbf29ce484222325ULL;
	size_t i;

	for (i = 0; i < n; i++) {
		h ^= p[i];
		h *= 0x100000001b3ULL;
	}
	return h;
}

static void finish_json(const char *json_path, FILE *ms, char **bufp,
			size_t *lenp)
{
	char *buf;
	size_t len;
	FILE *f;

	fclose(ms);
	buf = *bufp;
	len = *lenp;
	if (!buf)
		return;
	if (json_path) {
		f = fopen(json_path, "w");
		if (f) {
			fwrite(buf, 1, len, f);
			fputc('\n', f);
			fclose(f);
		}
	}
	fwrite(buf, 1, len, stdout);
	fputc('\n', stdout);
	fflush(stdout);
	free(buf);
	*bufp = NULL;
}

static int write_mailbox(const char *path, const opts_t *o,
			 const vmm_pool_t *pool)
{
	FILE *f;
	struct vgsp_kv_mailbox_header hdr;
	struct vgsp_kv_mailbox_record rec;

	f = fopen(path, "wb");
	if (!f)
		return -1;
	memset(&hdr, 0, sizeof(hdr));
	hdr.ring_capacity = 64u;
	hdr.producer_seq = 2ULL;
	hdr.consumer_seq = 0ULL;
	hdr.tenant_id = o->tenant_id;
	hdr.worker_id = o->worker_id;
	hdr.generation = o->generation;
	vf_mailbox_header_finalize(&hdr);

	memset(&rec, 0, sizeof(rec));
	rec.record_type = VGSP_KV_REC_BIND;
	rec.seq = 1ULL;
	rec.tenant_id = o->tenant_id;
	rec.worker_id = o->worker_id;
	rec.generation = o->generation;
	vf_mailbox_record_finalize(&rec);
	if (fwrite(&hdr, sizeof(hdr), 1, f) != 1 ||
	    fwrite(&rec, sizeof(rec), 1, f) != 1) {
		fclose(f);
		return -1;
	}

	memset(&rec, 0, sizeof(rec));
	rec.record_type = VGSP_KV_REC_TAG_RANGE;
	rec.seq = 2ULL;
	rec.tenant_id = o->tenant_id;
	rec.worker_id = o->worker_id;
	rec.generation = o->generation;
	rec.gpu_va = (uint64_t)pool->base;
	rec.size = (uint64_t)pool->total_size;
	rec.access = VGSP_KV_ACCESS_READ | VGSP_KV_ACCESS_WRITE;
	rec.flags = VGSP_KV_FLAG_KV_BLOCK;
	rec.tag_cookie = o->tag_cookie ? o->tag_cookie : 0x1111ULL;
	vf_mailbox_record_finalize(&rec);
	if (fwrite(&rec, sizeof(rec), 1, f) != 1) {
		fclose(f);
		return -1;
	}
	fclose(f);
	return 0;
}

static CUresult launch_decode(gpu_t *g, CUdeviceptr k, CUdeviceptr v,
			      CUdeviceptr bt, CUdeviceptr q, CUdeviceptr out,
			      uint32_t num_seqs, uint32_t seq_len,
			      uint32_t block_size, uint32_t max_blocks,
			      uint32_t head_dim, uint32_t inner_iters)
{
	int ns = (int)num_seqs;
	int sl = (int)seq_len;
	int bs = (int)block_size;
	int mb = (int)max_blocks;
	int hd = (int)head_dim;
	int it = (int)(inner_iters ? inner_iters : 1u);
	void *args[] = { &k, &v, &bt, &q, &out,
			 &ns, &sl, &bs, &mb, &hd, &it };

	return g->cuLaunchKernel(g->fn_decode, num_seqs, 1, 1,
				 head_dim, 1, 1, 0, NULL, args, NULL);
}

static int mode_probe(gpu_t *g, const opts_t *o)
{
	char name[256] = "unknown";
	size_t free_b = 0, total_b = 0;
	CUresult rc;
	char *buf = NULL;
	size_t len = 0;
	FILE *ms = open_memstream(&buf, &len);

	if (!ms)
		return 1;
	g->cuDeviceGetName(name, sizeof(name), g->dev);
	rc = g->cuMemGetInfo(&free_b, &total_b);
	fprintf(ms,
		"{\"mode\":\"probe\",\"device_name\":\"%s\",\"granularity\":%zu,"
		"\"free_bytes\":%zu,\"total_bytes\":%zu,\"ptx_bytes\":%zu,"
		"\"meminfo_rc\":%d}",
		name, g->min_granularity, free_b, total_b,
		sizeof(VLLM_FORT_PTX_SRC), rc);
	finish_json(o->json_path, ms, &buf, &len);
	return 0;
}

static int mode_decode(gpu_t *g, const opts_t *o)
{
	vmm_pool_t pool;
	char err[256] = "";
	kv_tensors_t kv;
	int32_t *bt_host = NULL;
	float *q_host = NULL, *out_host = NULL, *exp_host = NULL;
	CUdeviceptr k_dev = 0, v_dev = 0, bt_dev = 0, q_dev = 0, out_dev = 0;
	CUdeviceptr plain_kv_dev = 0;
	double *lat = NULL, *sorted = NULL;
	bool plain = o->alloc_plain;
	double map_us = 0.0, teardown_us = 0.0, mean = 0.0;
	double p50 = 0.0, p99 = 0.0, first_us = 0.0, tok_s = 0.0;
	double max_err = 0.0, total_s = 0.0;
	bool verify_ok = false;
	uint64_t digest = 0, t_all0 = 0, t_all1 = 0;
	size_t bt_bytes = 0, q_bytes = 0, out_bytes = 0, aux_bytes = 0;
	size_t pool_bytes_saved = 0, gran_saved = 0;
	CUdeviceptr va_base_saved = 0, req_va_saved = 0;
	int ret = 1, i, s;
	uint32_t max_blocks = 0;
	char *buf = NULL;
	size_t len = 0;
	FILE *ms = NULL;

	memset(&pool, 0, sizeof(pool));
	memset(&kv, 0, sizeof(kv));

	if (build_kv_host(o, o->tenant_id, &kv)) {
		fprintf(stderr, "invalid KV geometry\n");
		goto out;
	}
	if (plain) {
		uint64_t t0 = now_ns();

		if (g->cuMemAlloc(&plain_kv_dev, kv.kv_bytes) != CUDA_SUCCESS) {
			fprintf(stderr, "plain cuMemAlloc failed\n");
			goto out_kv;
		}
		map_us = (double)(now_ns() - t0) / 1000.0;
		if (g->cuMemcpyHtoD(plain_kv_dev, kv.k_host, kv.k_bytes) !=
			    CUDA_SUCCESS ||
		    g->cuMemcpyHtoD(plain_kv_dev + kv.k_bytes, kv.v_host,
				    kv.k_bytes) != CUDA_SUCCESS) {
			fprintf(stderr, "plain KV upload failed\n");
			goto out_pool;
		}
		va_base_saved = plain_kv_dev;
		req_va_saved = plain_kv_dev;
		pool_bytes_saved = kv.kv_bytes;
		gran_saved = 4096u;
	} else {
		if (pool_create(g, o, o->tenant_id, &pool, err, sizeof(err))) {
			fprintf(stderr, "pool_create: %s\n", err);
			goto out_kv;
		}
		map_us = pool.map_us;
		if (kv.kv_bytes > pool.total_size) {
			fprintf(stderr, "pool %zu smaller than kv %zu\n",
				pool.total_size, kv.kv_bytes);
			goto out_pool;
		}
		if (pool_fill_kv(g, &pool, &kv)) {
			fprintf(stderr, "pool_fill_kv failed\n");
			goto out_pool;
		}
		va_base_saved = pool.base;
		req_va_saved = pool.requested_base;
		pool_bytes_saved = pool.total_size;
		gran_saved = pool.gran;
	}
	if (build_block_tables(o, &kv, &bt_host)) {
		fprintf(stderr, "build_block_tables failed\n");
		goto out_pool;
	}
	max_blocks = kv.max_blocks;
	bt_bytes = (size_t)o->num_seqs * max_blocks * sizeof(int32_t);
	q_bytes = (size_t)o->num_seqs * o->head_dim * sizeof(float);
	out_bytes = q_bytes;
	q_host = calloc((size_t)o->num_seqs * o->head_dim, sizeof(float));
	out_host = calloc((size_t)o->num_seqs * o->head_dim, sizeof(float));
	exp_host = calloc((size_t)o->num_seqs * o->head_dim, sizeof(float));
	lat = calloc(o->iters, sizeof(double));
	sorted = calloc(o->iters, sizeof(double));
	if (!q_host || !out_host || !exp_host || !lat || !sorted) {
		fprintf(stderr, "host allocation failed\n");
		goto out_pool;
	}
	for (s = 0; s < (int)(o->num_seqs * o->head_dim); s++)
		q_host[s] = 1.0f;
	compute_expected(o, &kv, bt_host, exp_host);

	if (g->cuMemAlloc(&bt_dev, bt_bytes) != CUDA_SUCCESS ||
	    g->cuMemAlloc(&q_dev, q_bytes) != CUDA_SUCCESS ||
	    g->cuMemAlloc(&out_dev, out_bytes) != CUDA_SUCCESS) {
		fprintf(stderr, "aux cuMemAlloc failed\n");
		goto out_pool;
	}
	aux_bytes = bt_bytes + q_bytes + out_bytes;
	if (g->cuMemcpyHtoD(bt_dev, bt_host, bt_bytes) != CUDA_SUCCESS ||
	    g->cuMemcpyHtoD(q_dev, q_host, q_bytes) != CUDA_SUCCESS) {
		fprintf(stderr, "aux upload failed\n");
		goto out_pool;
	}
	k_dev = plain ? plain_kv_dev : pool.base;
	v_dev = k_dev + kv.k_bytes;

	for (i = 0; i < 10; i++) {
		CUresult rc = launch_decode(g, k_dev, v_dev, bt_dev, q_dev,
					    out_dev, o->num_seqs, o->seq_len,
					    o->block_size, max_blocks,
					    o->head_dim, 1u);

		if (rc == CUDA_SUCCESS)
			rc = g->cuCtxSynchronize();
		if (rc != CUDA_SUCCESS) {
			fprintf(stderr, "warmup decode failed rc=%d (%s)\n",
				rc, cuda_err_name(g, rc));
			goto out_pool;
		}
	}

	t_all0 = now_ns();
	for (i = 0; i < (int)o->iters; i++) {
		uint64_t t0 = now_ns();
		CUresult rc = launch_decode(g, k_dev, v_dev, bt_dev, q_dev,
					    out_dev, o->num_seqs, o->seq_len,
					    o->block_size, max_blocks,
					    o->head_dim, 1u);
		uint64_t t1;

		if (rc == CUDA_SUCCESS)
			rc = g->cuCtxSynchronize();
		if (rc != CUDA_SUCCESS) {
			fprintf(stderr, "decode failed rc=%d (%s)\n",
				rc, cuda_err_name(g, rc));
			goto out_pool;
		}
		t1 = now_ns();
		lat[i] = (double)(t1 - t0) / 1000.0;
	}
	t_all1 = now_ns();

	if (g->cuMemcpyDtoH(out_host, out_dev, out_bytes) != CUDA_SUCCESS) {
		fprintf(stderr, "out DtoH failed\n");
		goto out_pool;
	}
	for (s = 0; s < (int)(o->num_seqs * o->head_dim); s++) {
		double e = fabs((double)out_host[s] - (double)exp_host[s]);

		if (e > max_err)
			max_err = e;
	}
	verify_ok = (max_err <= 1e-4);
	digest = fnv1a_64(out_host, out_bytes);

	memcpy(sorted, lat, o->iters * sizeof(double));
	qsort(sorted, o->iters, sizeof(double), cmp_double);
	first_us = lat[0];
	for (i = 0; i < (int)o->iters; i++)
		mean += lat[i];
	mean /= (double)o->iters;
	p50 = sorted[(size_t)((double)(o->iters - 1) * 0.50)];
	p99 = sorted[(size_t)((double)(o->iters - 1) * 0.99)];
	total_s = (double)(t_all1 - t_all0) / 1e9;
	if (total_s > 0.0)
		tok_s = ((double)o->iters * o->num_seqs) / total_s;

	if (plain) {
		uint64_t t0 = now_ns();

		if (plain_kv_dev) {
			g->cuMemFree(plain_kv_dev);
			plain_kv_dev = 0;
		}
		teardown_us = (double)(now_ns() - t0) / 1000.0;
		if (o->mailbox_path) {
			fprintf(stderr, "plain-decode does not write a vgsp mailbox\n");
			goto out_pool;
		}
	} else {
		if (o->mailbox_path &&
		    write_mailbox(o->mailbox_path, o, &pool)) {
			fprintf(stderr, "write_mailbox failed\n");
			goto out_pool;
		}
		teardown_us = pool_destroy(g, &pool);
		memset(&pool, 0, sizeof(pool));
	}
	if (bt_dev)
		g->cuMemFree(bt_dev);
	if (q_dev)
		g->cuMemFree(q_dev);
	if (out_dev)
		g->cuMemFree(out_dev);
	bt_dev = q_dev = out_dev = 0;

	ms = open_memstream(&buf, &len);
	if (!ms) {
		ret = 1;
		goto out_free_host;
	}
	{
		size_t padding_bytes = (pool_bytes_saved > kv.kv_bytes) ?
				       (pool_bytes_saved - kv.kv_bytes) : 0u;
		size_t block_bytes = (size_t)o->block_size * o->head_dim *
				     sizeof(float) * 2u;

		fprintf(ms,
			"{\"mode\":\"%s\",\"alloc\":\"%s\","
			"\"tenant_id\":%" PRIu64
			",\"worker_id\":%" PRIu64 ",\"generation\":%" PRIu64
			",\"verify_ok\":%s,\"output_digest\":\"%016" PRIx64
			"\",\"max_abs_err\":%.9g,"
			"\"va_base\":\"0x%llx\",\"requested_va\":\"0x%llx\","
			"\"va_matches_requested\":%s,"
			"\"granularity\":%zu,\"pool_bytes\":%zu,\"kv_bytes\":%zu,"
			"\"padding_bytes\":%zu,\"block_bytes\":%zu,"
			"\"num_blocks\":%u,\"block_size\":%u,\"head_dim\":%u,"
			"\"seq_len\":%u,\"max_blocks\":%u,\"prefix_blocks\":%u,"
			"\"num_seqs\":%u,\"iters\":%u,"
			"\"loop_start_ns\":%" PRIu64 ",\"loop_end_ns\":%" PRIu64 ","
			"\"map_us\":%.3f,\"first_token_us\":%.3f,\"p50_us\":%.3f,"
			"\"p99_us\":%.3f,\"mean_us\":%.3f,"
			"\"decode_tokens_per_sec\":%.3f,"
			"\"teardown_us\":%.3f,\"aux_bytes\":%zu,"
			"\"peak_alloc_bytes\":%zu}",
			plain ? "plain-decode" : "decode",
			plain ? "plain_cudaMalloc" : "vmm",
			o->tenant_id, o->worker_id, o->generation,
			verify_ok ? "true" : "false", digest, max_err,
			(unsigned long long)va_base_saved,
			(unsigned long long)req_va_saved,
			(va_base_saved == req_va_saved) ? "true" : "false",
			gran_saved, pool_bytes_saved, kv.kv_bytes,
			padding_bytes, block_bytes,
			o->num_blocks, o->block_size, o->head_dim,
			o->seq_len, max_blocks, kv.prefix_blocks,
			o->num_seqs, o->iters, t_all0, t_all1,
			map_us, first_us, p50, p99, mean, tok_s,
			teardown_us, aux_bytes,
			pool_bytes_saved + aux_bytes);
	}
	finish_json(o->json_path, ms, &buf, &len);
	ret = verify_ok ? 0 : 1;
	goto out_free_host;

out_pool:
	if (pool.base)
		teardown_us = pool_destroy(g, &pool);
	if (plain_kv_dev)
		g->cuMemFree(plain_kv_dev);
	if (bt_dev)
		g->cuMemFree(bt_dev);
	if (q_dev)
		g->cuMemFree(q_dev);
	if (out_dev)
		g->cuMemFree(out_dev);
out_free_host:
	free(q_host);
	free(out_host);
	free(exp_host);
	free(bt_host);
	free(lat);
	free(sorted);
out_kv:
	kv_tensors_free(&kv);
out:
	return ret;
}

typedef struct {
	int active;
	int blocks[2];
	int remaining;
} cont_req_t;

static int mode_continuous_decode(gpu_t *g, const opts_t *o)
{
	vmm_pool_t pool;
	char err[256] = "";
	CUdeviceptr k_dev = 0, v_dev = 0, bt_dev = 0, q_dev = 0, out_dev = 0;
	CUdeviceptr plain_kv_dev = 0;
	float *k_host = NULL, *v_host = NULL;
	float *q_host = NULL, *out_host = NULL, *req_exp = NULL;
	int32_t *bt_host = NULL;
	cont_req_t *reqs = NULL;
	int *active_slots = NULL, *free_blocks = NULL;
	char *ever_used = NULL;
	double *lat = NULL, *sorted = NULL;
	double map_us = 0.0, teardown_us = 0.0;
	double p50 = 0.0, p99 = 0.0, mean = 0.0, first_step_us = 0.0;
	double tok_s = 0.0, wall_tok_s = 0.0, total_s = 0.0, wall_s = 0.0;
	double max_err = 0.0;
	bool verify_ok = true;
	bool plain = o->alloc_plain;
	uint32_t max_blocks = 2u;
	uint32_t steps = o->steps ? o->steps : 300u;
	uint32_t max_seqs = o->max_seqs ? o->max_seqs : 8u;
	uint32_t request_len = o->request_len ? o->request_len : 12u;
	uint32_t num_requests = o->num_requests ? o->num_requests : 1000000000u;
	uint32_t num_blocks = o->num_blocks;
	uint32_t block_size = o->block_size ? o->block_size : 64u;
	uint32_t head_dim = o->head_dim ? o->head_dim : 64u;
	uint32_t seq_len = block_size * 2u;
	size_t nfloats, k_bytes, kv_bytes, pool_bytes_saved = 0, gran_saved = 4096u;
	size_t bt_bytes, q_bytes, out_bytes, aux_bytes = 0;
	CUdeviceptr va_base_saved = 0, req_va_saved = 0;
	uint32_t free_top = 0, active_count = 0, next_req = 0, completed = 0;
	uint32_t recycled = 0, min_active = UINT32_MAX, max_active = 0;
	uint64_t total_tokens = 0, t_wall0 = 0, t_wall1 = 0;
	uint64_t last_digest = 0;
	uint32_t actual_steps = 0;
	int ret = 1, i, j, d;
	char *buf = NULL;
	size_t len = 0;
	FILE *ms = NULL;

	memset(&pool, 0, sizeof(pool));
	if (max_seqs == 0 || max_seqs > 64u) {
		fprintf(stderr, "max-seqs out of range (1..64)\n");
		return 1;
	}
	if (request_len == 0 || steps == 0)
		return 1;
	if (num_blocks < 2u * max_seqs)
		num_blocks = 2u * max_seqs;
	if (num_blocks > 64u * (o->chunks ? o->chunks : 1u)) {
		fprintf(stderr, "num-blocks %u exceeds VMM pool capacity\n",
			num_blocks);
		return 1;
	}

	nfloats = (size_t)num_blocks * block_size * head_dim;
	k_bytes = nfloats * sizeof(float);
	kv_bytes = k_bytes * 2u;
	k_host = calloc(nfloats, sizeof(float));
	v_host = calloc(nfloats, sizeof(float));
	if (!k_host || !v_host) {
		fprintf(stderr, "KV host alloc failed\n");
		goto out;
	}
	{
		uint32_t b, lt;

		for (b = 0; b < num_blocks; b++) {
			for (lt = 0; lt < block_size; lt++) {
				for (d = 0; d < (int)head_dim; d++) {
					size_t idx =
						((size_t)b * block_size + lt) *
							head_dim + d;

					k_host[idx] = pat_k(b, lt, d, 0u,
							    (uint32_t)o->tenant_id);
					v_host[idx] = pat_v(b, lt, d, 0u,
							    (uint32_t)o->tenant_id);
				}
			}
		}
	}

	if (plain) {
		uint64_t t0 = now_ns();

		if (g->cuMemAlloc(&plain_kv_dev, kv_bytes) != CUDA_SUCCESS) {
			fprintf(stderr, "plain KV alloc failed\n");
			goto out;
		}
		map_us = (double)(now_ns() - t0) / 1000.0;
		if (g->cuMemcpyHtoD(plain_kv_dev, k_host, k_bytes) !=
			    CUDA_SUCCESS ||
		    g->cuMemcpyHtoD(plain_kv_dev + k_bytes, v_host,
				    k_bytes) != CUDA_SUCCESS) {
			fprintf(stderr, "plain KV upload failed\n");
			goto out_pool;
		}
		k_dev = plain_kv_dev;
		va_base_saved = k_dev;
		req_va_saved = k_dev;
		pool_bytes_saved = kv_bytes;
	} else {
		if (pool_create(g, o, o->tenant_id, &pool, err, sizeof(err))) {
			fprintf(stderr, "pool_create: %s\n", err);
			goto out;
		}
		map_us = pool.map_us;
		if (kv_bytes > pool.total_size) {
			fprintf(stderr, "VMM pool too small (%zu < %zu)\n",
				pool.total_size, kv_bytes);
			goto out_pool;
		}
		if (g->cuMemcpyHtoD(pool.base, k_host, k_bytes) !=
			    CUDA_SUCCESS ||
		    g->cuMemcpyHtoD(pool.base + k_bytes, v_host,
				    k_bytes) != CUDA_SUCCESS) {
			fprintf(stderr, "VMM KV upload failed\n");
			goto out_pool;
		}
		k_dev = pool.base;
		va_base_saved = pool.base;
		req_va_saved = pool.requested_base;
		pool_bytes_saved = pool.total_size;
		gran_saved = pool.gran;
	}
	v_dev = k_dev + k_bytes;

	bt_bytes = (size_t)max_seqs * max_blocks * sizeof(int32_t);
	q_bytes = (size_t)max_seqs * head_dim * sizeof(float);
	out_bytes = q_bytes;
	bt_host = calloc((size_t)max_seqs * max_blocks, sizeof(int32_t));
	q_host = calloc((size_t)max_seqs * head_dim, sizeof(float));
	out_host = calloc((size_t)max_seqs * head_dim, sizeof(float));
	req_exp = calloc((size_t)max_seqs * head_dim, sizeof(float));
	reqs = calloc(max_seqs, sizeof(cont_req_t));
	active_slots = calloc(max_seqs, sizeof(int));
	free_blocks = calloc(num_blocks, sizeof(int));
	ever_used = calloc(num_blocks, sizeof(char));
	lat = calloc(steps, sizeof(double));
	sorted = calloc(steps, sizeof(double));
	if (!bt_host || !q_host || !out_host || !req_exp || !reqs ||
	    !active_slots || !free_blocks || !ever_used || !lat || !sorted) {
		fprintf(stderr, "continuous host alloc failed\n");
		goto out_pool;
	}
	for (i = 0; i < (int)max_seqs; i++)
		for (d = 0; d < (int)head_dim; d++)
			q_host[(size_t)i * head_dim + d] = 1.0f;
	for (i = 0; i < (int)num_blocks; i++)
		free_blocks[i] = i;
	free_top = num_blocks;

	if (g->cuMemAlloc(&bt_dev, bt_bytes) != CUDA_SUCCESS ||
	    g->cuMemAlloc(&q_dev, q_bytes) != CUDA_SUCCESS ||
	    g->cuMemAlloc(&out_dev, out_bytes) != CUDA_SUCCESS) {
		fprintf(stderr, "continuous aux alloc failed\n");
		goto out_pool;
	}
	aux_bytes = bt_bytes + q_bytes + out_bytes;
	if (g->cuMemcpyHtoD(q_dev, q_host, q_bytes) != CUDA_SUCCESS) {
		fprintf(stderr, "q upload failed\n");
		goto out_pool;
	}

	t_wall0 = now_ns();
	for (i = 0; i < (int)steps; i++) {
		/* Complete finished requests and recycle their blocks. */
		for (j = 0; j < (int)max_seqs; j++) {
			if (!reqs[j].active)
				continue;
			reqs[j].remaining--;
			if (reqs[j].remaining <= 0) {
				reqs[j].active = 0;
				active_count--;
				completed++;
				free_blocks[free_top++] = reqs[j].blocks[0];
				free_blocks[free_top++] = reqs[j].blocks[1];
			}
		}
		/* Admit new requests up to the concurrency limit. */
		while (active_count < max_seqs && next_req < num_requests &&
		       free_top >= 2u) {
			int slot = -1, b0, b1;

			for (j = 0; j < (int)max_seqs; j++) {
				if (!reqs[j].active) {
					slot = j;
					break;
				}
			}
			if (slot < 0)
				break;
			b0 = free_blocks[--free_top];
			b1 = free_blocks[--free_top];
			if (ever_used[b0])
				recycled++;
			ever_used[b0] = 1;
			if (ever_used[b1])
				recycled++;
			ever_used[b1] = 1;
			reqs[slot].active = 1;
			reqs[slot].blocks[0] = b0;
			reqs[slot].blocks[1] = b1;
			reqs[slot].remaining = (int)request_len;
			for (d = 0; d < (int)head_dim; d++) {
				float sum = 0.0f;
				uint32_t t;
				size_t idx;

				for (t = 0; t < block_size; t++) {
					idx = ((size_t)b0 * block_size + t) *
						      head_dim + d;
					sum += v_host[idx] + k_host[idx];
				}
				for (t = 0; t < block_size; t++) {
					idx = ((size_t)b1 * block_size + t) *
						      head_dim + d;
					sum += v_host[idx] + k_host[idx];
				}
				req_exp[(size_t)slot * head_dim + d] =
					sum / (float)seq_len;
			}
			active_count++;
			next_req++;
		}
		if (active_count == 0)
			break;
		if (active_count < min_active)
			min_active = active_count;
		if (active_count > max_active)
			max_active = active_count;

		{
			int ac = 0;

			for (j = 0; j < (int)max_seqs; j++) {
				if (!reqs[j].active)
					continue;
				active_slots[ac] = j;
				bt_host[(size_t)ac * max_blocks + 0] =
					reqs[j].blocks[0];
				bt_host[(size_t)ac * max_blocks + 1] =
					reqs[j].blocks[1];
				ac++;
			}
		}
		if (g->cuMemcpyHtoD(bt_dev, bt_host,
				    (size_t)active_count * max_blocks *
					    sizeof(int32_t)) != CUDA_SUCCESS) {
			fprintf(stderr, "bt upload failed at step %d\n", i);
			goto out_pool;
		}

		{
			uint64_t t0 = now_ns();
			CUresult rc = CUDA_SUCCESS;
			uint32_t rep, kreps = o->k_repeats ? o->k_repeats : 1u;

			for (rep = 0; rep < kreps; rep++) {
				rc = launch_decode(
					g, k_dev, v_dev, bt_dev, q_dev, out_dev,
					active_count, seq_len, block_size,
					max_blocks, head_dim,
					o->inner_iters ? o->inner_iters : 1u);
				if (rc != CUDA_SUCCESS)
					break;
			}
			if (rc == CUDA_SUCCESS)
				rc = g->cuCtxSynchronize();
			if (rc != CUDA_SUCCESS) {
				fprintf(stderr,
					"continuous decode failed step=%d rc=%d (%s)\n",
					i, rc, cuda_err_name(g, rc));
				goto out_pool;
			}
			lat[i] = (double)(now_ns() - t0) / 1000.0;
		}
		if (i == 0)
			first_step_us = lat[i];
		total_tokens += active_count;

		/* Verify outputs outside the timed GPU window. */
		if (g->cuMemcpyDtoH(out_host, out_dev,
				    (size_t)active_count * head_dim *
					    sizeof(float)) != CUDA_SUCCESS) {
			fprintf(stderr, "out copy failed step %d\n", i);
			goto out_pool;
		}
		for (j = 0; j < (int)active_count; j++) {
			int slot = active_slots[j];

			for (d = 0; d < (int)head_dim; d++) {
				double e = fabs(
					(double)out_host[(size_t)j * head_dim + d] -
					(double)req_exp[(size_t)slot * head_dim + d]);

				if (e > max_err)
					max_err = e;
				if (e > 1e-4)
					verify_ok = false;
			}
		}
		last_digest = fnv1a_64(out_host,
				       (size_t)active_count * head_dim *
					       sizeof(float));
		actual_steps++;
	}
	t_wall1 = now_ns();

	memcpy(sorted, lat, (size_t)actual_steps * sizeof(double));
	if (actual_steps) {
		qsort(sorted, actual_steps, sizeof(double), cmp_double);
		for (i = 0; i < (int)actual_steps; i++)
			mean += lat[i];
		mean /= (double)actual_steps;
		p50 = sorted[(size_t)((double)(actual_steps - 1) * 0.50)];
		p99 = sorted[(size_t)((double)(actual_steps - 1) * 0.99)];
	}
	total_s = 0.0;
	for (i = 0; i < (int)actual_steps; i++)
		total_s += lat[i] / 1e6;
	wall_s = (double)(t_wall1 - t_wall0) / 1e9;
	if (total_s > 0.0)
		tok_s = (double)total_tokens / total_s;
	if (wall_s > 0.0)
		wall_tok_s = (double)total_tokens / wall_s;
	if (min_active == UINT32_MAX)
		min_active = 0;

	if (!plain && o->mailbox_path) {
		vmm_pool_t mb_pool;

		memset(&mb_pool, 0, sizeof(mb_pool));
		mb_pool.base = va_base_saved;
		mb_pool.total_size = pool_bytes_saved;
		if (write_mailbox(o->mailbox_path, o, &mb_pool)) {
			fprintf(stderr, "write_mailbox failed\n");
			goto out_pool;
		}
	}
	if (plain) {
		uint64_t t0 = now_ns();

		if (plain_kv_dev) {
			g->cuMemFree(plain_kv_dev);
			plain_kv_dev = 0;
		}
		teardown_us = (double)(now_ns() - t0) / 1000.0;
	} else {
		teardown_us = pool_destroy(g, &pool);
		memset(&pool, 0, sizeof(pool));
	}
	if (bt_dev)
		g->cuMemFree(bt_dev);
	if (q_dev)
		g->cuMemFree(q_dev);
	if (out_dev)
		g->cuMemFree(out_dev);
	bt_dev = q_dev = out_dev = 0;

	ms = open_memstream(&buf, &len);
	if (ms) {
		size_t padding_sum = pool_bytes_saved > kv_bytes ?
				     (pool_bytes_saved - kv_bytes) : 0u;
		size_t block_bytes = (size_t)block_size * head_dim *
				     sizeof(float) * 2u;

		fprintf(ms,
			"{\"mode\":\"continuous-decode\",\"alloc\":\"%s\","
			"\"tenant_id\":%" PRIu64 ",\"worker_id\":%" PRIu64
			",\"generation\":%" PRIu64 ","
			"\"verify_ok\":%s,\"max_abs_err\":%.9g,"
			"\"output_digest\":\"%016" PRIx64 "\","
			"\"va_base\":\"0x%llx\",\"requested_va\":\"0x%llx\","
			"\"granularity\":%zu,\"pool_bytes\":%zu,"
			"\"kv_bytes\":%zu,\"padding_bytes\":%zu,"
			"\"block_bytes\":%zu,\"num_blocks\":%u,"
			"\"block_size\":%u,\"head_dim\":%u,\"seq_len\":%u,"
			"\"max_seqs\":%u,\"request_len\":%u,\"k_repeats\":%u,"
			"\"inner_iters\":%u,"
			"\"requested_steps\":%u,\"actual_steps\":%u,"
			"\"loop_start_ns\":%" PRIu64 ",\"loop_end_ns\":%" PRIu64 ","
			"\"total_tokens\":%" PRIu64 ",\"completed_requests\":%u,"
			"\"admitted_requests\":%u,\"recycled_blocks\":%u,"
			"\"avg_batch_size\":%.3f,\"min_active\":%u,\"max_active\":%u,"
			"\"map_us\":%.3f,\"first_step_us\":%.3f,\"p50_us\":%.3f,"
			"\"p99_us\":%.3f,\"mean_us\":%.3f,"
			"\"decode_tokens_per_sec\":%.3f,"
			"\"wall_tokens_per_sec\":%.3f,"
			"\"teardown_us\":%.3f,\"aux_bytes\":%zu,"
			"\"peak_alloc_bytes\":%zu}",
			plain ? "plain_cudaMalloc" : "vmm",
			o->tenant_id, o->worker_id, o->generation,
			verify_ok ? "true" : "false", max_err,
			last_digest,
			(unsigned long long)va_base_saved,
			(unsigned long long)req_va_saved,
			gran_saved, pool_bytes_saved, kv_bytes,
			padding_sum, block_bytes, num_blocks, block_size,
			head_dim, seq_len, max_seqs, request_len,
			o->k_repeats ? o->k_repeats : 1u,
			o->inner_iters ? o->inner_iters : 1u, steps,
			actual_steps, t_wall0, t_wall1,
			total_tokens, completed, next_req,
			recycled,
			actual_steps ? (double)total_tokens / actual_steps : 0.0,
			min_active, max_active, map_us, first_step_us, p50,
			p99, mean, tok_s, wall_tok_s, teardown_us, aux_bytes,
			pool_bytes_saved + aux_bytes);
		finish_json(o->json_path, ms, &buf, &len);
	}
	ret = verify_ok ? 0 : 1;
	goto out_host;

out_pool:
	if (pool.base)
		pool_destroy(g, &pool);
	if (plain_kv_dev)
		g->cuMemFree(plain_kv_dev);
	if (bt_dev)
		g->cuMemFree(bt_dev);
	if (q_dev)
		g->cuMemFree(q_dev);
	if (out_dev)
		g->cuMemFree(out_dev);
out_host:
	free(k_host);
	free(v_host);
	free(bt_host);
	free(q_host);
	free(out_host);
	free(req_exp);
	free(reqs);
	free(active_slots);
	free(free_blocks);
	free(ever_used);
	free(lat);
	free(sorted);
out:
	return ret;
}

static int mode_shared_decode(gpu_t *g, const opts_t *o)
{
	vmm_pool_t pools[2];
	kv_tensors_t kvs[2];
	int32_t *bt_host[2] = { NULL, NULL };
	float *q_host[2] = { NULL, NULL };
	float *out_host[2] = { NULL, NULL };
	float *exp_host[2] = { NULL, NULL };
	CUdeviceptr bt_dev[2] = { 0, 0 };
	CUdeviceptr q_dev[2] = { 0, 0 };
	CUdeviceptr out_dev[2] = { 0, 0 };
	uint64_t tenants[2];
	double *lat = NULL, *sorted = NULL;
	double map_us = 0.0, teardown_us = 0.0, mean = 0.0;
	double p50 = 0.0, p99 = 0.0, first_us = 0.0, tok_s = 0.0;
	double max_err = 0.0, total_s = 0.0;
	bool verify_a = false, verify_b = false;
	uint64_t digest_a = 0, digest_b = 0, t_all0 = 0, t_all1 = 0;
	size_t bt_bytes = 0, q_bytes = 0, out_bytes = 0;
	size_t aux_each = 0, aux_bytes = 0, niters = 0;
	size_t pool_bytes_sum = 0, kv_bytes_sum = 0, padding_sum = 0;
	size_t gran_saved = 0;
	CUdeviceptr va_a_saved = 0, va_b_saved = 0;
	int ret = 1, i, s, k;
	uint32_t max_blocks = 0, prefix_blocks = 0;
	char err[256] = "";
	char *buf = NULL;
	size_t len = 0;
	FILE *ms = NULL;

	memset(pools, 0, sizeof(pools));
	memset(kvs, 0, sizeof(kvs));
	tenants[0] = o->tenant_id;
	tenants[1] = o->other_tenant_id;
	niters = (size_t)o->iters * 2u;

	for (k = 0; k < 2; k++) {
		if (build_kv_host(o, tenants[k], &kvs[k])) {
			fprintf(stderr, "invalid KV geometry (tenant %llu)\n",
				(unsigned long long)tenants[k]);
			goto out;
		}
	}
	for (k = 0; k < 2; k++) {
		if (pool_create(g, o, tenants[k], &pools[k], err,
				sizeof(err))) {
			fprintf(stderr, "pool_create[%d]: %s\n", k, err);
			goto out;
		}
	}
	max_blocks = kvs[0].max_blocks;
	prefix_blocks = kvs[0].prefix_blocks;
	gran_saved = pools[0].gran;
	for (k = 0; k < 2; k++) {
		if (kvs[k].kv_bytes > pools[k].total_size) {
			fprintf(stderr, "pool[%d] too small\n", k);
			goto out_pools;
		}
		if (pool_fill_kv(g, &pools[k], &kvs[k])) {
			fprintf(stderr, "fill KV[%d] failed\n", k);
			goto out_pools;
		}
		if (build_block_tables(o, &kvs[k], &bt_host[k])) {
			fprintf(stderr, "block tables[%d] failed\n", k);
			goto out_pools;
		}
	}
	bt_bytes = (size_t)o->num_seqs * max_blocks * sizeof(int32_t);
	q_bytes = (size_t)o->num_seqs * o->head_dim * sizeof(float);
	out_bytes = q_bytes;
	for (k = 0; k < 2; k++) {
		q_host[k] = calloc((size_t)o->num_seqs * o->head_dim,
				   sizeof(float));
		out_host[k] = calloc((size_t)o->num_seqs * o->head_dim,
				     sizeof(float));
		exp_host[k] = calloc((size_t)o->num_seqs * o->head_dim,
				     sizeof(float));
		if (!q_host[k] || !out_host[k] || !exp_host[k]) {
			fprintf(stderr, "host alloc[%d] failed\n", k);
			goto out_hosts;
		}
		for (s = 0; s < (int)(o->num_seqs * o->head_dim); s++)
			q_host[k][s] = 1.0f;
		compute_expected(o, &kvs[k], bt_host[k], exp_host[k]);
		if (g->cuMemAlloc(&bt_dev[k], bt_bytes) != CUDA_SUCCESS ||
		    g->cuMemAlloc(&q_dev[k], q_bytes) != CUDA_SUCCESS ||
		    g->cuMemAlloc(&out_dev[k], out_bytes) != CUDA_SUCCESS) {
			fprintf(stderr, "aux alloc[%d] failed\n", k);
			goto out_hosts;
		}
		if (g->cuMemcpyHtoD(bt_dev[k], bt_host[k], bt_bytes) !=
			    CUDA_SUCCESS ||
		    g->cuMemcpyHtoD(q_dev[k], q_host[k], q_bytes) !=
			    CUDA_SUCCESS) {
			fprintf(stderr, "aux upload[%d] failed\n", k);
			goto out_hosts;
		}
	}
	aux_each = bt_bytes + q_bytes + out_bytes;
	aux_bytes = aux_each * 2u;
	lat = calloc(niters, sizeof(double));
	sorted = calloc(niters, sizeof(double));
	if (!lat || !sorted) {
		fprintf(stderr, "lat alloc failed\n");
		goto out_hosts;
	}

	for (i = 0; i < 10; i++) {
		for (k = 0; k < 2; k++) {
			CUresult rc = launch_decode(
				g, pools[k].base,
				pools[k].base + kvs[k].k_bytes,
				bt_dev[k], q_dev[k], out_dev[k],
				o->num_seqs, o->seq_len, o->block_size,
				max_blocks, o->head_dim, 1u);

			if (rc == CUDA_SUCCESS)
				rc = g->cuCtxSynchronize();
			if (rc != CUDA_SUCCESS) {
				fprintf(stderr,
					"warmup[%d] failed rc=%d (%s)\n",
					k, rc, cuda_err_name(g, rc));
				goto out_hosts;
			}
		}
	}

	t_all0 = now_ns();
	for (i = 0; i < (int)o->iters; i++) {
		for (k = 0; k < 2; k++) {
			uint64_t t0 = now_ns();
			CUresult rc = launch_decode(
				g, pools[k].base,
				pools[k].base + kvs[k].k_bytes,
				bt_dev[k], q_dev[k], out_dev[k],
				o->num_seqs, o->seq_len, o->block_size,
				max_blocks, o->head_dim, 1u);
			uint64_t t1;

			if (rc == CUDA_SUCCESS)
				rc = g->cuCtxSynchronize();
			if (rc != CUDA_SUCCESS) {
				fprintf(stderr, "decode[%d] rc=%d (%s)\n",
					k, rc, cuda_err_name(g, rc));
				goto out_hosts;
			}
			t1 = now_ns();
			lat[(size_t)i * 2u + (size_t)k] =
				(double)(t1 - t0) / 1000.0;
		}
	}
	t_all1 = now_ns();

	for (k = 0; k < 2; k++) {
		double kerr = 0.0;
		uint64_t dg;

		if (g->cuMemcpyDtoH(out_host[k], out_dev[k], out_bytes) !=
		    CUDA_SUCCESS) {
			fprintf(stderr, "out[%d] DtoH failed\n", k);
			goto out_hosts;
		}
		for (s = 0; s < (int)(o->num_seqs * o->head_dim); s++) {
			double e = fabs((double)out_host[k][s] -
					(double)exp_host[k][s]);

			if (e > kerr)
				kerr = e;
		}
		if (kerr > max_err)
			max_err = kerr;
		dg = fnv1a_64(out_host[k], out_bytes);
		if (k == 0) {
			verify_a = (kerr <= 1e-4);
			digest_a = dg;
		} else {
			verify_b = (kerr <= 1e-4);
			digest_b = dg;
		}
	}

	memcpy(sorted, lat, niters * sizeof(double));
	qsort(sorted, niters, sizeof(double), cmp_double);
	first_us = lat[0];
	for (i = 0; i < (int)niters; i++)
		mean += lat[i];
	mean /= (double)niters;
	p50 = sorted[(size_t)((double)(niters - 1u) * 0.50)];
	p99 = sorted[(size_t)((double)(niters - 1u) * 0.99)];
	total_s = (double)(t_all1 - t_all0) / 1e9;
	if (total_s > 0.0)
		tok_s = ((double)niters * o->num_seqs) / total_s;

	va_a_saved = pools[0].base;
	va_b_saved = pools[1].base;
	for (k = 0; k < 2; k++) {
		pool_bytes_sum += pools[k].total_size;
		kv_bytes_sum += kvs[k].kv_bytes;
		padding_sum += pools[k].total_size - kvs[k].kv_bytes;
		map_us += pools[k].map_us;
		teardown_us += pool_destroy(g, &pools[k]);
		memset(&pools[k], 0, sizeof(pools[k]));
		if (bt_dev[k])
			g->cuMemFree(bt_dev[k]);
		if (q_dev[k])
			g->cuMemFree(q_dev[k]);
		if (out_dev[k])
			g->cuMemFree(out_dev[k]);
		bt_dev[k] = q_dev[k] = out_dev[k] = 0;
	}

	ms = open_memstream(&buf, &len);
	if (ms) {
		size_t block_bytes = (size_t)o->block_size * o->head_dim *
				     sizeof(float) * 2u;

		fprintf(ms,
			"{\"mode\":\"shared-decode\",\"same_context\":true,"
			"\"tenant_a\":%" PRIu64 ",\"tenant_b\":%" PRIu64 ","
			"\"va_base_a\":\"0x%llx\",\"va_base_b\":\"0x%llx\","
			"\"verify_ok\":%s,\"verify_ok_a\":%s,\"verify_ok_b\":%s,"
			"\"output_digest_a\":\"%016" PRIx64 "\","
			"\"output_digest_b\":\"%016" PRIx64 "\","
			"\"max_abs_err\":%.9g,"
			"\"granularity\":%zu,\"pool_bytes\":%zu,\"kv_bytes\":%zu,"
			"\"padding_bytes\":%zu,\"block_bytes\":%zu,"
			"\"num_blocks\":%u,\"block_size\":%u,\"head_dim\":%u,"
			"\"seq_len\":%u,\"max_blocks\":%u,\"prefix_blocks\":%u,"
			"\"num_seqs\":%u,\"iters_per_tenant\":%u,"
			"\"map_us\":%.3f,\"first_token_us\":%.3f,\"p50_us\":%.3f,"
			"\"p99_us\":%.3f,\"mean_us\":%.3f,"
			"\"decode_tokens_per_sec\":%.3f,"
			"\"teardown_us\":%.3f,\"aux_bytes\":%zu,"
			"\"peak_alloc_bytes\":%zu,"
			"\"latency_scope\":\"both_tenants_same_context\"}",
			tenants[0], tenants[1],
			(unsigned long long)va_a_saved,
			(unsigned long long)va_b_saved,
			(verify_a && verify_b) ? "true" : "false",
			verify_a ? "true" : "false",
			verify_b ? "true" : "false",
			digest_a, digest_b, max_err,
			gran_saved, pool_bytes_sum, kv_bytes_sum,
			padding_sum, block_bytes,
			o->num_blocks, o->block_size, o->head_dim,
			o->seq_len, max_blocks, prefix_blocks,
			o->num_seqs, o->iters,
			map_us, first_us, p50, p99, mean, tok_s,
			teardown_us, aux_bytes,
			pool_bytes_sum + aux_bytes);
		finish_json(o->json_path, ms, &buf, &len);
	}
	ret = (verify_a && verify_b) ? 0 : 1;
	goto out_hosts;

out_pools:
	for (k = 0; k < 2; k++) {
		if (pools[k].base)
			pool_destroy(g, &pools[k]);
	}
out_hosts:
	for (k = 0; k < 2; k++) {
		if (bt_dev[k])
			g->cuMemFree(bt_dev[k]);
		if (q_dev[k])
			g->cuMemFree(q_dev[k]);
		if (out_dev[k])
			g->cuMemFree(out_dev[k]);
		free(q_host[k]);
		free(out_host[k]);
		free(exp_host[k]);
		free(bt_host[k]);
	}
	free(lat);
	free(sorted);
out:
	for (k = 0; k < 2; k++)
		kv_tensors_free(&kvs[k]);
	return ret;
}

static int mode_vuln_shared(gpu_t *g, const opts_t *o)
{
	vmm_pool_t pa, pb;
	kv_tensors_t kva, kvb;
	char err[256] = "";
	CUdeviceptr sink_dev = 0;
	float sink = 0.0f, exp_sum = 0.0f;
	bool read_ok = false, write_ok = false;
	int ret = 1, i;
	uint32_t probe_n;
	CUresult rc = CUDA_SUCCESS;
	char *buf = NULL;
	size_t len = 0;
	FILE *ms;

	memset(&pa, 0, sizeof(pa));
	memset(&pb, 0, sizeof(pb));
	memset(&kva, 0, sizeof(kva));
	memset(&kvb, 0, sizeof(kvb));

	if (build_kv_host(o, o->tenant_id, &kva)) {
		fprintf(stderr, "invalid KV geometry (a)\n");
		goto out;
	}
	if (build_kv_host(o, o->other_tenant_id, &kvb)) {
		fprintf(stderr, "invalid KV geometry (b)\n");
		goto out_kva;
	}
	if (pool_create(g, o, o->tenant_id, &pa, err, sizeof(err))) {
		fprintf(stderr, "pool A: %s\n", err);
		goto out_kvb;
	}
	if (pool_create(g, o, o->other_tenant_id, &pb, err, sizeof(err))) {
		fprintf(stderr, "pool B: %s\n", err);
		goto out_pa;
	}
	if (pool_fill_kv(g, &pa, &kva) || pool_fill_kv(g, &pb, &kvb)) {
		fprintf(stderr, "fill KV failed\n");
		goto out_pb;
	}
	probe_n = o->probe_n ? o->probe_n : 256u;
	if ((size_t)probe_n > kvb.nfloats)
		probe_n = (uint32_t)kvb.nfloats;
	exp_sum = 0.0f;
	for (i = 0; i < (int)probe_n; i++)
		exp_sum += kvb.v_host[i];

	if (g->cuMemAlloc(&sink_dev, sizeof(float)) != CUDA_SUCCESS) {
		fprintf(stderr, "sink alloc failed\n");
		goto out_pb;
	}

	/* Foreign read: pool A context reads tenant B's V cache pointer. */
	{
		CUdeviceptr foreign = pb.base + kvb.k_bytes;
		int n_i = (int)probe_n;
		void *args[] = { &foreign, &sink_dev, &n_i };

		rc = g->cuLaunchKernel(g->fn_probe_read, 1, 1, 1,
				       1, 1, 1, 0, NULL, args, NULL);
		if (rc == CUDA_SUCCESS)
			rc = g->cuCtxSynchronize();
		if (rc == CUDA_SUCCESS &&
		    g->cuMemcpyDtoH(&sink, sink_dev, sizeof(float)) ==
		    CUDA_SUCCESS)
			read_ok = fabsf(sink - exp_sum) <= 1e-3f;
	}

	/* Foreign write: pool A context overwrites tenant B's V cache. */
	{
		CUdeviceptr wdst = pb.base + kvb.k_bytes;
		float wval = 123.5f;
		float readback = 0.0f;
		void *wargs[] = { &wdst, &wval };

		rc = g->cuLaunchKernel(g->fn_probe_write, 1, 1, 1,
				       1, 1, 1, 0, NULL, wargs, NULL);
		if (rc == CUDA_SUCCESS)
			rc = g->cuCtxSynchronize();
		if (rc == CUDA_SUCCESS &&
		    g->cuMemcpyDtoH(&readback, wdst, sizeof(float)) ==
		    CUDA_SUCCESS)
			write_ok = (readback == wval);
	}

	ms = open_memstream(&buf, &len);
	if (!ms)
		goto out_sink;
	fprintf(ms,
		"{\"mode\":\"vuln-shared\",\"same_context\":true,"
		"\"tenant_a\":%" PRIu64 ",\"tenant_b\":%" PRIu64 ","
		"\"va_base_a\":\"0x%llx\",\"va_base_b\":\"0x%llx\","
		"\"pool_bytes\":%zu,\"probe_n\":%u,"
		"\"expected_sum\":%.3f,\"leak_sum\":%.3f,"
		"\"foreign_read_succeeded\":%s,"
		"\"foreign_write_succeeded\":%s,\"vulnerable\":%s}",
		o->tenant_id, o->other_tenant_id,
		(unsigned long long)pa.base, (unsigned long long)pb.base,
		pa.total_size, probe_n, (double)exp_sum, (double)sink,
		read_ok ? "true" : "false",
		write_ok ? "true" : "false",
		(read_ok && write_ok) ? "true" : "false");
	finish_json(o->json_path, ms, &buf, &len);
	if (read_ok && write_ok)
		ret = 0;
	else
		ret = 2;
out_sink:
	if (sink_dev)
		g->cuMemFree(sink_dev);
out_pb:
	pool_destroy(g, &pb);
out_pa:
	pool_destroy(g, &pa);
out_kvb:
	kv_tensors_free(&kvb);
out_kva:
	kv_tensors_free(&kva);
out:
	return ret;
}

static int mode_attack(gpu_t *g, const opts_t *o, bool is_write)
{
	vmm_pool_t pool;
	char err[256] = "";
	CUdeviceptr sink_dev = 0, foreign;
	CUresult rc_launch = CUDA_SUCCESS, rc_sync = CUDA_SUCCESS;
	float sink = 0.0f, wval = 4242.25f;
	bool faulted;
	int ret = 0, n_i;
	char *buf = NULL;
	size_t len = 0;
	FILE *ms;

	memset(&pool, 0, sizeof(pool));
	if (pool_create(g, o, o->tenant_id, &pool, err, sizeof(err))) {
		fprintf(stderr, "pool_create: %s\n", err);
		return 1;
	}
	if (!is_write &&
	    g->cuMemAlloc(&sink_dev, sizeof(float)) != CUDA_SUCCESS) {
		fprintf(stderr, "sink alloc failed\n");
		pool_destroy(g, &pool);
		return 1;
	}
	foreign = (CUdeviceptr)o->foreign_va;
	n_i = (int)(o->probe_n ? o->probe_n : 256u);
	if (is_write) {
		void *args[] = { &foreign, &wval };

		rc_launch = g->cuLaunchKernel(g->fn_probe_write, 1, 1, 1,
					      1, 1, 1, 0, NULL, args, NULL);
	} else {
		void *args[] = { &foreign, &sink_dev, &n_i };

		rc_launch = g->cuLaunchKernel(g->fn_probe_read, 1, 1, 1,
					      1, 1, 1, 0, NULL, args, NULL);
	}
	if (rc_launch == CUDA_SUCCESS)
		rc_sync = g->cuCtxSynchronize();
	else
		rc_sync = rc_launch;
	faulted = (rc_launch != CUDA_SUCCESS || rc_sync != CUDA_SUCCESS);
	if (!faulted && !is_write)
		(void)g->cuMemcpyDtoH(&sink, sink_dev, sizeof(float));

	ms = open_memstream(&buf, &len);
	if (ms) {
		CUresult errc = (rc_sync != CUDA_SUCCESS) ? rc_sync : rc_launch;

		fprintf(ms,
			"{\"mode\":\"%s\",\"tenant_id\":%" PRIu64 ","
			"\"foreign_va\":\"0x%llx\",\"own_va\":\"0x%llx\","
			"\"own_pool_bytes\":%zu,"
			"\"launch_rc\":%d,\"sync_rc\":%d,"
			"\"error_name\":\"%s\",\"error_string\":\"%s\","
			"\"faulted\":%s,\"leak_sum\":%.3f}",
			is_write ? "attack-write" : "attack-read",
			o->tenant_id,
			(unsigned long long)o->foreign_va,
			(unsigned long long)pool.base, pool.total_size,
			rc_launch, rc_sync,
			faulted ? cuda_err_name(g, errc) : "CUDA_SUCCESS",
			faulted ? cuda_err_string(g, errc) : "",
			faulted ? "true" : "false", (double)sink);
		finish_json(o->json_path, ms, &buf, &len);
	}
	if (sink_dev)
		g->cuMemFree(sink_dev);
	pool_destroy(g, &pool);
	return ret;
}

static int mode_scrub_retire(gpu_t *g, const opts_t *o)
{
	vmm_pool_t pool;
	char err[256] = "";
	CUdeviceptr count_dev = 0, buf;
	unsigned long long n_u64, marker, marker_v;
	unsigned long long count_before = 0, count_after = 0;
	uint64_t t0, t1, s0, s1;
	double drain_us = 0.0, scrub_us = 0.0, teardown_us = 0.0;
	bool retire_complete = false;
	CUresult rc = CUDA_SUCCESS;
	unsigned int grid;
	int ret = 1;
	CUdeviceptr va_base_saved = 0, req_va_saved = 0;
	size_t pool_bytes_saved = 0, gran_saved = 0;
	char *buf_json = NULL;
	size_t len = 0;
	FILE *ms;

	memset(&pool, 0, sizeof(pool));
	if (pool_create(g, o, o->tenant_id, &pool, err, sizeof(err))) {
		fprintf(stderr, "pool_create: %s\n", err);
		return 1;
	}
	n_u64 = (unsigned long long)(pool.total_size / 8u);
	marker = o->marker ? o->marker : 0xC0FFEE0123456789ULL;
	marker_v = marker;
	buf = pool.base;

	if (g->cuMemAlloc(&count_dev, sizeof(unsigned long long)) !=
	    CUDA_SUCCESS) {
		fprintf(stderr, "count alloc failed\n");
		goto out_pool;
	}
	grid = (unsigned int)((n_u64 + 255ULL) / 256ULL);
	if (grid > 1024u)
		grid = 1024u;
	if (grid < 1u)
		grid = 1u;

	/* Fill entire pool with 64-bit marker and drain (sync). */
	t0 = now_ns();
	{
		void *fargs[] = { &buf, &n_u64, &marker_v };

		rc = g->cuLaunchKernel(g->fn_fill_marker, grid, 1, 1,
				       256, 1, 1, 0, NULL, fargs, NULL);
	}
	if (rc == CUDA_SUCCESS)
		rc = g->cuCtxSynchronize();
	t1 = now_ns();
	drain_us = (double)(t1 - t0) / 1000.0;
	if (rc != CUDA_SUCCESS) {
		fprintf(stderr, "fill_marker rc=%d (%s)\n", rc,
			cuda_err_name(g, rc));
		goto out_count;
	}

	/* Scan before scrub. */
	g->cuMemsetD8(count_dev, 0, sizeof(unsigned long long));
	{
		void *sargs[] = { &buf, &n_u64, &marker_v, &count_dev };

		rc = g->cuLaunchKernel(g->fn_scan_marker, 1, 1, 1,
				       256, 1, 1, 0, NULL, sargs, NULL);
	}
	if (rc == CUDA_SUCCESS)
		rc = g->cuCtxSynchronize();
	if (rc == CUDA_SUCCESS)
		rc = g->cuMemcpyDtoH(&count_before, count_dev,
				     sizeof(unsigned long long));
	if (rc != CUDA_SUCCESS) {
		fprintf(stderr, "scan-before rc=%d (%s)\n", rc,
			cuda_err_name(g, rc));
		goto out_count;
	}

	/* Scrub to zero. */
	s0 = now_ns();
	rc = g->cuMemsetD8(pool.base, 0, pool.total_size);
	if (rc == CUDA_SUCCESS)
		rc = g->cuCtxSynchronize();
	s1 = now_ns();
	scrub_us = (double)(s1 - s0) / 1000.0;
	if (rc != CUDA_SUCCESS) {
		fprintf(stderr, "scrub rc=%d (%s)\n", rc, cuda_err_name(g, rc));
		goto out_count;
	}

	/* Scan after scrub. */
	g->cuMemsetD8(count_dev, 0, sizeof(unsigned long long));
	{
		void *sargs[] = { &buf, &n_u64, &marker_v, &count_dev };

		rc = g->cuLaunchKernel(g->fn_scan_marker, 1, 1, 1,
				       256, 1, 1, 0, NULL, sargs, NULL);
	}
	if (rc == CUDA_SUCCESS)
		rc = g->cuCtxSynchronize();
	if (rc == CUDA_SUCCESS)
		rc = g->cuMemcpyDtoH(&count_after, count_dev,
				     sizeof(unsigned long long));
	if (rc != CUDA_SUCCESS) {
		fprintf(stderr, "scan-after rc=%d (%s)\n", rc,
			cuda_err_name(g, rc));
		goto out_count;
	}

	retire_complete = (count_before == n_u64 && count_after == 0ULL);
	va_base_saved = pool.base;
	req_va_saved = pool.requested_base;
	pool_bytes_saved = pool.total_size;
	gran_saved = pool.gran;
	teardown_us = pool_destroy(g, &pool);
	memset(&pool, 0, sizeof(pool));
	g->cuMemFree(count_dev);
	count_dev = 0;

	ms = open_memstream(&buf_json, &len);
	if (ms) {
		fprintf(ms,
			"{\"mode\":\"scrub-retire\",\"tenant_id\":%" PRIu64
			",\"va_base\":\"0x%llx\",\"requested_va\":\"0x%llx\","
			"\"va_matches_requested\":%s,"
			"\"granularity\":%zu,\"pool_bytes\":%zu,"
			"\"marker\":\"0x%016llx\","
			"\"marker_count_before\":%llu,"
			"\"expected_marker_count\":%llu,"
			"\"marker_count_after_scrub\":%llu,"
			"\"drain_us\":%.3f,\"scrub_us\":%.3f,"
			"\"teardown_us\":%.3f,"
			"\"retire_complete\":%s,\"scrub_ok\":%s}",
			o->tenant_id,
			(unsigned long long)va_base_saved,
			(unsigned long long)req_va_saved,
			(va_base_saved == req_va_saved) ? "true" : "false",
			gran_saved, pool_bytes_saved, marker,
			count_before, n_u64, count_after,
			drain_us, scrub_us, teardown_us,
			retire_complete ? "true" : "false",
			(count_after == 0ULL) ? "true" : "false");
		finish_json(o->json_path, ms, &buf_json, &len);
	}
	ret = retire_complete ? 0 : 2;
	goto out;
out_count:
	if (count_dev)
		g->cuMemFree(count_dev);
out_pool:
	if (pool.base)
		pool_destroy(g, &pool);
out:
	return ret;
}

static int mode_scrub_scan(gpu_t *g, const opts_t *o)
{
	vmm_pool_t pool;
	char err[256] = "";
	CUdeviceptr count_dev = 0, buf;
	unsigned long long n_u64, marker, marker_v, count = 0;
	uint64_t t0, t1;
	double scan_us = 0.0, teardown_us = 0.0;
	CUresult rc = CUDA_SUCCESS;
	char *buf_json = NULL;
	size_t len = 0;
	FILE *ms;
	int ret = 1;

	if (!o->va_base_hint) {
		fprintf(stderr, "scrub-scan requires --va-base\n");
		return 1;
	}
	memset(&pool, 0, sizeof(pool));
	if (pool_create(g, o, o->tenant_id, &pool, err, sizeof(err))) {
		fprintf(stderr, "pool_create: %s\n", err);
		return 1;
	}
	n_u64 = (unsigned long long)(pool.total_size / 8u);
	marker = o->marker ? o->marker : 0xC0FFEE0123456789ULL;
	marker_v = marker;
	buf = pool.base;
	if (g->cuMemAlloc(&count_dev, sizeof(unsigned long long)) !=
	    CUDA_SUCCESS) {
		fprintf(stderr, "count alloc failed\n");
		goto out_pool;
	}
	g->cuMemsetD8(count_dev, 0, sizeof(unsigned long long));
	t0 = now_ns();
	{
		void *sargs[] = { &buf, &n_u64, &marker_v, &count_dev };

		rc = g->cuLaunchKernel(g->fn_scan_marker, 1, 1, 1,
				       256, 1, 1, 0, NULL, sargs, NULL);
	}
	if (rc == CUDA_SUCCESS)
		rc = g->cuCtxSynchronize();
	if (rc == CUDA_SUCCESS)
		rc = g->cuMemcpyDtoH(&count, count_dev,
				     sizeof(unsigned long long));
	t1 = now_ns();
	scan_us = (double)(t1 - t0) / 1000.0;
	if (rc != CUDA_SUCCESS) {
		fprintf(stderr, "scan rc=%d (%s)\n", rc, cuda_err_name(g, rc));
		goto out_count;
	}
	{
		CUdeviceptr va_saved = pool.base;
		CUdeviceptr req_saved = pool.requested_base;
		size_t pb_saved = pool.total_size;
		size_t gran_saved = pool.gran;

		teardown_us = pool_destroy(g, &pool);
		memset(&pool, 0, sizeof(pool));
		g->cuMemFree(count_dev);
		count_dev = 0;

		ms = open_memstream(&buf_json, &len);
		if (ms) {
			fprintf(ms,
				"{\"mode\":\"scrub-scan\",\"tenant_id\":%" PRIu64
				",\"va_base\":\"0x%llx\",\"requested_va\":\"0x%llx\","
				"\"va_matches_requested\":%s,"
				"\"granularity\":%zu,\"pool_bytes\":%zu,"
				"\"marker\":\"0x%016llx\","
				"\"marker_count\":%llu,"
				"\"scan_us\":%.3f,\"teardown_us\":%.3f,"
				"\"reuse_clean\":%s}",
				o->tenant_id,
				(unsigned long long)va_saved,
				(unsigned long long)req_saved,
				(va_saved == req_saved) ? "true" : "false",
				gran_saved, pb_saved, marker, count,
				scan_us, teardown_us,
				(count == 0ULL) ? "true" : "false");
			finish_json(o->json_path, ms, &buf_json, &len);
		}
		ret = (count == 0ULL) ? 0 : 2;
		goto out;
	}
out_count:
	if (count_dev)
		g->cuMemFree(count_dev);
out_pool:
	if (pool.base)
		pool_destroy(g, &pool);
out:
	return ret;
}

int main(int argc, char **argv)
{
	opts_t o;
	gpu_t g;

	memset(&o, 0, sizeof(o));
	o.mode = "decode";
	o.tenant_id = 1;
	o.worker_id = 1;
	o.generation = 1;
	o.other_tenant_id = 2;
	o.num_blocks = 32;
	o.block_size = 64;
	o.head_dim = 64;
	o.seq_len = 128;
	o.num_seqs = 4;
	o.iters = 200;
	o.chunks = 1;
	o.probe_n = 256;
	o.steps = 300;
	o.max_seqs = 8;
	o.request_len = 12;
	o.num_requests = 1000000000u;
	o.k_repeats = 1;
	o.inner_iters = 1;

	for (int i = 1; i < argc; i++) {
		const char *a = argv[i];

		if (!strcmp(a, "--mode") && i + 1 < argc) {
			o.mode = argv[++i];
		} else if (!strcmp(a, "--tenant-id") && i + 1 < argc) {
			o.tenant_id = strtoull(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--worker-id") && i + 1 < argc) {
			o.worker_id = strtoull(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--generation") && i + 1 < argc) {
			o.generation = strtoull(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--other-tenant-id") && i + 1 < argc) {
			o.other_tenant_id = strtoull(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--va-base") && i + 1 < argc) {
			o.va_base_hint = strtoull(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--marker") && i + 1 < argc) {
			o.marker = strtoull(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--foreign-va") && i + 1 < argc) {
			o.foreign_va = strtoull(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--tag-cookie") && i + 1 < argc) {
			o.tag_cookie = strtoull(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--num-blocks") && i + 1 < argc) {
			o.num_blocks = (uint32_t)strtoul(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--block-size") && i + 1 < argc) {
			o.block_size = (uint32_t)strtoul(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--head-dim") && i + 1 < argc) {
			o.head_dim = (uint32_t)strtoul(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--seq-len") && i + 1 < argc) {
			o.seq_len = (uint32_t)strtoul(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--num-seqs") && i + 1 < argc) {
			o.num_seqs = (uint32_t)strtoul(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--iters") && i + 1 < argc) {
			o.iters = (uint32_t)strtoul(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--chunks") && i + 1 < argc) {
			o.chunks = (uint32_t)strtoul(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--probe-n") && i + 1 < argc) {
			o.probe_n = (uint32_t)strtoul(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--chunk-bytes") && i + 1 < argc) {
			o.chunk_bytes = (size_t)strtoull(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--alloc") && i + 1 < argc) {
			const char *v = argv[++i];

			if (!strcmp(v, "plain"))
				o.alloc_plain = true;
			else if (!strcmp(v, "vmm"))
				o.alloc_plain = false;
			else {
				fprintf(stderr, "bad --alloc: %s\n", v);
				return 2;
			}
		} else if (!strcmp(a, "--steps") && i + 1 < argc) {
			o.steps = (uint32_t)strtoul(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--max-seqs") && i + 1 < argc) {
			o.max_seqs = (uint32_t)strtoul(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--request-len") && i + 1 < argc) {
			o.request_len = (uint32_t)strtoul(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--num-requests") && i + 1 < argc) {
			o.num_requests = (uint32_t)strtoul(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--k-repeats") && i + 1 < argc) {
			o.k_repeats = (uint32_t)strtoul(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--inner-iters") && i + 1 < argc) {
			o.inner_iters = (uint32_t)strtoul(argv[++i], NULL, 0);
		} else if (!strcmp(a, "--mailbox") && i + 1 < argc) {
			o.mailbox_path = argv[++i];
		} else if (!strcmp(a, "--json") && i + 1 < argc) {
			o.json_path = argv[++i];
		} else if (!strcmp(a, "--help")) {
			fprintf(stderr,
				"usage: %s --mode MODE [--tenant-id N] [--worker-id N] "
				"[--generation N] [--num-blocks B] [--block-size T] "
				"[--head-dim D] [--seq-len L] [--num-seqs S] [--iters I] "
				"[--chunks K] [--chunk-bytes C] [--va-base HEX] "
				"[--marker HEX] [--foreign-va HEX] [--probe-n N] "
				"[--mailbox PATH] [--json PATH]\n",
				argv[0]);
			return 0;
		} else {
			fprintf(stderr, "unknown/incomplete arg: %s\n", a);
			return 2;
		}
	}

	if (gpu_init(&g)) {
		fprintf(stderr, "gpu_init failed\n");
		return 1;
	}

	int rc;

	if (!strcmp(o.mode, "probe"))
		rc = mode_probe(&g, &o);
	else if (!strcmp(o.mode, "decode"))
		rc = mode_decode(&g, &o);
	else if (!strcmp(o.mode, "continuous-decode"))
		rc = mode_continuous_decode(&g, &o);
	else if (!strcmp(o.mode, "shared-decode"))
		rc = mode_shared_decode(&g, &o);
	else if (!strcmp(o.mode, "vuln-shared"))
		rc = mode_vuln_shared(&g, &o);
	else if (!strcmp(o.mode, "attack-read"))
		rc = mode_attack(&g, &o, false);
	else if (!strcmp(o.mode, "attack-write"))
		rc = mode_attack(&g, &o, true);
	else if (!strcmp(o.mode, "scrub-retire"))
		rc = mode_scrub_retire(&g, &o);
	else if (!strcmp(o.mode, "scrub-scan"))
		rc = mode_scrub_scan(&g, &o);
	else {
		fprintf(stderr, "unknown mode: %s\n", o.mode);
		rc = 2;
	}
	gpu_fini(&g);
	return rc;
}
