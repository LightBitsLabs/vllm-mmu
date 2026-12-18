// SPDX-License-Identifier: BSD-3-Clause
/*
 * paged_attn_kernel.cu - PagedAttention decode, foreign-VA probe, marker
 *                        fill/scan, and scrub kernels for vllm-fort.
 *
 * Compiled to PTX by the Makefile (nvcc -ptx) and JIT-loaded by kv_worker.c
 * through the CUDA driver API (no CUDA runtime dependency in the worker).
 */

extern "C" {

/*
 * PagedAttention-style decode gather:
 *   out[seq][d] = (1/seq_len) * sum_t (V[block(t), local_t, d] +
 *                                     K[block(t), local_t, d]) * q[seq][d]
 * Values are small integers so float accumulation is bit-exact vs the CPU
 * reference in the same token order.
 */
__global__ void pa_decode_kernel(
	const float *__restrict__ k_cache,
	const float *__restrict__ v_cache,
	const int *__restrict__ block_tables,
	const float *__restrict__ q,
	float *__restrict__ out,
	int num_seqs,
	int seq_len,
	int block_size,
	int max_blocks,
	int head_dim,
	int inner_iters)
{
	const int seq = blockIdx.x;
	const int d = threadIdx.x;

	if (seq >= num_seqs || d >= head_dim)
		return;

	const float qv = q[seq * head_dim + d];
	float result = 0.0f;

	for (int rep = 0; rep < inner_iters; rep++) {
		float accum = 0.0f;

		for (int t = 0; t < seq_len; ++t) {
			const int blk =
				block_tables[seq * max_blocks + (t / block_size)];
			const int off =
				(blk * block_size + (t % block_size)) * head_dim + d;

			accum += (v_cache[off] + k_cache[off]) * qv;
		}
		result = accum / (float)seq_len;
	}
	out[seq * head_dim + d] = result;
}

/* Read probe: sequentially sum @n floats at an arbitrary (possibly foreign)
 * VA. Launched as <<<1,1>>> so the float accumulation order matches the CPU
 * reference exactly and a single foreign access is enough to fault. */
__global__ void probe_read_kernel(
	const float *__restrict__ foreign,
	float *__restrict__ sink,
	int n)
{
	float s = 0.0f;

	for (int j = 0; j < n; j++)
		s += foreign[j];
	sink[0] = s;
}

/* Write probe: write one float through an arbitrary (possibly foreign) VA. */
__global__ void probe_write_kernel(float *dst, float value)
{
	if (threadIdx.x == 0 && blockIdx.x == 0)
		dst[0] = value;
}

/* Fill a 64-bit-marker buffer across the whole pool. */
__global__ void fill_marker_kernel(
	unsigned long long *buf,
	unsigned long long n_u64,
	unsigned long long marker)
{
	const unsigned long long stride =
		(unsigned long long)gridDim.x * blockDim.x;
	unsigned long long i =
		(unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;

	for (; i < n_u64; i += stride)
		buf[i] = marker;
}

/* Count 64-bit marker occurrences in a pool using one block + atomicAdd. */
__global__ void scan_marker_kernel(
	const unsigned long long *buf,
	unsigned long long n_u64,
	unsigned long long marker,
	unsigned long long *count)
{
	for (unsigned long long i = threadIdx.x; i < n_u64;
	     i += (unsigned long long)blockDim.x) {
		if (buf[i] == marker)
			atomicAdd(count, 1ULL);
	}
}

} /* extern "C" */
