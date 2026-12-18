# vllm-fort - tenant-exclusive PagedAttention KV cache for Open-IOV vGSP
CC ?= gcc
NVCC ?= nvcc
NVCC_ARCH ?= sm_75
CFLAGS ?= -O2 -Wall -Wextra -std=gnu11
BUILD := build
OPENIOV ?= ../open-iov

.PHONY: all clean test test-unit test-isolation test-speed ptx

all: $(BUILD)/vllm_kv_worker $(BUILD)/test_abi_contract

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/paged_attn.ptx: src/paged_attn_kernel.cu | $(BUILD)
	$(NVCC) -ptx -arch=$(NVCC_ARCH) -o $@ $<

$(BUILD)/paged_attn_ptx.h: $(BUILD)/paged_attn.ptx scripts/gen_ptx_header.py | $(BUILD)
	python3 scripts/gen_ptx_header.py $< $@

$(BUILD)/vllm_kv_worker: src/kv_worker.c src/vllm_fort_core.h include/vllm_fort_vgsp_abi.h $(BUILD)/paged_attn_ptx.h | $(BUILD)
	$(CC) $(CFLAGS) -Iinclude -Isrc -o $@ src/kv_worker.c -ldl -lm

$(BUILD)/test_abi_contract: tests/test_abi_contract.c src/vllm_fort_core.h include/vllm_fort_vgsp_abi.h | $(BUILD)
	$(CC) $(CFLAGS) -Iinclude -Isrc -o $@ tests/test_abi_contract.c

ptx: $(BUILD)/paged_attn_ptx.h

test-unit: all
	@echo "== ABI v1 self contract =="
	./$(BUILD)/test_abi_contract
	@echo "== Python control-plane unit tests =="
	python3 tests/test_unit.py
	@echo "== Cross-repo ABI parity (vllm-fort vs open-iov vgsp.ko) =="
	python3 tests/test_abi_parity.py
	@if [ -x "$(OPENIOV)/userspace/tests/test_vgsp_kv_isolation" ]; then \
		echo "== vGSP kernel-core isolation unit tests =="; \
		$(OPENIOV)/userspace/tests/test_vgsp_kv_isolation; \
	else \
		echo "-- skipping vGSP kernel-core test (not built at $(OPENIOV))"; \
	fi

test-isolation: all
	python3 tests/test_isolation_e2e.py

test-speed: all
	python3 tests/test_speed_gate.py

test: test-unit test-isolation test-speed

clean:
	rm -rf $(BUILD)/* artifacts/*
