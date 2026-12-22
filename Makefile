# SPDX-License-Identifier: Apache-2.0
PYTHON ?= python3
CONNECTOR ?= offloading_adapter:worker
export PYTHONPATH := $(CURDIR)/python:$(CURDIR)/tests:$(PYTHONPATH)

.PHONY: test test-unit test-connector test-tp test-rust test-interop test-isolation test-speed

# No hardware access, driver changes or network downloads in the default suite.
test: test-unit test-rust test-connector test-tp

test-unit:
	$(PYTHON) -m unittest -v test_sdk test_evidence

test-connector:
	CUDA_VISIBLE_DEVICES='' VLLM_NO_USAGE_STATS=1 $(PYTHON) -m vllm_fort.conformance $(CONNECTOR)

test-tp:
	CUDA_VISIBLE_DEVICES='' GLOO_SOCKET_IFNAME=lo $(PYTHON) -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 tests/tp_agreement.py

test-rust:
	cargo test --manifest-path rust/Cargo.toml --locked --offline

test-interop:
	@test -x "$(VGSP_TEST)" || { echo 'Set VGSP_TEST to the built test_vgsp_open_kv executable'; exit 1; }
	VGSP_TEST="$(abspath $(VGSP_TEST))" $(PYTHON) -m unittest -v test_sdk.TestSDK.test_golden

# Live commands are opt-in. See docs/TESTING.md for inputs and scope.
test-isolation:
	$(PYTHON) tests/isolation.py verify --run "$(RUN)" --before $(BEFORE) --after $(AFTER)

test-speed:
	$(PYTHON) tests/soak_real_vllm_ab.py compare "$(NATIVE)" "$(CANDIDATE)" --before $(BEFORE) --after $(AFTER)
