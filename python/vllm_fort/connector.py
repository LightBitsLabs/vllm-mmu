# SPDX-License-Identifier: Apache-2.0
"""Reference V1 plugins loaded by kv_connector_module_path."""

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector

from .v1 import OpenKVCacheMixin


class FortOffloadingConnector(OpenKVCacheMixin, OffloadingConnector):
    """Stock offloading, plus the Open KV Cache GPU profile at registration."""


class _DirectBase(KVConnectorBase_V1, SupportsHMA):
    """No-op data plane for pure GPU-MMU isolation with zero CPU offload RAM."""

    def start_load_kv(self, forward_context, **kwargs):
        return None

    def wait_for_layer_load(self, layer_name):
        return None

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        return None

    def wait_for_save(self):
        return None

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        return None

    def build_connector_meta(self, scheduler_output):
        return KVConnectorMetadata()

    def request_finished_all_groups(self, request, block_ids):
        return False, None


class FortDirectConnector(OpenKVCacheMixin, _DirectBase):
    """Zero-offload V1 connector enforcing the Open KV Cache GPU profile only."""
