# SPDX-License-Identifier: Apache-2.0
"""CPU-only V1 contract fixture. Use the installed connector, stub only data transfer."""

from types import SimpleNamespace as NS

from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager


def worker(profile, layout, open_device):
    transfer = KVTransferConfig(
        kv_connector="FortOffloadingConnector", kv_connector_module_path="vllm_fort.connector",
        kv_role="kv_both", kv_connector_extra_config={"cpu_bytes_to_use": 1 << 24,
                                                    "open_kv_cache": profile})
    parallel = NS(rank=0, world_size=1, local_world_size=1, tensor_parallel_size=1,
                  pipeline_parallel_size=1, prefill_context_parallel_size=1,
                  decode_context_parallel_size=1, data_parallel_size=1,
                  data_parallel_index=0, data_parallel_rank_local=0)
    config = NS(kv_transfer_config=transfer, kv_events_config=None,
                parallel_config=parallel, scheduler_config=NS(disable_hybrid_kv_cache_manager=False),
                model_config=NS(use_mla=False, model="fixture", dtype="fp16", max_model_len=1024),
                cache_config=NS(block_size=64, prefix_match_unit=None, enable_prefix_caching=True,
                                cache_dtype="auto", kv_cache_layout=None))
    layout.kv_cache_groups = [NS(manager_cls=FullAttentionManager, layer_names=["k", "v", "overlay"],
                                 manager_config=NS(params=None), dcp_sharded=False, block_size=64)]
    layout.prefix_cacheable_group_ids = (0,)
    layout.hisparse_host_num_blocks = None
    layout.kv_tp_replicas = 1
    connector = KVConnectorFactory.create_connector(config, KVConnectorRole.WORKER, layout)
    if not isinstance(connector, OffloadingConnector) or not KVConnectorFactory.supports_hma_config(transfer):
        raise AssertionError("not the expected HMA-capable V1 sample")
    for method in ("start_load_kv", "save_kv_layer", "request_finished_all_groups", "wait_for_save"):
        if getattr(type(connector), method) is not getattr(OffloadingConnector, method):
            raise AssertionError(f"data path changed: {method}")
    if "open_kv_cache" not in transfer.kv_connector_extra_config:
        raise AssertionError("connector modified the engine configuration")
    connector.connector_worker = NS(register_kv_caches=lambda caches: None, shutdown=lambda: None)
    return connector
