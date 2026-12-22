# SPDX-License-Identifier: Apache-2.0
"""Optional V1 adapter. Inferra remains the data plane; vGSP owns the lease."""

from copy import copy
from hashlib import sha256
from pathlib import Path
import struct

from lcf_vllm_connector.connector import LcfVllmConnectorV1

from .sdk import Session
from .v1 import OpenKVCacheMixin


class FortInferraConnector(OpenKVCacheMixin, LcfVllmConnectorV1):
    def __init__(self, vllm_config, role, kv_cache_config):
        config = copy(vllm_config)
        transfer = config.kv_transfer_config = copy(config.kv_transfer_config)
        extra = transfer.kv_connector_extra_config = dict(transfer.kv_connector_extra_config)
        if (transfer.kv_role != "kv_both" or transfer.kv_load_failure_policy != "recompute"
                or not Path(extra["lcf_ipc_path"]).is_absolute()):
            raise ValueError("expected kv_both, recompute and a private Inferra IPC path")
        profile = extra["open_kv_cache"]
        scope = Session(**{k: profile[k] for k in Session.__annotations__})
        namespace = sha256(b"fort-v1\0" + struct.pack("<5Q", *vars(scope).values())).hexdigest()
        for key, value in (("lcf_namespace", namespace), ("lcf_tenant_id", str(scope.tenant_id))):
            if extra.setdefault(key, value) != value:
                raise ValueError(f"inconsistent Inferra scope: {key}")
        super().__init__(config, role, kv_cache_config)
