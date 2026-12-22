# SPDX-License-Identifier: Apache-2.0
"""Worker lifecycle adapter. No hooks on sampling, scheduling or attention."""

from copy import copy
from datetime import timedelta
import hashlib
import logging
import os
import struct

from .sdk import Session, bind


def cache_spans(caches, config):
    """Validate every strided view and register each backing storage once."""
    expected = {}
    raw = {name for group in getattr(config, "kv_cache_groups", ())
           for name, spec in getattr(group, "kv_cache_specs", {}).items()
           if getattr(spec, "has_layer_views", True) is False}
    for spec in config.kv_cache_tensors:
        if getattr(spec, "host_resident", False):
            raise ValueError("host-resident KV is outside the GPU profile")
        names = getattr(spec, "layers", None) or getattr(spec, "shared_by", None)
        if not names or spec.size <= 0:
            raise ValueError("missing KV tensor layout")
        for index, name in enumerate(names):
            if name in expected:
                raise ValueError("ambiguous KV layer")
            start = spec.offset + index * spec.layer_stride if hasattr(spec, "layer_stride") else None
            expected[name] = spec.size, start
    if not caches or caches.keys() != expected.keys() or config.num_blocks <= 0:
        raise ValueError("incomplete KV cache registration")

    allocations = set()
    devices = set()
    for name, view in caches.items():
        if not view.is_cuda or view.device.index is None:
            raise ValueError("expected CUDA cache tensors")
        devices.add(view.device.index)
        storage = view.untyped_storage()
        base, size = storage.data_ptr(), storage.nbytes()
        shape, strides = view.shape, view.stride()
        width, offset = view.element_size(), view.storage_offset()
        expected_size, start = expected[name]
        if name in raw:
            if tuple(shape) != (size,) or tuple(strides) != (1,) or width != 1:
                raise ValueError("expected a complete byte buffer")
            start = 0
        if (not shape or len(shape) != len(strides) or min(shape) <= 0 or min(strides) <= 0
                or width <= 0 or offset < 0 or size != expected_size or base <= 0
                or (start is not None and start != offset * width)
                or view.data_ptr() != base + offset * width):
            raise ValueError(f"invalid KV layout for {name}")
        last = offset + sum((n - 1) * s for n, s in zip(shape, strides, strict=True))
        if (last + 1) * width > size:
            raise ValueError(f"KV view exceeds storage for {name}")
        allocations.add((base, size))  # hybrid groups may overlay one allocation
    if len(devices) != 1:
        raise ValueError("expected one GPU per worker")
    # Torch exposes the exact buffer length. Private pages, not tokens or
    # PyTorch storage lengths, are the provider's unit of protection. Never
    # access a padding byte; vGSP must reject *any* alias of a covered frame.
    spans = []
    previous_end = 0
    for base, size in sorted(allocations):
        if base < previous_end:
            raise ValueError("partially overlapping KV allocations")
        previous_end = base + size
        start, end = base & ~4095, (previous_end + 4095) & ~4095
        if spans and start <= sum(spans[-1]):
            start, _ = spans.pop()
        spans.append((start, end - start))
    return devices.pop(), spans


def _tp(session, ranks, policy):
    if ranks == 1:
        return 0, None
    from vllm.distributed.parallel_state import get_tp_group

    return _collective(get_tp_group().cpu_group, session, ranks, policy)


def _collective(group, session, ranks, policy):
    import torch
    from torch import distributed as dist

    rank = dist.get_rank(group)
    if dist.get_world_size(group) != ranks or dist.get_backend(group) != "gloo":
        raise RuntimeError("expected a complete CPU tensor-parallel group")

    def agree(phase):
        # Use the engine's existing group, with no deserialization of peer objects.
        scope = struct.pack("<5QH", *vars(session).values(), ranks)
        digest = hashlib.sha256(scope + f"{policy}:{phase}".encode()).digest()
        msg = torch.tensor([rank, *digest], dtype=torch.uint8, device="cpu")
        rows = [torch.empty_like(msg) for _ in range(ranks)]
        timeout = timedelta(seconds=60)
        dist.monitored_barrier(group, timeout=timeout, wait_all_ranks=True)
        work = dist.all_gather(rows, msg, group=group, async_op=True)
        if not work.wait(timeout) or any(row.tolist() != [i, *digest] for i, row in enumerate(rows)):
            raise RuntimeError(f"incomplete or incompatible TP agreement: {phase}")
        return [row[0].item() for row in rows]

    return rank, agree


def _sync(gpu):
    import torch

    if torch.cuda.current_device() != gpu:
        raise RuntimeError("the cache is not on this worker's GPU")
    torch.cuda.synchronize(gpu)


class OpenKVCacheMixin:
    """Put first in the MRO of a V1 connector. All transfer hooks stay inherited."""

    def __init__(self, vllm_config, role, kv_cache_config):
        # Keep the profile out of the delegated connector's own option parser.
        config = copy(vllm_config)
        transfer = config.kv_transfer_config = copy(config.kv_transfer_config)
        extra = transfer.kv_connector_extra_config = dict(transfer.kv_connector_extra_config)
        options = dict(extra.pop("open_kv_cache"))
        self._policy = options.pop("policy", "required")
        self._pci = options.pop("pci", None)
        self._metadata = bytes.fromhex(options.pop("metadata_hex", ""))
        self._session = Session(**options)
        self._ranks = config.parallel_config.tensor_parallel_size
        self._layout = kv_cache_config
        self._worker = role.name == "WORKER"
        self._closed = False
        self.binding = None
        access = getattr(self, "kv_cache_access", None)
        if access is not None and access(transfer) != 0:  # KVCacheAccess.IN_PROCESS
            raise ValueError("exported or externally registered GPU memory is unsupported")
        if (self._policy not in ("required", "optional") or role.name not in ("WORKER", "SCHEDULER")
                or not 1 <= self._ranks <= 64 or config.parallel_config.world_size != self._ranks
                or getattr(config.parallel_config, "data_parallel_size", 1) != 1
                or getattr(config.cache_config, "enable_extensible_kv_cache", False)
                or getattr(config.model_config, "enable_sleep_mode", False)
                or os.environ.get("CUDA_MPS_PIPE_DIRECTORY")):
            raise ValueError("expected a fixed private cache and one TP group per domain")
        super().__init__(config, role, kv_cache_config)

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config):
        return False  # v1 has no protocol for transparent remapping

    def register_kv_caches(self, kv_caches):
        if not self._worker or self._closed or self.binding is not None:
            raise RuntimeError("expected a fresh worker")
        self._gpu, self._spans = cache_spans(kv_caches, self._layout)
        _sync(self._gpu)
        rank, agree = _tp(self._session, self._ranks, self._policy)
        self.binding = bind(self._session, self._spans, policy=self._policy, pci=self._pci,
                            rank=rank, ranks=self._ranks, agree=agree, metadata=self._metadata)
        try:
            result = super().register_kv_caches(kv_caches)
            if cache_spans(kv_caches, self._layout) != (self._gpu, self._spans):
                raise RuntimeError("connector replaced the registered cache")
            logging.getLogger(__name__).info("Open KV Cache: rank=%s admitted=%s",
                                             rank, self.binding.admitted)
            return result
        except BaseException:
            self.binding.abort()
            raise

    def on_kv_cache_ready(self):
        try:
            ready = getattr(super(), "on_kv_cache_ready", None)
            if ready:
                ready()
            if self._worker:
                if self.binding is None:
                    raise RuntimeError("engine skipped cache registration")
                if self.binding.receipt:
                    _sync(self._gpu)
                    self.binding.audit()
        except BaseException:
            if self.binding:
                self.binding.abort()
            raise

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        try:
            super().shutdown()  # finish the provider's outstanding transfers first
            if self.binding:
                _sync(self._gpu)
                self.binding.stop()
        except BaseException:
            if self.binding:
                self.binding.abort()
            raise
