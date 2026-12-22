# SPDX-License-Identifier: Apache-2.0
"""Two real CPU ranks, no GPU or simulated measurements."""
from datetime import timedelta

import torch.distributed as dist

from vllm_fort import Session
from vllm_fort.v1 import _collective


def main():
    dist.init_process_group("gloo", timeout=timedelta(seconds=25))
    try:
        for mismatch in (None, "generation", "epoch", "route"):
            rank = dist.get_rank()
            session = Session(1, 2, 3, 4 + rank * (mismatch == "epoch"), 5 + rank * (mismatch == "generation"))
            _, agree = _collective(dist.group.WORLD, session, 2, "required")
            try:
                peers = agree("prepared:2" if rank and mismatch == "route" else "prepared:1")
            except RuntimeError as error:
                if not mismatch or "incompatible TP agreement" not in str(error):
                    raise
            else:
                if mismatch or peers != [0, 1]:
                    raise AssertionError(f"incorrect rank agreement: {mismatch=}, {peers=}")
        print(f"rank {rank}: agreement and divergent epoch/generation/route checks passed")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
