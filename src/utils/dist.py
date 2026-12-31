# Copyright 2026 The StageVLN Authors.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Minimal torch.distributed helpers for multi-GPU evaluation launched with torchrun."""

import builtins
import datetime
import os

import torch
import torch.distributed as dist


def is_dist_avail_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    return dist.get_world_size() if is_dist_avail_and_initialized() else 1


def get_rank() -> int:
    return dist.get_rank() if is_dist_avail_and_initialized() else 0


def _silence_non_master_print(is_master: bool):
    """Only rank 0 prints, unless print(..., force=True) is used."""
    builtin_print = builtins.print

    def print(*args, **kwargs):
        force = kwargs.pop("force", False)
        if is_master or force:
            builtin_print(f"[{datetime.datetime.now().time()}] ", end="")
            builtin_print(*args, **kwargs)

    builtins.print = print


def init_distributed_mode(args):
    """Initialise NCCL from the torchrun environment; fall back to a single process."""
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        args.distributed = False
        _silence_non_master_print(True)
        print("Not using distributed mode")
        return
    args.rank = int(os.environ["RANK"])
    args.world_size = int(os.environ["WORLD_SIZE"])
    args.gpu = args.local_rank = int(os.environ["LOCAL_RANK"])
    args.distributed = True
    torch.cuda.set_device(args.gpu)
    dist.init_process_group(
        backend="nccl",
        init_method=args.dist_url,
        world_size=args.world_size,
        rank=args.rank,
        timeout=datetime.timedelta(hours=2),
    )
    dist.barrier()
    _silence_non_master_print(args.rank == 0)
