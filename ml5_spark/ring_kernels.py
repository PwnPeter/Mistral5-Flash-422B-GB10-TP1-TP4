# SPDX-License-Identifier: Apache-2.0
"""ctypes loader for libml5_ring_kernels.so (8*T inline RDMA argmax & GDP conv ring)."""

from __future__ import annotations

import ctypes as ct
import os
from functools import cache
from pathlib import Path

import torch

_ABI_VERSION = (20 << 16) | 8  # (abi_major << 16) | sizeof(Pair)


@cache
def library():
    path = os.getenv("ML5_RING_LIB") or Path(__file__).with_name("libml5_ring_kernels.so")
    if not Path(path).is_file():
        return None
    lib = ct.CDLL(str(path))
    if lib.ml5_ring_abi() != _ABI_VERSION:
        raise RuntimeError("libml5_ring_kernels.so ABI mismatch")
    lib.cpu = bool(lib.ml5_ring_cpu_shim())
    ptr = ct.c_void_p
    lib.ml5_local_argmax_pack.argtypes = [ptr] * 3 + [ct.c_int] * 4
    lib.ml5_reduce_argmax_packets.argtypes = [ptr] * 3 + [ct.c_int] * 2
    lib.ml5_gdp_conv_ring_step.argtypes = [ptr] * 4 + [ct.c_int] * 3
    lib.ml5_gdp_conv_ring_rollback.argtypes = [ptr] * 3 + [ct.c_int]
    return lib


def kernels(tensor):
    lib = library()
    if lib is None:
        return None
    if lib.cpu:
        return lib if tensor.device.type == "cpu" else None
    if tensor.is_cuda and torch.cuda.get_device_capability(tensor.device) == (12, 1):
        return lib
    return None


def stream(tensor):
    return torch.cuda.current_stream(tensor.device).cuda_stream if tensor.is_cuda else None


def check(status):
    if status:
        raise RuntimeError(f"ML5 ring kernel launch failed (CUDA error {status})")
