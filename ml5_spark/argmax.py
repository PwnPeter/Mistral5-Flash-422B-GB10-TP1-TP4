# SPDX-License-Identifier: Apache-2.0
"""One eight-byte (float32, int32) record per token, gathered in TP rank order."""

import os

import torch

from .ring_kernels import check, kernels, stream

ENABLED = os.getenv("VLLM_ML5_ARGMAX", "1") != "0" and os.getenv("VLLM_ML5_SM121_WIDE", "1") != "0"


def sharded_argmax(logits, vocab_start, tp_size, comm):
    """Return None before posting anything if the ordinary logits path is needed."""
    if (not ENABLED or logits.ndim != 2 or logits.dtype not in (torch.float32, torch.bfloat16)
            or not logits.is_contiguous() or not 1 <= tp_size <= 4
            or not 1 <= logits.shape[0] <= 32 or not logits.shape[1]
            or not 0 <= vocab_start <= 0x7fffffff - logits.shape[1]):
        return None
    if tp_size == 1:
        return logits.argmax(-1) + vocab_start
    lib = kernels(logits)
    if lib is None:
        return None
    rows, cols = logits.shape
    packets = torch.empty((1, rows + rows % 2), dtype=torch.int64, device=logits.device)
    current = stream(logits)
    check(lib.ml5_local_argmax_pack(current, logits.data_ptr(), packets.data_ptr(),
                                    rows, cols, vocab_start, logits.element_size()))
    # dim=0 keeps a whole aligned shard contiguous in Sparknet's direct gather layout.
    if comm is not None and not comm.disabled and comm.world_size == tp_size and comm.should_all_gather(packets, 0):
        gathered = comm.all_gather(packets, dim=0)
    else:
        from vllm.distributed import tensor_model_parallel_all_gather

        gathered = tensor_model_parallel_all_gather(packets, dim=0)
    if (gathered.shape != (tp_size, packets.shape[1]) or gathered.dtype != packets.dtype
            or gathered.device != packets.device or not gathered.is_contiguous()):
        raise RuntimeError("Invalid TP argmax packet layout")
    tokens = torch.empty(rows, device=logits.device, dtype=torch.int64)
    check(lib.ml5_reduce_argmax_packets(current, gathered.data_ptr(), tokens.data_ptr(), rows, tp_size))
    return tokens
