# SPDX-License-Identifier: Apache-2.0
"""MTP draft LM head: Q2/G64 screens per shard, native BF12+CSR rescores the shortlist."""

from __future__ import annotations

import os

import torch

from ml5_spark import sm121

MAX_ROWS = int(os.environ.get("VLLM_ML5_MTP_DRAFT_LMHEAD_MAX_M", "0"))
RESCORE_TOPK = int(os.environ.get("VLLM_ML5_DRAFT_RESCORE_TOPK", "0"))
# Far below any real logit, exact in BF16 and FP32, avoiding -inf - (-inf) NaNs in block verification.
_NEVER = -float(1 << 20)


def candidates(x, screen, packed, start, topk_fn, k: int = 32):
    """Rescore each shard's top-k candidates with exact native BF12+CSR before one tiny TP exchange."""
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or screen.ndim != 2
        or screen.shape[0] != len(x)
        or screen.device != x.device
        or k <= 0
        or not k <= screen.shape[1] <= packed.out_features
        or packed.in_features != x.shape[1]
        or x.device != packed.packed_dense.device
    ):
        raise ValueError("MTP hidden states and native shard disagree")
    _, ids = topk_fn(screen, k)
    ids = ids.long().contiguous()
    packet = x.new_empty((len(x), 2, k), dtype=torch.float32)
    lut = bytes(packed.exp_lut)
    stream = torch.cuda.current_stream(x.device).cuda_stream if x.is_cuda else 0
    csr_ptr = packed.csr_col_val.data_ptr() if packed.csr_col_val.numel() else 0
    sm121._check(
        sm121.library().ml5_draft_rescore(
            stream,
            x.data_ptr(),
            ids.data_ptr(),
            packed.packed_dense.data_ptr(),
            packed.csr_row_ptr.data_ptr(),
            csr_ptr,
            int.from_bytes(lut[:8], "little"),
            int.from_bytes(lut[8:], "little"),
            x.shape[1],
            start,
            len(x),
            k,
            packet.data_ptr(),
        )
    )
    return packet


def scaled(packet, dtype: torch.dtype, scale: float):
    """The candidates' ids and logits, rounded as the draft logits cache has them."""
    ids, exact = packet.unbind(1)
    return ids.int(), (exact * scale if scale != 1.0 else exact).to(dtype)


def shortlist(packet, vocab: int, *, dtype: torch.dtype = torch.bfloat16, scale: float = 1.0):
    """Scatter every rank's exact native BF12+CSR shortlist logits into a vocab buffer.

    Shards own strictly disjoint token-id ranges, so scattering all ``k * tp``
    exact logits is 100% deterministic across TP ranks, skips a global sort,
    preserves exact argmax even when 2-bit screening misranks across shards, and
    matches ``DraftLogitsCache.dtype`` with finite ``-2^20`` background logits.
    """
    ids, exact = scaled(packet, dtype, scale)
    logits = packet.new_full((len(packet), vocab), _NEVER, dtype=dtype)
    return logits.scatter_(1, ids.long(), exact)


def rescores(head, x, processor) -> bool:
    """Whether the drafts of these hidden states come from the shortlist."""
    return (
        hasattr(head, "_ml5_native")
        and os.environ.get("VLLM_ML5_MTP_DRAFT_LMHEAD_BITS") == "2"
        and RESCORE_TOPK > 0
        and getattr(head, "bias", None) is None
        and (native := head._ml5_native()) is not None
        and hasattr(native, "_bf12_csr_weight")
        and (MAX_ROWS <= 0 or len(x) <= MAX_ROWS)
        and processor.soft_cap is None
    )


def draft_packet(head, x, processor):
    """Every rank's candidates, `[rows, 2, k * tp]`: token ids, and their exact logits before the scale."""
    from vllm.distributed import tensor_model_parallel_all_gather
    from vllm.model_executor.layers.logits_processor import _topk

    flat = x.reshape(-1, x.shape[-1]).contiguous()
    shard = head.shard_indices
    size = min(shard.num_org_elements, processor.org_vocab_size - shard.org_vocab_start_index)
    k = min(RESCORE_TOPK or 32, size)
    screen = head.quant_method.apply(head, flat)[:, :size].contiguous()
    packed = head._ml5_native()._bf12_csr_weight
    packet = candidates(flat, screen, packed, shard.org_vocab_start_index, _topk, k=k)
    if head.tp_size > 1:
        packet = tensor_model_parallel_all_gather(packet, -1)
    return packet


def draft_logits(head, x, processor):
    out_dtype = getattr(processor, "head_dtype", None) or x.dtype
    logits = shortlist(draft_packet(head, x, processor), processor.org_vocab_size, dtype=out_dtype, scale=processor.scale)
    return logits.view(*x.shape[:-1], processor.org_vocab_size)
