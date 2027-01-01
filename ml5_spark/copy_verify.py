# SPDX-License-Identifier: Apache-2.0
"""ML5 adaptation of NemoChonk-Engine's nc_fused_multi.h and GDP conv ring."""

from __future__ import annotations

import os
from array import array
from dataclasses import dataclass

DRAFT_MAX_K = 6
GDP_RING_SLOTS = 8
assert GDP_RING_SLOTS >= DRAFT_MAX_K + 1
COPY_SUFFIX = int(os.getenv("VLLM_ML5_COPY_SUFFIX", "1"))
MAX_ROWS = min(32, int(os.getenv("ML5_PAGER_STEP_TOKENS", "32")))


@dataclass
class DeepCopyPromoLane:
    used_k: int
    copy_k: int
    match_len: int
    kv_headroom: int
    tool_or_close: bool = False


def multi_r_cap(B: int) -> int:
    return max(0, min(32, B * (7 if B <= 3 else 5)))


def deep_copy_promotion_target(B: int, match_len: int, copy_k: int, kv_headroom: int) -> int:
    k = min(copy_k, DRAFT_MAX_K, kv_headroom)
    return k if 1 <= B <= 6 and match_len >= 6 and k >= 4 else 0


def plan_deep_copy_promotions(lanes: list[DeepCopyPromoLane], planned_rcap: int, max_packed_rows: int) -> int:
    """Promote in place, strongest match first. Ties keep scheduler order."""
    active = [lane for lane in lanes if not lane.tool_or_close]
    copies = [lane for lane in active if lane.used_k > 0 and lane.copy_k > 0]
    rows = len(lanes) + sum(lane.used_k for lane in active)
    cap = min(max_packed_rows, 32)
    if len(copies) != len(active):
        cap = min(cap, planned_rcap)
    for lane in sorted(copies, key=lambda lane: -lane.match_len):
        target = deep_copy_promotion_target(len(lanes), lane.match_len, lane.copy_k, lane.kv_headroom)
        extra = target - lane.used_k
        if extra > 0 and rows + extra <= cap:
            lane.used_k = target
            rows += extra
    return rows


def _suffix(tokens, minimum):
    """Longest, then most recent, aligned int32 match, capped like ml5_copy_suffix."""
    if len(tokens) <= minimum or minimum > 32:
        return 0, 0
    data = tokens.tobytes() if isinstance(tokens, array) else array("i", tokens).tobytes()
    length, period, stop = minimum, 0, len(data) - 4
    while length <= 32:
        at = data.rfind(data[-4 * length:], 0, stop)
        if at < 0:
            break
        if at % 4:
            stop = at + 4 * length - 1
            continue
        period = len(tokens) - at // 4 - length
        while length < 32 and length + period < len(tokens) and tokens[-1 - length] == tokens[-1 - length - period]:
            length += 1
        length += 1
        stop = len(data) - 4
    return (length - 1, period) if period else (0, 0)


def copy_windows(running, max_spec_tokens, max_model_len, budget, trim):
    """Plan verification from committed histories only, before vLLM budgets KV.

    The scheduler broadcasts periods, never rank-local guesses. A worker advances
    the copy source by exactly the tokens accepted by any in-flight async step.
    """
    B = len(running)
    if COPY_SUFFIX <= 0 or not 1 <= B <= 6 or not 4 <= max_spec_tokens <= DRAFT_MAX_K:
        return {}
    lanes, periods = [], []
    for req in running:
        k = len(req.spec_token_ids)
        if req.is_prefill_chunk or req.num_tokens + req.num_output_placeholders - req.num_computed_tokens != 1:
            return {}
        room = min(max_model_len - req.num_computed_tokens - 2,
                   req.max_tokens - req.num_output_tokens - req.num_output_placeholders - 1)
        match = period = 0
        if (0 < k < max_spec_tokens and room >= 4 and req.request_id not in trim
                and not req.use_structured_output and not req.mm_features and req.prompt_embeds is None):
            match, period = _suffix(req.prefill_token_ids, max(6, COPY_SUFFIX))
        lanes.append(DeepCopyPromoLane(k, max_spec_tokens if period else 0, match, room, k == 0))
        periods.append(period)
    plan_deep_copy_promotions(lanes, multi_r_cap(B), min(MAX_ROWS, budget))
    return {req.request_id: (lane.used_k, period, req.sampling_params.temperature != 0)
            for req, lane, period in zip(running, lanes, periods) if lane.used_k > len(req.spec_token_ids)}


def install_copies(windows, scheduled, states, cache):
    """Install pure copy proposals and their point masses before the verifier reads them.

    The period comes from the committed history. If the tokens accepted since then broke the
    repetition, the drafts that are there stay, and the copy only fills the rows that have none.
    """
    import torch

    for request, (_, period, sampled) in windows.items():
        k = len(scheduled.get(request, ()))
        if not k:  # preempted or no remaining row budget
            continue
        slot = states.req_id_to_index[request]
        drafts = states.draft_tokens[slot]
        history, end = states.all_token_ids.gpu[slot], states.total_len.gpu[slot]
        tokens = history.gather(0, end - period + torch.arange(k, device=drafts.device) % period).long()
        recent = end - 1 - torch.arange(max(6, COPY_SUFFIX), device=drafts.device)
        repeats = (history.gather(0, recent) == history.gather(0, recent - period)).all()
        copied = repeats | (drafts[:k] < 0)
        drafts[:k] = torch.where(copied, tokens, drafts[:k])
        drafts[k:].fill_(-1)
        if not sampled or cache is None:
            continue
        if cache.row_mapping is None:
            row = slice(slot, slot + 1)
        elif cache.shard_mapping_np[slot] == cache._shard_idx:
            # A skipped lane may have lost its row. Preserve its new owner's logits.
            row = cache.row_mapping[slot:slot + 1].long()  # not a scalar, which the host would have to wait for
            copied = copied & (cache.inverse_row_mapping[row] == slot)
        else:
            continue
        logits = cache.values[row, :k]
        certain = torch.full_like(logits, -(2**20)).scatter_(2, tokens[None, :, None], 0)
        cache.values[row, :k] = torch.where(copied[None, :, None], certain, logits)


class GdpConvRing:
    """Width-four BF16 histories. Slot head+1 is the anchor, head+1+k follows draft k."""

    def __init__(self, initial):
        import torch
        from .ring_kernels import kernels

        if initial.ndim != 3 or initial.shape[-1] != 3 or initial.dtype != torch.bfloat16 or not initial.numel():
            raise ValueError("expected BF16 [lanes, channels, 3] conv histories")
        self.lib = kernels(initial)
        if self.lib is None:
            raise RuntimeError("GDP ring requires the ML5 ring kernels")
        lanes, channels, _ = initial.shape
        self.states = initial.new_empty(lanes, GDP_RING_SLOTS, channels, 3)
        self.states[:, 0].copy_(initial)
        self.heads = torch.zeros(lanes, device=initial.device, dtype=torch.int32)
        self.pending = 0

    def step(self, inputs):
        """Write all possible next histories once, retaining the current head."""
        from .ring_kernels import check, stream

        lanes, _, channels, _ = self.states.shape
        if (self.pending or inputs.ndim != 3 or inputs.shape[0] != lanes or inputs.shape[2] != channels
                or not 1 <= inputs.shape[1] <= DRAFT_MAX_K + 1 or inputs.device != self.states.device
                or inputs.dtype != self.states.dtype or not inputs.is_contiguous()):
            raise ValueError("expected one new contiguous [lanes, 1+K, channels] window")
        check(self.lib.ml5_gdp_conv_ring_step(stream(inputs), self.states.data_ptr(), self.heads.data_ptr(),
                                             inputs.data_ptr(), lanes, inputs.shape[1], channels))
        self.pending = inputs.shape[1]

    def rollback(self, accepted):
        """Select one slot per lane, without touching any BF16 data."""
        import torch
        from .ring_kernels import check, stream

        if isinstance(accepted, int):
            accepted = [accepted] * len(self.heads)
        if not isinstance(accepted, torch.Tensor):
            accepted = torch.tensor(accepted, dtype=torch.int32, device=self.heads.device)
        if (not self.pending or accepted.shape != self.heads.shape or accepted.dtype != self.heads.dtype
                or accepted.device != self.heads.device or not accepted.is_contiguous()):
            raise ValueError("expected one accepted draft count per pending window")
        torch._assert_async(((accepted >= 0) & (accepted < self.pending)).all(), "invalid accepted draft count")
        check(self.lib.ml5_gdp_conv_ring_rollback(stream(self.heads), self.heads.data_ptr(),
                                                 accepted.data_ptr(), len(self.heads)))
        self.pending = 0
