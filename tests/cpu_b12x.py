"""b12x.moe.fused_moe on a machine without a GPU, for vLLM's own b12x backend: its MXFP4 packing is b12x's code, and its
kernels are a function that the test gives. It computes with what it finds in the packed weights."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from types import SimpleNamespace
from typing import Any

import patched
import spark
import torch

_b12x = patched.pieces(
    spark.SITE / "flashinfer/experimental/b12x/moe/fused_moe/_impl.py",
    "_PreparedW4A8Weights", "_prepare_w4a8_from_e8m0_source", "_require_unit_weight_alphas", "_as_e8m0_k32_grid", "_tensor_numel",
    "_w4a8_rp_shape", "_w4a8_sfb_shape", "_logical_weight_to_w4a8_rp_inplace", "_copy_qweight_to_w4a8_rp_inplace",
    "_validate_e8m0_scale_w4a8_convertible", "_e8m0_scale_to_w4a8_sfb_inplace", "_copy_scale_grid_to_w4a8_sfb_inplace",
    torch=torch, dataclass=dataclass, W4A8_DEFAULT_WEIGHT_PACK="standard", W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT="canonical_presplit",
    # What it says about our one activation, which has no gate, and format.
    _activation_w1_rows=lambda activation, neurons: neurons, is_gated_moe_activation=lambda activation: False,
    **dict.fromkeys(("normalize_moe_activation", "normalize_w4a8_weight_pack", "_normalize_fp4_source_format",
                     "_normalize_w13_layout"), lambda name: name),
    _normalize_w13_layout_for_activation=lambda activation, layout: layout,
)  # fmt: skip


def _pack_codes(codes: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
    return _b12x._logical_weight_to_w4a8_rp_inplace(codes, size_k=columns, size_n=rows)


def _pack_scales(scales: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
    return _b12x._e8m0_scale_to_w4a8_sfb_inplace(scales, weight_E=1, rows=rows, k_dim=columns)


@cache
def _places(rows: int, columns: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Which word of codes and which scale of a matrix b12x's packing puts where: it packs their numbers."""
    words = torch.arange(rows * columns // 8, dtype=torch.int32)
    words = _pack_codes(words.view(torch.uint8).view(1, rows, columns // 2), rows, columns).flatten().long()
    scales, number = torch.zeros(rows * columns // 32, dtype=torch.long), torch.arange(rows * columns // 32)
    for unit in (1, 200, 40000):  # a scale is less than 248
        digits = (number // unit % 200).to(torch.uint8).view(1, rows, columns // 32)
        scales += unit * _pack_scales(digits, rows, columns).contiguous().view(torch.uint8).flatten().long()
    return words, scales


def unpacked(codes: torch.Tensor, scales: torch.Tensor, rows: int, columns: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The codes [rows, columns / 2] and scales [rows, columns / 32] of a matrix from b12x's order."""
    word_places, scale_places = _places(rows, columns)
    words, bytes_ = torch.empty(len(word_places), dtype=torch.int32), torch.empty(len(scale_places), dtype=torch.uint8)
    words[word_places] = codes.flatten()
    bytes_[scale_places] = scales.contiguous().view(torch.uint8).flatten()
    return words.view(torch.uint8).view(rows, columns // 2), bytes_.view(rows, columns // 32)


def _plan(caps: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(caps=caps, scratch_specs=lambda: [SimpleNamespace(dtype=torch.uint8, shape=(64 * caps.max_tokens,))])


def _prepare_weights(*, plan, params_dtype, a1_gscale, a2_gscale, **weights) -> SimpleNamespace:
    packed = _b12x._prepare_w4a8_from_e8m0_source(
        **weights, activation=plan.activation, params_dtype=params_dtype, source_format=plan.source_format, w13_layout=plan.w13_layout
    )
    return SimpleNamespace(
        plan=plan, w1_fp4=packed.w13_rp, w1_blockscale=packed.w13_sfb, w2_fp4=packed.w2_rp, w2_blockscale=packed.w2_sfb,
        num_experts=packed.num_experts, hidden_size=packed.hidden_size, intermediate_size=packed.intermediate_size,
    )  # fmt: skip


def install(kernel: Callable[..., torch.Tensor]) -> None:
    """``kernel(x, routing, ids, weights_of)`` returns the output. ``weights_of(slot)`` gives the codes and scales
    of w1 and those of w2. Like b12x, it is to skip ids that are no slot."""

    def run(*, binding: Any) -> None:
        e = binding.experts
        assert len(binding.a) <= binding.plan.caps.max_tokens and binding.topk_ids.dtype == torch.int32
        assert binding.scratch.numel() >= 64 * len(binding.a) and binding.topk_ids.max() < e.num_experts

        def weights_of(slot: int):
            w1 = unpacked(e.w1_fp4[slot], e.w1_blockscale[slot], e.intermediate_size, e.hidden_size)
            return w1, unpacked(e.w2_fp4[slot], e.w2_blockscale[slot], e.hidden_size, e.intermediate_size)

        binding.output.copy_(kernel(binding.a, binding.topk_weights, binding.topk_ids, weights_of))

    spark.b12x._B12X_SUBMODULES["b12x.moe.fused_moe"] = SimpleNamespace(
        is_supported=lambda: True, Caps=SimpleNamespace, plan=_plan, bind=lambda plan, **what: SimpleNamespace(plan=plan, **what), run=run,
        plan_weights=lambda **what: SimpleNamespace(**what, discards_source_parameters=True), prepare_weights=_prepare_weights,
    )  # fmt: skip
