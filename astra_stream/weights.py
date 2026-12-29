"""b12x's SM121 W4A8 expert layout, standard 256x128 tiles."""

from functools import lru_cache

import torch

from . import shapes


def shard(planes, tp, rank):
    if tp not in (1, 2) or rank not in range(tp):
        raise ValueError("invalid expert shard")
    # FC1 splits output rows, FC2 splits input columns in nibble and K/32 units.
    return tuple(p.chunk(tp, dim=axis)[rank].contiguous()
                 for p, axis in zip(planes, (1, 1, 2, 2), strict=True))


def records(planes):
    """CPU equivalent of b12x's per-expert, non-gated W4A8 preparation."""
    sizes = [p[0].numel() for p in planes]
    data = planes[0].new_empty((len(planes[0]), sum(sizes)))
    for i, (p, dest) in enumerate(zip(planes, data.split(sizes, dim=1), strict=True)):
        count, n, k = p.shape
        if i % 2:
            if p.max().item() > 247:
                raise ValueError("UE8M0 scale would saturate in b12x")
            tiles = p.view(count, n // 256, 32, 8, k // 4, 4)
            packed = tiles.permute(0, 1, 4, 2, 3, 5)
        else:
            # Canonicalize both signed zeros, leaving every nonzero nibble intact.
            w = p ^ (((p & 15) == 8).byte() << 3) ^ (((p & 240) == 128).byte() << 7)
            tiles = w.view(torch.int32).view(count, n // 256, 8, 4, 8, k // 64, 4, 4)
            packed = tiles.permute(0, 1, 5, 6, 2, 4, 7, 3)
        # Write each strided tile directly into the final expert-major record.
        dest.view(packed.dtype).view(packed.shape).copy_(packed)
    return data


def prepare(planes):
    from vllm.model_executor.layers.fused_moe.b12x import _require_b12x_fused_moe

    moe = _require_b12x_fused_moe()
    w1, s1, w2, s2 = planes
    size, width, _ = w1.shape
    scale = torch.ones(size, dtype=torch.float32, device=w1.device)
    plan = moe.plan_weights(
        quant_modes="w4a8_mx", source_format="fp4_e8m0_k32",
        activation="clamped_relu2", params_dtype=torch.bfloat16,
        num_experts=size, hidden_size=1536, intermediate_size=width, w13_layout="w31",
    )
    return moe.prepare_weights(
        plan=plan, w1_fp4=w1, w1_blockscale=s1, w2_fp4=w2,
        w2_blockscale=s2, w1_global_scale=scale, w2_global_scale=scale,
        a1_gscale=scale, a2_gscale=scale, params_dtype=torch.bfloat16,
        w4a8_weight_pack="standard",
    )


def packed_views(weights, tp):
    planes = (weights.w1_fp4, weights.w1_blockscale, weights.w2_fp4, weights.w2_blockscale)
    views = []
    for p, (m, k) in zip(planes, shapes(tp), strict=True):
        if not p.is_contiguous() or p.shape[0] != weights.num_experts:
            raise ValueError("incompatible b12x expert layout")
        views.append(p.view(torch.uint8).view(weights.num_experts, m * k))
    return views


@lru_cache(maxsize=64)
def execution_plan(weight_plan, tokens, device):
    """Share tensor-free b12x plans across all layers of the same geometry."""
    from vllm.model_executor.layers.fused_moe.b12x import _require_b12x_fused_moe

    moe = _require_b12x_fused_moe()
    return moe.plan(moe.Caps(
        max_tokens=tokens, num_topk=10, device=device,
        weight_plan=weight_plan, core_token_counts=(tokens,),
        route_num_experts=0, quant_mode="w4a8_mx",
        apply_router_weight_on_input=False, swiglu_limit=None,
        swiglu_alpha=None, swiglu_beta=None, relu2_clamp_scale=16.0, frozen=True,
    ))


class Table:
    def __init__(self, tp, planes):
        self.weights = prepare(planes)
        self.views = packed_views(self.weights, tp)

    @classmethod
    def empty(cls, tp, count, device):
        # Both TP geometries are exact 256x128 tiles, with no repack tails.
        planes = [torch.empty((count, *shape), dtype=torch.uint8, device=device)
                  for shape in shapes(tp)]
        planes[0].zero_()
        planes[2].zero_()
        planes[1].fill_(127)
        planes[3].fill_(127)
        return cls(tp, planes)

    def apply(self, x, weights, ids):
        from vllm.model_executor.layers.fused_moe.b12x import (
            _b12x_scratch_nbytes, _run_b12x_moe_plan,
        )

        plan = execution_plan(self.weights.plan, x.shape[0], x.device)
        out = torch.empty_like(x)
        scratch = torch.empty(_b12x_scratch_nbytes(plan), device=x.device, dtype=torch.uint8)
        _run_b12x_moe_plan(
            plan=plan, scratch=scratch, hidden_states=x, prepared=self.weights,
            topk_weights=weights.contiguous(), topk_ids=ids.contiguous(),
            output=out, unit_scale_contract=False,
        )
        return out
