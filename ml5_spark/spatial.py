# SPDX-License-Identifier: Apache-2.0
"""Sequence-parallel sublayer activations for b12x prefill."""
import logging
import os

import torch

logger = logging.getLogger("vllm.ml5_spark.spatial")
CHAIN3 = os.environ.get("SPARKNET_ROCE_TOPOLOGY") == "chain3"


def quantize_rows(x, extra_bytes=0):
    """Write both compact planes straight into one rank's all-gather buffer."""
    payload = _packet_buffer(x, extra_bytes)
    _quantize_into(x, payload)
    return payload


def _packet_buffer(x, extra_bytes):
    m, k = x.shape
    if not m or k % 128 or x.dtype != torch.bfloat16:
        raise ValueError("need BF16 rows with whole K128 scale tiles")
    return x.new_empty((1, m * k * 33 // 32 + extra_bytes), dtype=torch.uint8)


def _quantize_into(x, payload):
    from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute

    (m, k), size = x.shape, x.numel()
    values = payload[:, :size].view(m, k, 1).view(torch.float8_e4m3fn)
    scales = payload[:, size:size + size // 32].view(1, m, k // 32)
    # The pinned quantizer also writes the MMA layout. Its tiles can straddle ranks.
    mma = payload.new_empty(((m + 127) // 128, k // 128, 32, 4, 4))
    quantize_mxfp8_rows_cute(x.contiguous(), values, scales, mma)


def _planes(payload, x, tokens):
    size, k = x.numel(), x.shape[1]
    values = payload[:, :size].contiguous().view(-1, k)[:tokens]
    scales = payload[:, size:size + size // 32].contiguous().view(-1, k // 32)[:tokens]
    return values.view(torch.float8_e4m3fn), scales


def _gather_packet(packet, gather):
    # One giant row cannot be sliced into Sparknet's ping-pong slots. Expose
    # aligned packs to chain3's end -> hub -> opposite end relay, in wire order.
    if CHAIN3 and packet.numel() % 16 == 0:
        return gather(packet.view(-1, 16), 0).view(3, -1)
    return gather(packet, 0)


def gather_rows(x, tokens, gather):
    """One byte collective. Remove TP padding before b12x swizzles the global scales."""
    return _planes(_gather_packet(quantize_rows(x), gather), x, tokens)


def prepare_gathered(weight, rows, dtype):
    """Prime the exact compact-scale handle used by the b12x custom op."""
    from b12x.gemm.blockscaled._linear import _fixed_plan
    from b12x.preparation import PreparedCall, prepare_default

    w = weight.weight.values
    values = w.new_zeros((rows, weight.in_features), dtype=torch.float8_e4m3fn)
    scales = w.new_full((rows, weight.in_features // 32), 127, dtype=torch.uint8)
    plan = _fixed_plan(0, values, w, "mxfp8", dtype, scales, expected_m=rows)
    if plan.prepared is None:
        prepare_default(plan.request(name=f"ml5-sp:{plan.handle}",
                                     prepare_call=lambda state: PreparedCall(run=lambda: None)))
    return values, scales


def gather_ffn(x, tokens):
    """Gather into the two final b12x planes. Only the local shard shares storage."""
    from vllm.distributed import tensor_model_parallel_all_gather as gather
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    payload = quantize_rows(x)
    if CHAIN3:
        data, scales = _planes(_gather_packet(payload, gather), x, tokens)
        return QuantizedActivation(data, scales, x.dtype, data.shape, kMxfp8Dynamic)
    data = gather(payload[:, :x.numel()].view_as(x), 0)[:tokens].view(torch.float8_e4m3fn)
    scales = gather(payload[:, x.numel():].view(len(x), -1), 0)[:tokens]
    return QuantizedActivation(data, scales, x.dtype, data.shape, kMxfp8Dynamic)


def _projected(x, extra, write, group, side, layer):
    """Keep collective order on main. The side stream owns only the BF16 tail."""
    if side is None or torch.cuda.is_current_stream_capturing():
        buf = quantize_rows(x, extra)
        write(buf)
        return buf if group is None else _gather_packet(buf, group.all_gather)

    from ml5_spark.strands import unpacked_beside

    size = x.numel()
    buf = _packet_buffer(x, extra)
    main = torch.cuda.current_stream()
    side.wait_stream(main)
    try:
        with torch.cuda.stream(side):
            write(buf)
            ready = side.record_event()
        _quantize_into(x, buf)
        # Queue weight restoration behind projection, without delaying the second send.
        with unpacked_beside(layer, side):
            data = _gather_packet(buf[:, :size], group.all_gather)
            main.wait_event(ready)
            return data, _gather_packet(buf[:, size:], group.all_gather)
    except BaseException:
        main.wait_stream(side)
        raise


def _projected_planes(payload, x, tokens):
    if isinstance(payload, tuple):
        data, rest = payload
        values = data.view(-1, x.shape[1])[:tokens].view(torch.float8_e4m3fn)
        scales = rest[:, :x.numel() // 32].contiguous().view(-1, x.shape[1] // 32)[:tokens]
        return values, scales, rest[:, x.numel() // 32:].view(torch.bfloat16)
    return (*_planes(payload, x, tokens), payload[:, x.numel() * 33 // 32:].view(torch.bfloat16))


def _gdp_packet(x, shards, group=None, side=None, layer=None):
    # Keep both GEMM dimensions and the contiguous output stride of the native shard.
    tp, n, k = shards.shape
    if k != x.shape[1] or shards.dtype != torch.bfloat16:
        raise ValueError("GDP needs BF16 decay shards matching the hidden width")
    tail = len(x) * tp * n * 2

    def write(buf):
        out = buf[:, -tail:].view(torch.bfloat16).view(tp, len(x), n)
        # A packed tail at odd M can have different alignment from a native GEMM output.
        torch.stack([torch.mm(x, shard.T) for shard in shards], out=out)

    return _projected(x, tail, write, group, side, layer)


def _gdp_result(payload, x, tokens, rank):
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    values, scales, logits = _projected_planes(payload, x, tokens)
    local = logits.view(len(logits), len(logits), len(x), -1)[:, rank]
    return (QuantizedActivation(values, scales, x.dtype, values.shape, kMxfp8Dynamic),
            local.contiguous().view(-1, local.shape[-1])[:tokens])


def gather_gdp(x, tokens, weight, group, side=None, layer=None):
    payload = _gdp_packet(x, weight, group, side, layer)
    return _gdp_result(payload, x, tokens, group.rank_in_group)


def _qkv_packet(x, indexer, group=None, side=None, layer=None):
    nq = len(x) * indexer.n_heads * indexer.head_dim
    nw = len(x) * (indexer.head_dim + indexer.n_heads)

    def write(buf):
        # Keep wq_b on b12x's prefill plan even on the short last shard.
        padded = torch.nn.functional.pad(x, (0, 0, 0, 2048 - len(x))) if len(x) < 2048 else x
        q, kw = indexer.project_rows(padded)
        if q.dtype != torch.bfloat16 or kw.dtype != torch.bfloat16:
            raise ValueError("DSA projections must be BF16")
        tail = buf.view(torch.bfloat16).flatten()
        tail[-nq-nw:-nw].view(len(x), -1).copy_(q[:len(x)])
        tail[-nw:].view(len(x), -1).copy_(kw[:len(x)])

    return _projected(x, 2 * (nq + nw), write, group, side, layer)


def _qkv_result(payload, x, tokens, indexer):
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

    values, scales, tail = _projected_planes(payload, x, tokens)
    nq = len(x) * indexer.n_heads * indexer.head_dim
    projections = tuple(p.contiguous().view(len(tail) * len(x), -1)[:tokens]
                        for p in (tail[:, :nq], tail[:, nq:]))
    return QuantizedActivation(values, scales, x.dtype, values.shape, kMxfp8Dynamic), projections


def gather_qkv(x, tokens, indexer, group, side=None, layer=None):
    return _qkv_result(_qkv_packet(x, indexer, group, side, layer), x, tokens, indexer)


def _same_bits(x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError("reader output layout changed")
    return (x.view(torch.int16) == y.view(torch.int16)).all()


def _same_packet(act, ref, size):
    return ((act.data.view(torch.uint8).flatten() == ref[0, :size]).all()
            & (act.scale.flatten() == ref[0, size:]).all())


@torch.inference_mode()
def prepare_qkv(model, group):
    """Each rank compares QKV and both DSA readers before committing any layer."""
    layers = [m for m in model.modules() if hasattr(m, "_ml5_qkv_candidate")]
    for m in layers:
        m._ml5_qkv_gather = None
    bounds = torch.tensor([len(layers), -len(layers)], device="cpu")
    torch.distributed.all_reduce(bounds, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    if bounds.tolist() != [len(layers), -len(layers)] or not layers:
        logger.warning("QKV MXFP8 disabled, candidate count range %d..%d", int(bounds[0]), -int(bounds[1]))
        return
    enabled = torch.zeros(len(layers), dtype=torch.int32, device="cpu")
    tp = group.world_size
    try:
        weight = layers[0].indexer.wk_weights_proj.weight
        device = weight.device
        generator = torch.Generator(device=device).manual_seed(808)
        passed = torch.ones_like(enabled, device=device)
        # One representative per serving bucket, including odd TP padding.
        for tokens in ((2048, 2051, 6500, 16384) if tp == 4 else (2048, 2051, 6500)):
            x = torch.randn(tokens, weight.shape[1], device=device, dtype=torch.bfloat16, generator=generator)
            local = torch.nn.functional.pad(x, (0, 0, 0, -tokens % tp)).chunk(tp)
            ref = quantize_rows(x)
            for i, m in enumerate(layers):
                if not m._ml5_qkv_candidate:
                    passed[i] = 0
                    continue
                packets = torch.cat([_qkv_packet(b, m.indexer) for b in local])
                act, (q, kw) = _qkv_result(packets, local[0], tokens, m.indexer)
                full_q, full_kw = m.indexer.project_rows(x)
                passed[i] &= (_same_packet(act, ref, x.numel())
                              & _same_bits(q, full_q) & _same_bits(kw, full_kw)
                              & _same_bits(m.qkv_proj(act)[0], m.qkv_proj(x)[0]))
        enabled.copy_(passed)
    except (RuntimeError, ValueError, AssertionError, TypeError, IndexError) as error:
        logger.warning("QKV MXFP8 probe failed: %s", error)
        enabled.zero_()
    torch.distributed.all_reduce(enabled, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    for m, ok in zip(layers, enabled.tolist()):
        m._ml5_qkv_gather = group if ok else None
    logger.info("QKV MXFP8 bit-exact inputs=%d/%d", int(enabled.sum()), len(layers))


@torch.inference_mode()
def prepare_gdp(model, group):
    """Check both readers after warmup. Publish only layers accepted by every rank."""
    layers = [m for m in model.modules() if getattr(m, "_ml5_gdp_candidate", False)]
    for m in layers:
        m._ml5_gdp_gather = None
    bounds = torch.tensor([len(layers), -len(layers)], device="cpu")
    torch.distributed.all_reduce(bounds, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    if bounds.tolist() != [len(layers), -len(layers)] or not layers:
        logger.warning("GDP MXFP8 disabled, candidate count range %d..%d", int(bounds[0]), -int(bounds[1]))
        return
    tp, rank = group.world_size, group.rank_in_group
    weights = torch.stack([m.w_decay_beta.weight for m in layers])
    # [layer, rank, (decay | beta), hidden] includes any TP3 silent heads.
    all_weights = group.all_gather(weights[None], 0).transpose(0, 1)
    tokens, k = 2051, weights.shape[-1]
    x = torch.randn(tokens, k, device=weights.device, dtype=torch.bfloat16,
                    generator=torch.Generator(device=weights.device).manual_seed(606))
    local = torch.nn.functional.pad(x, (0, 0, 0, -tokens % tp)).chunk(tp)
    enabled = torch.zeros(len(layers), dtype=torch.int32, device="cpu")
    try:
        # Simulate the row partition locally so even a failed probe reaches the vote.
        ref = quantize_rows(x)
        passed = torch.zeros_like(enabled, device=x.device)
        for i, (m, weight) in enumerate(zip(layers, all_weights)):
            packets = torch.cat([_gdp_packet(b, weight) for b in local])
            act, logits = _gdp_result(packets, local[rank], tokens, rank)
            native = torch.cat([m.w_decay_beta(b)[0] for b in local])[:tokens]
            passed[i] = (_same_packet(act, ref, x.numel()) & _same_bits(logits, native)
                         & _same_bits(m.wqkv_gate(act)[0], m.wqkv_gate(x)[0]))
        enabled.copy_(passed)
    except (RuntimeError, ValueError, AssertionError) as error:
        logger.warning("GDP MXFP8 probe failed: %s", error)
        enabled.zero_()
    torch.distributed.all_reduce(enabled, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    for m, weight, ok in zip(layers, all_weights, enabled.tolist()):
        m._ml5_gdp_gather = (weight, group) if ok else None
    logger.info("GDP MXFP8 bit-exact inputs=%d/%d bytes_per_row=%d", int(enabled.sum()), len(layers),
                k * 33 // 32 + tp * weights.shape[1] * 2)
