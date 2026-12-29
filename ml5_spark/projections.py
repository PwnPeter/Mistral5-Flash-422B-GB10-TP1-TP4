# SPDX-License-Identifier: Apache-2.0
"""Lossless decode reads of the residual BF16 matrices. Keep the wide prompt GEMMs."""
import logging
import os
from weakref import WeakValueDictionary

import torch

_layers = WeakValueDictionary()


def decay_planes(weight):
    """12 bits per element. A nibble of 15 reads the original BF16 exception."""
    bits = weight.contiguous().view(torch.int16).int() & 65535
    exp = (bits >> 7) & 255
    # Keep the most frequent consecutive window, including subnormals if appropriate.
    hist = torch.bincount(exp.flatten(), minlength=256)
    base = hist.unfold(0, 15, 1).sum(1).argmax().int()
    delta = exp - base
    codes = torch.where((delta < 0) | (delta >= 15), 15, delta)
    pairs = (codes[:, ::2] | (codes[:, 1::2] << 4)).byte()
    return ((bits & 127) | ((bits >> 8) & 128)).byte(), pairs, base


def prepare(model):
    if os.getenv("VLLM_ML5_BF12_PROJECTIONS") != "1":
        return
    from b12x.gemm import bf12_csr_gemv as bf12
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    size = payload = total = grids = 0
    compiled = set()
    for name, layer in model.named_modules():
        if not name.endswith((".mlp.gate", ".indexer.wq_b", ".indexer.wk_weights_proj", ".self_attn.w_decay_beta")):
            continue
        w = getattr(layer, "weight", None)
        if (w is None or w.dtype != torch.bfloat16 or w.ndim != 2 or not w.numel()
                or w.shape[1] % 128 or getattr(layer, "bias", None) is not None
                or not isinstance(getattr(layer, "quant_method", None), UnquantizedLinearMethod)
                or not bf12.is_supported(w.device)):
            continue
        w = w.detach()
        if name.endswith(".w_decay_beta"):
            # GDP projects in the conv kernel, keep its original accumulation order.
            layer._ml5_planes = decay_planes(w)
            grids += 1
            continue
        n = w.shape[0]
        data = torch.nn.functional.pad(w, (0, 0, 0, -n % 16)) if n % 16 else w.contiguous()
        packed = bf12.pack_bf12_csr_weight(data)
        if packed.total_bytes >= w.nbytes:
            continue
        dtype = torch.float32 if name.endswith(".gate") else torch.bfloat16
        shape = (*packed.shape, dtype)
        if shape not in compiled:
            for rows in (8, 16):
                bf12.compile_bf12_csr_gemv(*packed.shape, rows, dtype, device=w.device)
            compiled.add(shape)
        layer._ml5_projection = (packed, n, dtype)
        _layers[id(layer)] = layer
        size += w.nbytes
        payload += packed.total_bytes
        total += 1
    logging.getLogger(__name__).info(
        "BF12 decode projections=%d dense_bytes=%d payload_bytes=%d GDP planes=%d", total, size, payload, grids
    )


@torch.library.custom_op("ml5_spark::project", mutates_args=())
def _project(x: torch.Tensor, key: int) -> torch.Tensor:
    layer = _layers[key]
    if not 0 < x.shape[0] <= 16 or x.dtype != torch.bfloat16:
        return layer(x)[0]
    from b12x.gemm import bf12_csr_gemv as bf12

    weight, n, dtype = layer._ml5_projection
    y = bf12.bf12_csr_gemv(x.contiguous(), weight, output_dtype=dtype, specialize_lut=False)
    return y[:, :n].contiguous()


@_project.register_fake
def _shape(x, key):
    _, n, dtype = _layers[key]._ml5_projection
    return x.new_empty((x.shape[0], n), dtype=dtype)


def project(layer, x):
    if hasattr(layer, "_ml5_projection") and (torch.compiler.is_compiling() or 0 < x.shape[0] <= 16):
        return _project(x, id(layer))
    return layer(x)[0]


@torch.inference_mode()
def warm_bf12(model):
    """Replay the serving API after b12x preparation can evict load-time programs."""
    from b12x.gemm import bf12_csr_gemv as bf12

    seen = set()
    for layer in model.modules():
        head = getattr(getattr(layer, "lm_head", None), "_bf12_csr_weight", None)
        if head is not None:
            weight, dtype = head, layer.logits_processor.head_dtype or torch.bfloat16
            rows = (3, 12, 24, 48, 96)
        elif hasattr(layer, "_ml5_projection"):
            weight, _, dtype = layer._ml5_projection
            rows = (3, 12)
        else:
            continue
        key = (weight.shape, dtype, weight.exp_lut if head is not None else None)
        if key in seen:
            continue
        seen.add(key)
        x = torch.zeros((rows[-1], weight.in_features), dtype=torch.bfloat16, device=weight.device)
        for n in rows:
            bf12.bf12_csr_gemv(x[:n], weight, output_dtype=dtype, specialize_lut=head is not None)
