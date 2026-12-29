# SPDX-License-Identifier: Apache-2.0
"""Exercise the small first-request kernels on private buffers before capture."""

import logging
from functools import cache
from types import SimpleNamespace

import torch

logger = logging.getLogger("vllm.ml5_spark.warmup")


@cache
def _linear_session(device):
    from b12x.preparation import PreparationSession

    # close() releases installed states. Keep this session alive as long as
    # the process-wide heuristic plan cache, including across graph capture.
    return PreparationSession(device=device, autotune=False, compile_workers=0,
                              prime=False, reclaim_programs=False)


def _linear_shapes(models):
    """Union reader layouts across layers sharing a matrix geometry."""
    shapes = {}
    for model in models:
        if model is None:
            continue
        for layer in model.modules():
            packed = getattr(layer, "b12x_mxfp8_packed_weight", None)
            if packed is None:
                continue
            key = (packed.weight.scale_mma.device, int(packed.in_features),
                   int(packed.padded_in_features), int(packed.out_features))
            forms = shapes.setdefault(key, set())
            if getattr(layer, "_ml5_sp_gather", False):
                forms.add("compact")
            if (getattr(layer, "_input_quant_key", None) is not None
                    and not getattr(layer, "requires_unquantized_input", False)):
                forms.add("swizzled")
    return shapes


def prepare_mxfp8(models, max_rows):
    """Materialize the real b12x handles before profiling, then warm with the normal units.

    The BF16 custom op and its prequantized counterpart have different
    contracts. Their heuristic cache rounds *each* request up independently.
    Declare metadata only, without holding one set of operands per bucket.
    """
    shapes = _linear_shapes(models)
    if not shapes:
        return
    from b12x.gemm.blockscaled._preparation import heuristic_plan
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, FixedBlockscaledQuery
    from b12x.preparation import PreparedCall

    pending = {}
    for (device, k, padded, n), forms in shapes.items():
        geometry = dict(recipe="mxfp8", in_features=k, padded_in_features=padded, out_features=n)
        for power in range((max_rows - 1).bit_length() + 1):
            rows = 1 << power
            queries = [BlockscaledQuery(**geometry, num_tokens=rows)]
            for form in sorted(forms):
                if form == "compact" and rows < 2048:
                    continue
                queries.append(FixedBlockscaledQuery(
                    **geometry, call_kind="packed", max_rows=rows, expected_m=None,
                    input_dtype="float8_e4m3fn", output_dtype="bfloat16", source_scale_form=form,
                ))
            for query in queries:
                plan = heuristic_plan(query, device)
                if plan.prepared is None:
                    pending.setdefault(device, {})[plan.handle] = plan
    for device, plans in pending.items():
        # prime=False binds and compiles the chosen defaults. The real
        # warmup/profiling calls own their input and output storage.
        requests = tuple(plan.request(name=f"ml5-mxfp8:{handle}",
                                      prepare_call=lambda state: PreparedCall(run=lambda: None))
                         for handle, plan in plans.items())
        _linear_session(device).prepare(requests)
        if any(plan.prepared is None for plan in plans.values()):
            raise RuntimeError("b12x did not bind every declared MXFP8 plan")
        logger.info("Prepared %d MXFP8 plans through M=%d on %s", len(plans), max_rows, device)


def _chunk(config, device, build):
    """Match the ML5 indexer's ordinary DCP=1 prefill and mixed-batch views."""
    parallel = config.parallel_config
    if parallel.decode_context_parallel_size != 1 or parallel.prefill_context_parallel_size != 1:
        return  # The upstream warmup planner owns context-parallel variants.
    ratio = int(getattr(config.model_config.hf_text_config, "index_kpool", 1) or 1)
    ints = {"device": device, "dtype": torch.int32}
    # Triton specializes integers equal to one, divisible by 16, and other
    # integers. Skipping leading decodes can also unalign the length pointer.
    for n in (1, 15, 16):
        length = max(n, ratio)
        q = torch.tensor([0, n], **ints)
        lengths = torch.full((2,), length, **ints)
        cu = torch.tensor([0, length // ratio], **ints)
        for offset in (0, 1):
            build(q, lengths[offset:offset + 1], cu, cu, torch.empty(length // ratio, **ints),
                  torch.empty(n, **ints), torch.empty(n, **ints), 0, n, 0, 1,
                  parallel.cp_kv_cache_interleave_size, num_reqs=1, COMPRESS_RATIO=ratio)


def _scores(runner, compute, max_labels):
    """Use the same custom-label path and strides as generative scoring."""
    device = runner.device
    ints = {"device": device, "dtype": torch.int32}
    state = SimpleNamespace(
        num_token_ids=SimpleNamespace(gpu=torch.full((1,), 2, **ints)),
        token_ids=SimpleNamespace(gpu=torch.zeros((1, max_labels), **ints)),
    )
    state.token_ids.gpu[0, 1] = 1
    logits = torch.zeros((1, runner.vocab_size), device=device, dtype=torch.float32)
    sampled = torch.zeros(1, device=device, dtype=torch.int64)
    compute(logits, 0, sampled, logprob_token_ids_state=state,
            expanded_idx_mapping=torch.zeros(1, **ints), max_per_req_token_ids=2)


def _checkpoint(runner, metadata):
    """Exercise b12x GDP's conv-only exporter. Never write into a cache slot."""
    layer = next(m for m in runner.model.modules()
                 if hasattr(m, "_conv_state_and_weight") and hasattr(m, "_checkpoint_exporter"))
    conv, weight = layer._conv_state_and_weight()
    length = layer._checkpoint_exporter.state_len
    private = torch.empty_strided((2, *conv.shape[1:]), conv.stride(), dtype=conv.dtype, device=conv.device)
    raw = torch.zeros((length, conv.shape[1]), device=conv.device, dtype=weight.dtype)
    ints = {"device": conv.device, "dtype": torch.int32}
    layer._checkpoint_exporter.export(
        metadata(torch.tensor([length], **ints), torch.tensor([1], **ints)),
        raw_qkv=raw, conv_state=private, cu_seqlens=torch.tensor([0, length], **ints),
    )


@torch.inference_mode()
def first_request(runner):
    """Compile metadata, label gather, log-softmax and GDP checkpoint store."""
    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
    from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS
    from vllm.v1.attention.backends.mla.indexer import _BUILD_PREFILL_CHUNK_METADATA_KERNEL
    from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores

    _chunk(runner.vllm_config, runner.device, _BUILD_PREFILL_CHUNK_METADATA_KERNEL)
    _scores(runner, compute_topk_scores, MAX_LOGPROB_TOKEN_IDS)
    _checkpoint(runner, MambaPrefillCheckpointMetadata)
    torch.cuda.current_stream(runner.device).synchronize()
