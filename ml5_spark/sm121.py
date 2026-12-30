# SPDX-License-Identifier: Apache-2.0
"""ctypes bindings of csrc/ml5_sm121.cu.

VLLM_ML5_SM121_WIDE=1        run the fused wide-residual write + read + RMSNorm there.
VLLM_ML5_L2_PREFETCH_MB=8    per all-reduce of the trunk, MB of the next weights to pull into L2 (0: off).
VLLM_ML5_L2_PREFETCH_PACE_NS=200   time between two 64 KiB prefetch requests.
VLLM_ML5_COPY_SUFFIX=16      when at least this many of a request's last tokens occur earlier in it, draft
                             what followed them there instead of what the MTP layer drafted (0: off).
ML5_SM121_LIB                the library, by default the one built next to this file.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Iterable, Sequence
from functools import cache
from pathlib import Path

import torch

WIDE = os.environ.get("VLLM_ML5_SM121_WIDE", "0") == "1"
FUSE_ROCE = WIDE and os.environ.get("VLLM_ML5_FUSE_ROCE", "0") == "1"
PREFETCH_BYTES = int(float(os.environ.get("VLLM_ML5_L2_PREFETCH_MB", "0")) * 1e6)
PREFETCH_PACE_NS = int(os.environ.get("VLLM_ML5_L2_PREFETCH_PACE_NS", "200"))
COPY_SUFFIX = int(os.environ.get("VLLM_ML5_COPY_SUFFIX", "0"))

_STREAMS = 3
_LANES = 8  # BF16 values per 128-bit pack
_MAX_HIDDEN = 256 * _LANES * 3
_SPANS = 4


class PrefetchArgs(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.c_void_p * _SPANS),
        ("bytes", ctypes.c_longlong * _SPANS),
        ("pace_ns", ctypes.c_int),
    ]


class RoceArgs(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ("send", "recv", "flags", "ctrl", "counters")] + [
        (name, ctypes.c_int) for name in ("world", "rank", "slot_bytes", "stage", "tail", "rung", "arrival", "rows")
    ] + [("addend", ctypes.c_void_p)]


class WideArgs(ctypes.Structure):
    _fields_ = [
        ("streams", ctypes.c_void_p),
        ("update", ctypes.c_void_p),
        ("extra_update", ctypes.c_void_p),
        ("new_streams", ctypes.c_void_p),
        ("write_logit", ctypes.c_void_p),
        ("retention_logit", ctypes.c_void_p),
        ("read_logit", ctypes.c_void_p * 2),
        ("weight", ctypes.c_void_p * 2),
        ("out", ctypes.c_void_p * 2),
        ("streams_stride", ctypes.c_longlong),
        ("update_stride", ctypes.c_longlong),
        ("extra_stride", ctypes.c_longlong),
        ("out_stride", ctypes.c_longlong * 2),
        ("eps", ctypes.c_float * 2),
        ("max_forget", ctypes.c_float),
        ("packs", ctypes.c_int),
        ("q", ctypes.c_void_p * 2),
        ("scales", ctypes.c_void_p * 2),
        ("roce", RoceArgs),
    ]


class SuffixArgs(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_void_p)
        for name in ("history", "length", "temperature", "logit_row", "slot", "sampled", "drafts", "logits")
    ] + [("history_stride", ctypes.c_longlong)] + [
        (name, ctypes.c_int) for name in ("depth", "vocab", "minimum", "logit_bytes")
    ]  # fmt: skip


@cache
def library() -> ctypes.CDLL:
    """The kernels. torch is imported first, so both use its libcudart."""
    lib = ctypes.CDLL(os.environ.get("ML5_SM121_LIB") or str(Path(__file__).with_name("libml5_sm121.so")))
    lib.ml5_error_string.restype = ctypes.c_char_p
    lib.ml5_l2_prefetch.argtypes = [ctypes.c_void_p, ctypes.POINTER(PrefetchArgs)]
    lib.ml5_wide_write_read_rms_norm.argtypes = [ctypes.c_void_p, ctypes.POINTER(WideArgs), ctypes.c_int]
    lib.ml5_copy_suffix.argtypes = [ctypes.c_void_p, ctypes.POINTER(SuffixArgs), ctypes.c_int]
    lib.ml5_draft_rescore.argtypes = (
        [ctypes.c_void_p] * 6 + [ctypes.c_uint64] * 2 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    )
    if lib.ml5_abi() != ctypes.sizeof(WideArgs) << 20 | ctypes.sizeof(SuffixArgs) << 10 | ctypes.sizeof(PrefetchArgs):
        raise RuntimeError("libml5_sm121.so and ml5_spark/sm121.py disagree on the argument layout")
    return lib


def _check(error: int) -> None:
    if error:
        raise RuntimeError(f"SM121 kernel launch failed: {library().ml5_error_string(error).decode()}")


def _packed_rows(t: torch.Tensor) -> bool:
    """Whether 128-bit accesses can walk the rows of ``t``."""
    return (
        t.dtype == torch.bfloat16
        and t.data_ptr() % 16 == 0
        and t.stride(-1) == 1
        and (t.ndim == 1 or t.stride(0) % _LANES == 0)
    )


def wide_supported(hidden_size: int, tensors: Iterable[torch.Tensor | None]) -> bool:
    return hidden_size % _LANES == 0 and hidden_size <= _MAX_HIDDEN and all(t is None or _packed_rows(t) for t in tensors)


def wide_write_read_rms_norm(
    stream: int,
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    max_forget: float,
    new_streams: torch.Tensor,
    reads: Sequence[tuple[torch.Tensor, torch.Tensor, float, torch.Tensor | None]],
    *,
    quantized: Sequence[tuple[torch.Tensor, torch.Tensor]] = (),
    roce: RoceArgs | None = None,
) -> None:
    """``reads`` holds one or two (read_logit, norm weight, eps, output)."""
    args = WideArgs(max_forget=max_forget, packs=reads[0][1].shape[0] // _LANES)
    args.streams, args.streams_stride = streams.data_ptr(), streams.stride(0) // _LANES
    if update is not None:
        args.update, args.update_stride = update.data_ptr(), update.stride(0) // _LANES
        args.new_streams = new_streams.data_ptr()
        args.write_logit, args.retention_logit = write_logit.data_ptr(), retention_logit.data_ptr()
        if extra_update is not None:
            args.extra_update, args.extra_stride = extra_update.data_ptr(), extra_update.stride(0) // _LANES
    for i, (logit, weight, eps, out) in enumerate(reads):
        args.read_logit[i], args.weight[i], args.eps[i] = logit.data_ptr(), weight.data_ptr(), eps
        if out is not None and out.numel():
            args.out[i], args.out_stride[i] = out.data_ptr(), out.stride(0) // _LANES
    if roce is not None:
        args.roce = roce
        for i, (q, scales) in enumerate(quantized):
            if q.numel():
                args.q[i], args.scales[i] = q.data_ptr(), scales.data_ptr()
    _check(library().ml5_wide_write_read_rms_norm(stream, ctypes.byref(args), streams.shape[0]))


def can_fuse(comm, update: torch.Tensor) -> bool:
    if (comm is None or comm.disabled or update.ndim != 2 or not 1 <= update.shape[0] <= 16
            or update.shape[1] != 5632 or update.dtype != torch.bfloat16 or not update.is_contiguous()):
        return False
    from sparknet.oneshot._device import default_single_lane_max_bytes

    rt = comm._runtime
    return (
        # A two-peer direct pair, three-peer clique and relayed chain all expose two
        # final flag lanes per peer. Sparknet's proxy owns the physical routes.
        (rt.topology, rt.world_size) in (("direct", 2), ("direct", 3), ("chain3", 3), ("ring4", 4))
        and 0 <= rt.rank < rt.world_size
        and update.nbytes <= rt._slot_bytes
        and (rt.stripe_count, rt._layout.slots, rt._layout.flag_stride) == (2, 2, 128)
        and not rt._trace_base
        and rt._blocks >= 1 << (len(update) - 1).bit_length()
        and update.nbytes > default_single_lane_max_bytes(2, rt.world_size == 4)
        and rt.should_allreduce(update)
    )


def reduce_wide(comm, streams, update, extra, write, retention, forget, new_streams, reads, quantized, *, pre_add=False):
    """Borrow Sparknet's ordered channel. A failure after posting is fatal."""
    rt = comm._runtime
    if pre_add and (extra is None or extra.shape != update.shape or extra.device != update.device
                    or not extra.is_contiguous() or not _packed_rows(extra)):
        raise ValueError("the local RoCE addend needs matching packed BF16 rows")
    rows = len(update)
    blocks = 1 << (rows - 1).bit_length()
    with rt._lock, torch.cuda.device(rt.device):
        rt.check_health()
        capturing = torch.cuda.is_current_stream_capturing()
        rt._order_stream(capturing)
        rung = 1 + 2 * rt._counter_classes
        transport = RoceArgs(
            rt._send_base, rt._recv_base, rt._flag_base, rt._ctrl_base, rt._counters.data_ptr(),
            rt.world_size, rt.rank, rt._slot_bytes, *rt._counter_indices(blocks), rung, rung + 1, rows,
            extra.data_ptr() if pre_add else None,
        )
        wide_write_read_rms_norm(
            torch.cuda.current_stream(rt.device).cuda_stream, streams, update, None if pre_add else extra, write, retention,
            forget, new_streams, reads, quantized=quantized, roce=transport,
        )
        rt._mark_stream(capturing)
    if not capturing:
        rt.check_health()


def plan_prefetch(weights: Iterable[torch.Tensor], budget: int = PREFETCH_BYTES) -> PrefetchArgs:
    """The first ``budget`` bytes of ``weights``, in the order given: the kernel that follows
    reads each of them from its start, so the head is what it would wait for."""
    args = PrefetchArgs(pace_ns=PREFETCH_PACE_NS)
    span = 0
    for weight in weights:
        size = min(weight.numel() * weight.element_size(), budget) & ~15
        if size == 0 or span == _SPANS:
            break
        if not weight.is_contiguous() or weight.data_ptr() % 16:
            raise ValueError(f"cannot prefetch a {tuple(weight.shape)} weight that is not contiguous and 16-byte aligned")
        args.ptr[span], args.bytes[span] = weight.data_ptr(), size
        budget -= size
        span += 1
    return args


def launch_prefetch(stream: int, args: PrefetchArgs) -> None:
    _check(library().ml5_l2_prefetch(stream, ctypes.byref(args)))


def copy_suffix(
    stream: int,
    minimum: int,
    drafts: torch.Tensor,
    slots: torch.Tensor,
    sampled: torch.Tensor,
    history: torch.Tensor,
    length: torch.Tensor,
    temperature: torch.Tensor,
    logits: torch.Tensor | None = None,
    logit_rows: torch.Tensor | None = None,
) -> None:
    """Overwrite ``drafts`` [rows, depth] where a request repeats itself, and for a request that samples
    also the draft ``logits`` its verifier reads. ``history`` and what follows it are indexed by slot."""
    args = SuffixArgs(minimum=minimum, depth=drafts.shape[1], vocab=2**31 - 1, history_stride=history.stride(0))
    args.history, args.length, args.temperature = history.data_ptr(), length.data_ptr(), temperature.data_ptr()
    args.slot, args.sampled, args.drafts = slots.data_ptr(), sampled.data_ptr(), drafts.data_ptr()
    if logits is not None and logits.dtype in (torch.bfloat16, torch.float32) and logits.shape[2] % _LANES == 0:
        args.logits, args.vocab, args.logit_bytes = logits.data_ptr(), logits.shape[2], logits.element_size()
        if logit_rows is not None:
            args.logit_row = logit_rows.data_ptr()
    _check(library().ml5_copy_suffix(stream, ctypes.byref(args), drafts.shape[0]))
