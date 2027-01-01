# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU tests for row-distributed sparse attention (patches/2101)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/sparknet"), str(ROOT / "tests")]

import spark  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from ml5_spark import launch, snapshot, strands  # noqa: E402
from test_launch import planned  # noqa: E402
from vllm.config import CUDAGraphMode  # noqa: E402
from vllm.model_executor.kernels.attention.dsa import b12x_index  # noqa: E402
from vllm.models.mistral.mistral_large5.nvidia import row_attention as ra  # noqa: E402
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import (  # noqa: E402
    SparseMQAMetadata,
    SparseMQAPrefill,
    SparseMQAPrefillChunk,
)


@dataclass
class _IdxChunk:
    token_start: int
    token_end: int
    cu_seqlen_ks: torch.Tensor
    cu_seqlen_ke: torch.Tensor
    skip_kv_gather: bool = False
    pcp_deinterleave_idx: torch.Tensor | None = None
    b12x_heads: int = 0


@dataclass
class _IdxPrefill:
    chunks: list[_IdxChunk]
    shardq_gather_indices: torch.Tensor | None = None


@dataclass
class _IdxMeta:
    prefill: _IdxPrefill | None
    slot_mapping: torch.Tensor
    decode: object | None = None
    num_decodes: int = 0
    num_decode_tokens: int = 0


class _SimpleLinear(nn.Module):
    def __init__(self, weight: torch.Tensor, scale: torch.Tensor | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        if scale is not None:
            self.weight_scale = nn.Parameter(scale, requires_grad=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return x @ self.weight.T, None


class RowAttentionPartitionTest(unittest.TestCase):
    def test_full_heads_fill_strips_tp3_silent_head_in_bf16_and_mxfp8(self):
        """TP4 exact concat and TP3 silent-head strip for both BF16 weights and MXFP8 weight+scale."""
        hidden = 128
        real_heads, head_dim = 32, 32
        kv_size, v_size = 32, 32
        real_q = real_heads * head_dim

        for tp in (4, 3):
            padded_heads = ((real_heads + tp - 1) // tp) * tp
            q_local = (padded_heads // tp) * head_dim
            torch.manual_seed(100 + tp)
            q_full_bf16 = torch.randn(real_q, hidden, dtype=torch.bfloat16)
            k_bf16 = torch.randn(kv_size, hidden, dtype=torch.bfloat16)
            v_bf16 = torch.randn(v_size, hidden, dtype=torch.bfloat16)
            o_full_bf16 = torch.randn(hidden, real_q, dtype=torch.bfloat16)

            pad_q = padded_heads * head_dim - real_q
            q_padded = torch.cat([q_full_bf16, torch.zeros(pad_q, hidden, dtype=torch.bfloat16)], dim=0)
            o_padded = torch.cat([o_full_bf16, torch.zeros(hidden, pad_q, dtype=torch.bfloat16)], dim=1)

            q_shards = q_padded.chunk(tp, dim=0)
            o_shards = o_padded.chunk(tp, dim=1)

            # Also build MXFP8 uint8/float8_e4m3fn + UE8M0 scale tensors (1 scale per 32 inputs).
            q_mxfp8 = torch.randint(0, 256, (real_q, hidden), dtype=torch.uint8).view(torch.float8_e4m3fn)
            k_mxfp8 = torch.randint(0, 256, (kv_size, hidden), dtype=torch.uint8).view(torch.float8_e4m3fn)
            v_mxfp8 = torch.randint(0, 256, (v_size, hidden), dtype=torch.uint8).view(torch.float8_e4m3fn)
            q_sc = torch.randint(1, 254, (real_q, hidden // 32), dtype=torch.uint8)
            k_sc = torch.randint(1, 254, (kv_size, hidden // 32), dtype=torch.uint8)
            v_sc = torch.randint(1, 254, (v_size, hidden // 32), dtype=torch.uint8)
            o_mxfp8 = torch.randint(0, 256, (hidden, real_q), dtype=torch.uint8).view(torch.float8_e4m3fn)
            o_sc = torch.randint(1, 254, (hidden, real_q // 32), dtype=torch.uint8)

            q_mxfp8_pad = torch.cat([q_mxfp8.view(torch.uint8), torch.zeros(pad_q, hidden, dtype=torch.uint8)], dim=0).view(torch.float8_e4m3fn)
            q_sc_pad = torch.cat([q_sc, torch.zeros(pad_q, hidden // 32, dtype=torch.uint8)], dim=0)
            o_mxfp8_pad = torch.cat([o_mxfp8.view(torch.uint8), torch.zeros(hidden, pad_q, dtype=torch.uint8)], dim=1).view(torch.float8_e4m3fn)
            o_sc_pad = torch.cat([o_sc, torch.zeros(hidden, pad_q // 32, dtype=torch.uint8)], dim=1)

            for kind in ("bf16", "mxfp8"):
                group = spark.Group(tp)

                def run_rank(rank: int):
                    group.here.rank = rank
                    if kind == "bf16":
                        qkv_part = _SimpleLinear(torch.cat([q_shards[rank], k_bf16, v_bf16], dim=0).clone())
                        o_part = _SimpleLinear(o_shards[rank].clone())
                        full = object.__new__(ra.FullHeads)
                        nn.Module.__init__(full)
                        full.split = [real_q, kv_size, v_size]
                        full.qkv = _SimpleLinear(torch.empty(real_q + kv_size + v_size, hidden, dtype=torch.bfloat16))
                        full.o = _SimpleLinear(torch.empty(hidden, real_q, dtype=torch.bfloat16))
                    else:
                        qkv_w = torch.cat([q_mxfp8_pad.view(torch.uint8).chunk(tp, dim=0)[rank], k_mxfp8.view(torch.uint8), v_mxfp8.view(torch.uint8)], dim=0).view(torch.float8_e4m3fn)
                        qkv_s = torch.cat([q_sc_pad.chunk(tp, dim=0)[rank], k_sc, v_sc], dim=0)
                        o_w = o_mxfp8_pad.view(torch.uint8).chunk(tp, dim=1)[rank].view(torch.float8_e4m3fn)
                        o_s = o_sc_pad.chunk(tp, dim=1)[rank]
                        qkv_part = _SimpleLinear(qkv_w.clone(), qkv_s.clone())
                        o_part = _SimpleLinear(o_w.clone(), o_s.clone())
                        full = object.__new__(ra.FullHeads)
                        nn.Module.__init__(full)
                        full.split = [real_q, kv_size, v_size]
                        full.qkv = _SimpleLinear(
                            torch.empty(real_q + kv_size + v_size, hidden, dtype=torch.float8_e4m3fn),
                            torch.empty(real_q + kv_size + v_size, hidden // 32, dtype=torch.uint8),
                        )
                        full.o = _SimpleLinear(
                            torch.empty(hidden, real_q, dtype=torch.float8_e4m3fn),
                            torch.empty(hidden, real_q // 32, dtype=torch.uint8),
                        )
                    full.fill(qkv_part, o_part, q_local)
                    return full

                with mock.patch.object(ra, "tensor_model_parallel_all_gather", group.all_gather):
                    results = group.run(*(lambda r=r: run_rank(r) for r in range(tp)))

                for rank, full in enumerate(results):
                    with self.subTest(tp=tp, kind=kind, rank=rank):
                        if kind == "bf16":
                            self.assertTrue(torch.equal(full.qkv.weight, torch.cat([q_full_bf16, k_bf16, v_bf16], dim=0)))
                            self.assertTrue(torch.equal(full.o.weight, o_full_bf16))
                        else:
                            expected_qkv = torch.cat([q_mxfp8.view(torch.uint8), k_mxfp8.view(torch.uint8), v_mxfp8.view(torch.uint8)], dim=0)
                            self.assertTrue(torch.equal(full.qkv.weight.view(torch.uint8), expected_qkv))
                            self.assertTrue(torch.equal(full.qkv.weight_scale, torch.cat([q_sc, k_sc, v_sc], dim=0)))
                            self.assertTrue(torch.equal(full.o.weight.view(torch.uint8), o_mxfp8.view(torch.uint8)))
                            self.assertTrue(torch.equal(full.o.weight_scale, o_sc))

    def test_cut_attention_preserves_exact_causal_lengths_across_ranks_and_cached_prefix(self):
        """Critical regression check: sliced chunks MUST produce exact per-rank causal_lengths."""
        for tp in (4, 3):
            for prefix_len, total_q in ((0, 2048), (1024, 2048), (1000, 2051), (5000, 4096)):
                num_rows = prefix_len + total_q
                chunk = SparseMQAPrefillChunk(
                    tokens=slice(0, total_q),
                    requests=slice(0, 1),
                    block_table=torch.arange(64, dtype=torch.int32).view(1, 64),
                    seq_lens=torch.tensor([num_rows], dtype=torch.int32),
                    workspace_starts=torch.tensor([0], dtype=torch.int32),
                    num_rows=num_rows,
                )
                baseline_lengths = chunk.causal_lengths(torch.device("cpu")).clone()
                self.assertEqual(baseline_lengths[0].item(), prefix_len + 1)
                self.assertEqual(baseline_lengths[-1].item(), num_rows)

                meta = SparseMQAMetadata(
                    num_actual_tokens=total_q,
                    block_table=chunk.block_table,
                    slot_mapping=torch.arange(total_q, dtype=torch.int32),
                    token_to_req=torch.zeros(total_q, dtype=torch.int32),
                    num_fp8_tokens=0,
                    prefill=SparseMQAPrefill(
                        request_ids=torch.zeros(total_q, dtype=torch.int32),
                        workspace_starts=chunk.workspace_starts,
                        chunks=[chunk],
                    ),
                )
                rows_per_rank = (total_q + tp - 1) // tp
                parts = []
                for rank in range(tp):
                    lo = rank * rows_per_rank
                    hi = min(lo + rows_per_rank, total_q)
                    cut = ra._cut_attention(meta, lo, hi)
                    self.assertEqual(cut.num_actual_tokens, hi - lo)
                    topk = torch.zeros((hi - lo, 2048), dtype=torch.int32)
                    self.assertIsNotNone(cut.direct_prefill_indices(topk))
                    self.assertEqual(len(cut.prefill.chunks), 1)
                    parts.append(cut.prefill.chunks[0].causal_lengths(torch.device("cpu")))
                with self.subTest(tp=tp, prefix_len=prefix_len, total_q=total_q):
                    self.assertTrue(torch.equal(torch.cat(parts), baseline_lengths))

    def test_cut_attention_two_requests_uneven_chunks(self):
        """Two requests in separate chunks split unevenly across TP4 ranks."""
        c0 = SparseMQAPrefillChunk(
            tokens=slice(0, 700),
            requests=slice(0, 1),
            block_table=torch.zeros((1, 16), dtype=torch.int32),
            seq_lens=torch.tensor([900], dtype=torch.int32),
            workspace_starts=torch.tensor([0], dtype=torch.int32),
            num_rows=900,
        )
        c1 = SparseMQAPrefillChunk(
            tokens=slice(700, 2200),
            requests=slice(1, 2),
            block_table=torch.zeros((1, 32), dtype=torch.int32),
            seq_lens=torch.tensor([2000], dtype=torch.int32),
            workspace_starts=torch.tensor([0], dtype=torch.int32),
            num_rows=2000,
        )
        ref = torch.cat([c0.causal_lengths(torch.device("cpu")), c1.causal_lengths(torch.device("cpu"))])
        meta = SparseMQAMetadata(
            num_actual_tokens=2200,
            block_table=torch.zeros((2, 32), dtype=torch.int32),
            slot_mapping=torch.arange(2200, dtype=torch.int32),
            token_to_req=torch.cat([torch.zeros(700, dtype=torch.int32), torch.ones(1500, dtype=torch.int32)]),
            num_fp8_tokens=0,
            prefill=SparseMQAPrefill(
                request_ids=torch.cat([torch.zeros(700, dtype=torch.int32), torch.ones(1500, dtype=torch.int32)]),
                workspace_starts=torch.zeros(2, dtype=torch.int32),
                chunks=[c0, c1],
            ),
        )
        reconstructed = []
        for rank in range(4):
            lo, hi = rank * 550, (rank + 1) * 550
            cut = ra._cut_attention(meta, lo, hi)
            for ch in cut.prefill.chunks:
                reconstructed.append(ch.causal_lengths(torch.device("cpu")))
        self.assertTrue(torch.equal(torch.cat(reconstructed), ref))

    def test_cut_indexer_tracks_b12x_heads_and_skip_kv_gather(self):
        """b12x_heads drops to 0 below MIN_ROWS and never falsely suppresses DeepGEMM KV gather."""
        c0 = _IdxChunk(
            token_start=0,
            token_end=600,
            cu_seqlen_ks=torch.zeros(600, dtype=torch.int32),
            cu_seqlen_ke=torch.arange(1, 601, dtype=torch.int32),
            skip_kv_gather=False,
            b12x_heads=8,
        )
        c1 = _IdxChunk(
            token_start=600,
            token_end=1000,
            cu_seqlen_ks=torch.zeros(400, dtype=torch.int32),
            cu_seqlen_ke=torch.arange(601, 1001, dtype=torch.int32),
            skip_kv_gather=True,
            b12x_heads=0,
        )
        meta = _IdxMeta(prefill=_IdxPrefill([c0, c1]), slot_mapping=torch.arange(1000, dtype=torch.int32))
        # Slice covering 520 rows of c0 (keeps b12x_heads=8) + 200 rows of c1 (DeepGEMM MUST NOT skip KV gather!).
        cut_a = ra._cut_indexer(meta, 80, 800)
        self.assertEqual(len(cut_a.prefill.chunks), 2)
        self.assertEqual(cut_a.prefill.chunks[0].b12x_heads, 8)
        self.assertEqual((cut_a.prefill.chunks[0].token_start, cut_a.prefill.chunks[0].token_end), (0, 520))
        self.assertFalse(cut_a.prefill.chunks[1].skip_kv_gather)
        self.assertEqual(cut_a.prefill.chunks[1].b12x_heads, 0)
        self.assertEqual((cut_a.prefill.chunks[1].token_start, cut_a.prefill.chunks[1].token_end), (520, 720))

        # Slice covering 100 rows of c0 (< MIN_ROWS -> falls back to DeepGEMM, so c1 CAN skip KV gather).
        cut_b = ra._cut_indexer(meta, 500, 900)
        self.assertEqual(cut_b.prefill.chunks[0].b12x_heads, 0)
        self.assertFalse(cut_b.prefill.chunks[0].skip_kv_gather)
        self.assertTrue(cut_b.prefill.chunks[1].skip_kv_gather)
        self.assertEqual(b12x_index.MIN_ROWS, 512)

    def test_row_step_gates_all_boundary_and_safety_conditions(self):
        """Test 47/48/49 local, 511/512/513 & 2047/2048/2049 global, decode, FP8, DBO, DCP, PCP, graph."""
        mixer = SimpleNamespace(
            full_heads=object(),
            indexer=SimpleNamespace(k_cache=SimpleNamespace(prefix="idx")),
            attn=SimpleNamespace(layer_name="attn", impl=SimpleNamespace(dcp_world_size=1)),
        )

        def check(
            *,
            world: int = 4,
            rank: int = 0,
            rows: int = 512,
            num_tokens: int = 2048,
            actual: int = 2048,
            cg_mode: CUDAGraphMode = CUDAGraphMode.NONE,
            capturing: bool = False,
            dbo: bool = False,
            dcp: int = 1,
            num_decode_tokens: int = 0,
            num_fp8_tokens: int = 0,
            has_idx_prefill: bool = True,
            has_attn_prefill: bool = True,
            shardq: object | None = None,
            pcp: object | None = None,
            slot_len: int | None = None,
        ):
            mixer.attn.impl.dcp_world_size = dcp
            slots = torch.arange(actual if slot_len is None else slot_len, dtype=torch.int32)
            idx_chunk = _IdxChunk(
                0,
                actual,
                torch.zeros(actual, dtype=torch.int32),
                torch.arange(1, actual + 1, dtype=torch.int32),
                pcp_deinterleave_idx=pcp,
            )
            idx_meta = _IdxMeta(
                prefill=_IdxPrefill([idx_chunk], shardq_gather_indices=shardq) if has_idx_prefill else None,
                slot_mapping=slots,
                num_decode_tokens=num_decode_tokens,
            )
            attn_chunk = SparseMQAPrefillChunk(
                tokens=slice(0, actual),
                requests=slice(0, 1),
                block_table=torch.zeros((1, 8), dtype=torch.int32),
                seq_lens=torch.tensor([actual], dtype=torch.int32),
                workspace_starts=torch.tensor([0], dtype=torch.int32),
                num_rows=actual,
            )
            attn_meta = SparseMQAMetadata(
                num_actual_tokens=actual,
                block_table=torch.zeros((1, 8), dtype=torch.int32),
                slot_mapping=slots,
                token_to_req=torch.zeros(actual, dtype=torch.int32),
                num_fp8_tokens=num_fp8_tokens,
                prefill=SparseMQAPrefill(
                    request_ids=torch.zeros(actual, dtype=torch.int32),
                    workspace_starts=torch.tensor([0], dtype=torch.int32),
                    chunks=[attn_chunk],
                )
                if has_attn_prefill
                else None,
            )
            fwd = SimpleNamespace(
                cudagraph_runtime_mode=cg_mode,
                attn_metadata={"idx": idx_meta, "attn": attn_meta},
            )
            with (
                mock.patch.object(ra, "get_forward_context", return_value=fwd),
                mock.patch.object(ra, "get_tensor_model_parallel_world_size", return_value=world),
                mock.patch.object(ra, "get_tensor_model_parallel_rank", return_value=rank),
                mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=capturing),
                mock.patch.object(ra, "dbo_enabled", return_value=dbo),
            ):
                return ra.row_step(mixer, rows, num_tokens)

        # Global 511/512/513 and 2047/2048/2049 boundaries
        self.assertIsNone(check(rows=128, num_tokens=511, actual=511))
        self.assertIsNotNone(check(rows=128, num_tokens=512, actual=512))
        self.assertIsNotNone(check(rows=129, num_tokens=513, actual=513))
        for t in (2047, 2048, 2049):
            self.assertIsNotNone(check(rows=(t + 3) // 4, num_tokens=t, actual=t))

        # Local rows 47/48/49 boundary on last rank (world=4, rows=171 -> 3*171=513; +47/+48/+49)
        self.assertIsNone(check(rows=171, num_tokens=560, actual=560))  # last rank has 47
        self.assertIsNone(check(rows=171, num_tokens=561, actual=561))  # last rank has 48
        self.assertIsNotNone(check(rows=171, num_tokens=562, actual=562))  # last rank has 49
        self.assertIsNone(check(world=4, rows=48, num_tokens=512, actual=512))

        # Safety refusals: CUDA graph, capture, DBO, DCP, mixed decode, FP8 short prefill, PCP, ShardQ, padding, short slots
        self.assertIsNone(check(cg_mode=CUDAGraphMode.FULL))
        self.assertIsNone(check(capturing=True))
        self.assertIsNone(check(dbo=True))
        self.assertIsNone(check(dcp=2))
        self.assertIsNone(check(num_decode_tokens=1))
        self.assertIsNone(check(num_fp8_tokens=1))
        self.assertIsNone(check(has_idx_prefill=False))
        self.assertIsNone(check(has_attn_prefill=False))
        self.assertIsNone(check(shardq=torch.tensor([0])))
        self.assertIsNone(check(pcp=torch.tensor([0])))
        self.assertIsNone(check(num_tokens=2040, actual=2048))
        self.assertIsNone(check(slot_len=2047))

    def test_forward_rows_matches_full_attention_and_skips_padding_writes(self):
        """End-to-end multi-rank TP4 & TP3 forward_rows matches baseline and writes only [:actual]."""
        hidden, head_dim, real_heads, idx_dim, idx_heads = 64, 16, 8, 16, 4
        q_size, kv_size, v_size = real_heads * head_dim, head_dim, head_dim
        torch.manual_seed(2101)
        w_qkv = torch.randn(q_size + kv_size + v_size, hidden, dtype=torch.float32) * 0.1
        w_o = torch.randn(hidden, q_size, dtype=torch.float32) * 0.1
        w_iq = torch.randn(idx_heads * idx_dim, hidden, dtype=torch.float32) * 0.1
        w_ikw = torch.randn(idx_dim + idx_heads, hidden, dtype=torch.float32) * 0.1

        def baseline(x: torch.Tensor) -> torch.Tensor:
            qkv = x @ w_qkv.T
            q, k, v = qkv.split([q_size, kv_size, v_size], dim=-1)
            q = q.view(len(x), real_heads, head_dim)
            scores = torch.einsum("thd,sd->ths", q, k) * (head_dim**-0.5)
            causal = torch.triu(torch.full((len(x), len(x)), float("-inf")), diagonal=1)
            probs = torch.softmax(scores + causal[:, None, :], dim=-1)
            out = torch.einsum("ths,sd->thd", probs, v).reshape(len(x), q_size)
            return out @ w_o.T

        for tp, actual in ((4, 521), (3, 521)):  # non-divisible length -> padded last rank!
            x = torch.randn(actual, hidden, dtype=torch.float32)
            expected = baseline(x)
            rows = (actual + tp - 1) // tp
            padded_tokens = rows * tp
            x_padded = torch.nn.functional.pad(x, (0, 0, 0, padded_tokens - actual))
            shards = x_padded.chunk(tp, dim=0)
            group = spark.Group(tp)
            fwd_by_rank: dict[int, SimpleNamespace] = {}

            def run_rank(rank: int):
                group.here.rank = rank
                written_ik, written_kv = [], []
                kv_store: dict[str, torch.Tensor] = {}

                class FakeIndexer:
                    head_dim = idx_dim
                    n_heads = idx_heads
                    k_cache = SimpleNamespace(prefix="idx")

                    def project_rows(self, inp):
                        return inp @ w_iq.T, inp @ w_ikw.T

                    def write_keys(self, all_ik):
                        written_ik.append(all_ik.shape[0])

                    def score(self, hidden_states, q, weights):
                        assert hidden_states.shape[0] == q.shape[0] == weights.shape[0]

                class FakeAttnImpl:
                    dcp_world_size = 1

                    def do_kv_cache_update(self, attn, k, v, kv_cache, slot_mapping):
                        written_kv.append((k.shape[0], slot_mapping.shape[0]))
                        kv_store["k"] = k[:, 0, :].clone()
                        kv_store["v"] = v[:, 0, :].clone()

                    def forward(self, attn, query, _k, _v, kv_cache, attn_cut, out):
                        lengths = attn_cut.prefill.chunks[0].causal_lengths(query.device)
                        k_all, v_all = kv_store["k"], kv_store["v"]
                        scores = torch.einsum("thd,sd->ths", query, k_all) * (head_dim**-0.5)
                        pos = torch.arange(len(k_all), device=query.device)[None, :]
                        mask = pos >= lengths[:, None]
                        scores = scores.masked_fill(mask[:, None, :], float("-inf"))
                        probs = torch.softmax(scores, dim=-1)
                        out.copy_(torch.einsum("ths,sd->thd", probs, v_all))
                        return out

                full_heads = SimpleNamespace(
                    split=[q_size, kv_size, v_size],
                    qkv=_SimpleLinear(w_qkv),
                    o=_SimpleLinear(w_o),
                )
                mixer = SimpleNamespace(
                    head_dim=head_dim,
                    full_heads=full_heads,
                    indexer=FakeIndexer(),
                    attn=SimpleNamespace(layer_name="attn", kv_cache=None, impl=FakeAttnImpl()),
                )
                slots = torch.arange(padded_tokens, dtype=torch.int32)
                slots[actual:] = -1
                idx_meta = _IdxMeta(
                    prefill=_IdxPrefill([_IdxChunk(0, actual, torch.zeros(actual, dtype=torch.int32), torch.arange(1, actual + 1, dtype=torch.int32))]),
                    slot_mapping=slots,
                )
                attn_chunk = SparseMQAPrefillChunk(
                    tokens=slice(0, actual),
                    requests=slice(0, 1),
                    block_table=torch.zeros((1, 16), dtype=torch.int32),
                    seq_lens=torch.tensor([actual], dtype=torch.int32),
                    workspace_starts=torch.tensor([0], dtype=torch.int32),
                    num_rows=actual,
                )
                attn_meta = SparseMQAMetadata(
                    num_actual_tokens=actual,
                    block_table=torch.zeros((1, 16), dtype=torch.int32),
                    slot_mapping=slots,
                    token_to_req=torch.zeros(actual, dtype=torch.int32),
                    prefill=SparseMQAPrefill(
                        request_ids=torch.zeros(actual, dtype=torch.int32),
                        workspace_starts=torch.tensor([0], dtype=torch.int32),
                        chunks=[attn_chunk],
                    ),
                )
                fwd = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE, attn_metadata={"idx": idx_meta, "attn": attn_meta})
                fwd_by_rank[rank] = fwd
                step = ra.row_step(mixer, rows, padded_tokens)
                self.assertIsNotNone(step)
                out = ra.forward_rows(mixer, shards[rank], padded_tokens, step)
                self.assertIs(fwd.attn_metadata["idx"], idx_meta)
                self.assertIs(fwd.attn_metadata["attn"], attn_meta)
                self.assertEqual(written_ik, [actual])
                self.assertEqual(written_kv, [(actual, actual)])
                return out

            with (
                mock.patch.object(ra, "get_forward_context", lambda: fwd_by_rank[group.rank]),
                mock.patch.object(ra, "get_tensor_model_parallel_world_size", lambda: tp),
                mock.patch.object(ra, "get_tensor_model_parallel_rank", lambda: group.rank),
                mock.patch.object(ra, "sp_all_gather", lambda t: group.all_gather(t, 0)),
                mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False),
                mock.patch.object(ra, "dbo_enabled", lambda: False),
            ):
                rank_outputs = group.run(*(lambda r=r: run_rank(r) for r in range(tp)))
            combined = torch.cat(rank_outputs, dim=0)[:actual]
            with self.subTest(tp=tp, actual=actual):
                self.assertTrue(torch.allclose(combined, expected, atol=1e-5, rtol=1e-5))
                # Padding tail on last rank is strictly zeroed.
                if padded_tokens > actual:
                    self.assertTrue(rank_outputs[-1][-(padded_tokens - actual) :].eq(0).all())

    def test_strands_skips_prefill_only_and_snapshot_fingerprint_and_launcher_defaults(self):
        """FullHeads is skipped by Strands, hashed by snapshot fingerprint, and enabled on TP3/TP4 MXFP8."""
        src = (ROOT / "ml5_spark/strands.py").read_text(encoding="utf-8")
        self.assertIn("_ml5_prefill_only", src)
        self.assertIn("VLLM_ML5_ROW_ATTENTION", snapshot.WEIGHT_SETTINGS)

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "consolidated-00001.safetensors").write_bytes(b"x" * 64)
            with mock.patch.dict(os.environ, {"VLLM_ML5_ROW_ATTENTION": "0"}):
                fp0 = snapshot.fingerprint(d, 4)
            with mock.patch.dict(os.environ, {"VLLM_ML5_ROW_ATTENTION": "1"}):
                fp1 = snapshot.fingerprint(d, 4)
            self.assertNotEqual(fp0, fp1)

        for chosen, tp, expected in (("abdc", 4, "1"), ("abd", 3, "1"), ("ab", 2, None), ("a", 1, None)):
            nodes = launch.load_nodes(chosen)
            _, env = launch.rank_command(nodes, nodes[0], planned())
            self.assertEqual(env.get("VLLM_ML5_ROW_ATTENTION"), expected, tp)
            _, ref_env = launch.rank_command(nodes, nodes[0], planned(reference=True))
            self.assertNotIn("VLLM_ML5_ROW_ATTENTION", ref_env, tp)
            if tp >= 3:
                _, off_env = launch.rank_command(nodes, nodes[0], planned(env=[("VLLM_ML5_ROW_ATTENTION", "0")]))
                self.assertEqual(off_env["VLLM_ML5_ROW_ATTENTION"], "0")
        # TP3 --paged-tp3 must not enable row-attention
        nodes3 = launch.load_nodes("abd")
        _, paged3_env = launch.rank_command(nodes3, nodes3[0], planned(paged_tp3=True))
        self.assertNotIn("VLLM_ML5_ROW_ATTENTION", paged3_env)


if __name__ == "__main__":
    unittest.main()
