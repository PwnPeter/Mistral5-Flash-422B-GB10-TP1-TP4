# SPDX-License-Identifier: Apache-2.0
"""Offline scheduler & KV admission tests for vLLM #75724 + #77406 (patches/2201)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/sparknet"), str(ROOT / "tests")]

import runner  # noqa: E402
import spark  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (  # noqa: E402
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
)
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput  # noqa: E402
from vllm.v1.request import Request, RequestStatus  # noqa: E402


def _make_hybrid_scheduler(
    *,
    block_size: int = 16,
    num_blocks: int = 8,
    max_num_batched_tokens: int = 64,
    max_model_len: int = 128,
    num_speculative_tokens: int = 3,
    num_lookahead_tokens: int | None = None,
    enable_prefix_caching: bool = True,
) -> Scheduler:
    """Real hybrid FullAttention + prefix-cached Mamba scheduler (matches Flash GDP+Attention)."""
    with tempfile.TemporaryDirectory() as d:
        spec_cfg = (
            {"method": "mtp", "num_speculative_tokens": num_speculative_tokens}
            if num_speculative_tokens > 0
            else None
        )
        cfg = spark.engine_config(
            spark.PARAMS,
            1,
            Path(d),
            enable_prefix_caching=enable_prefix_caching,
            max_model_len=max_model_len,
            max_num_seqs=8,
            max_num_batched_tokens=max_num_batched_tokens,
            speculative_config=spec_cfg,
        )
    cfg.cache_config.block_size = block_size
    cfg.cache_config.hash_block_size = block_size
    cfg.cache_config.num_gpu_blocks = num_blocks
    cfg.scheduler_config.scheduler_reserve_full_isl = True
    cfg.scheduler_config.watermark = 0.0
    attn_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=spark.torch.bfloat16,
    )
    mamba_spec = MambaSpec(
        block_size=block_size,
        shapes=((4, 4),),
        dtypes=(spark.torch.bfloat16,),
    )
    kv_cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                kv_cache_specs={"attn0": attn_spec},
                manager_config=FullAttentionManager.config(),
                block_size=block_size,
            ),
            KVCacheGroup(
                kv_cache_specs={"mamba0": mamba_spec},
                manager_config=MambaManager.config(
                    enable_prefix_caching=enable_prefix_caching,
                    num_speculative_blocks=num_speculative_tokens,
                ),
                block_size=block_size,
            ),
        ],
        hash_block_size=block_size,
        cache_hit_alignment_tokens=block_size,
    )
    init_none_hash(runner.sha256)
    with mock.patch.object(cfg.model_config, "multimodal_config", None):
        sched = Scheduler(
            cfg,
            kv_cfg,
            runner.StructuredOutputManager(cfg),
            block_size=block_size,
            hash_block_size=block_size,
        )
    if num_lookahead_tokens is not None:
        sched.num_lookahead_tokens = num_lookahead_tokens
        sched._decode_step_main_tokens = 1 + sched.num_spec_tokens if sched.num_spec_tokens else 0
        sched._decode_step_tokens = (
            sched._decode_step_main_tokens + sched.num_lookahead_tokens
            if sched.num_spec_tokens
            else 0
        )
    return sched


def _make_fa_scheduler(
    *,
    block_size: int = 16,
    num_blocks: int = 7,
    max_num_batched_tokens: int = 64,
    max_model_len: int = 128,
    enable_prefix_caching: bool = False,
    num_speculative_tokens: int = 3,
    num_lookahead_tokens: int | None = None,
    scheduler_reserve_full_isl: bool = True,
) -> Scheduler:
    with tempfile.TemporaryDirectory() as d:
        spec_cfg = (
            {"method": "mtp", "num_speculative_tokens": num_speculative_tokens}
            if num_speculative_tokens > 0
            else None
        )
        cfg = spark.engine_config(
            spark.PARAMS,
            1,
            Path(d),
            enable_prefix_caching=enable_prefix_caching,
            max_model_len=max_model_len,
            max_num_seqs=8,
            max_num_batched_tokens=max_num_batched_tokens,
            speculative_config=spec_cfg,
        )
    cfg.cache_config.block_size = block_size
    cfg.cache_config.hash_block_size = block_size
    cfg.cache_config.num_gpu_blocks = num_blocks
    cfg.scheduler_config.scheduler_reserve_full_isl = scheduler_reserve_full_isl
    cfg.scheduler_config.watermark = 0.0
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=spark.torch.bfloat16,
    )
    kv_cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                kv_cache_specs={"layer0": spec},
                manager_config=FullAttentionManager.config(),
                block_size=block_size,
            )
        ],
        hash_block_size=block_size,
        cache_hit_alignment_tokens=block_size,
    )
    init_none_hash(runner.sha256)
    with mock.patch.object(cfg.model_config, "multimodal_config", None):
        sched = Scheduler(
            cfg,
            kv_cfg,
            runner.StructuredOutputManager(cfg),
            block_size=block_size,
            hash_block_size=block_size,
        )
    if num_lookahead_tokens is not None:
        sched.num_lookahead_tokens = num_lookahead_tokens
        sched._decode_step_main_tokens = 1 + sched.num_spec_tokens if sched.num_spec_tokens else 0
        sched._decode_step_tokens = (
            sched._decode_step_main_tokens + sched.num_lookahead_tokens
            if sched.num_spec_tokens
            else 0
        )
    return sched


def _add_req(
    sched: Scheduler,
    req_id: str,
    num_tokens: int,
    max_tokens: int,
    *,
    token_val: int = 11,
    logprob_token_ids: list[int] | None = None,
    extra_args: dict | None = None,
) -> Request:
    params = SamplingParams(
        temperature=0,
        max_tokens=max_tokens,
        logprob_token_ids=logprob_token_ids,
        extra_args=extra_args,
    )
    hasher = get_request_block_hasher(sched.hash_block_size, runner.sha256)
    req = Request(req_id, [token_val] * num_tokens, params, None, block_hasher=hasher)
    sched.add_request(req)
    return req


class Admission77406Test(unittest.TestCase):
    def test_full_sequence_admission_covers_decode_step_but_skips_when_max_tokens_is_1(self):
        """Upstream #77406: max_tokens=4 waits to avoid post-prefill preemption;
        max_tokens=1 finishes on prefill so it admits immediately and frees cleanly."""
        for lookahead, num_tokens in ((0, 30), (3, 29)):
            for max_tokens, expects_wait in ((4, True), (1, False)):
                with self.subTest(lookahead=lookahead, num_tokens=num_tokens, max_tokens=max_tokens):
                    sched = _make_fa_scheduler(
                        block_size=16,
                        num_blocks=7,  # 6 usable blocks after null block
                        max_num_batched_tokens=64,
                        max_model_len=96,
                        enable_prefix_caching=False,
                        num_speculative_tokens=3,
                        num_lookahead_tokens=lookahead,
                    )

                    def step():
                        out = sched.schedule()
                        ids = list(out.num_scheduled_tokens)
                        sampled = [
                            sched.requests[r].num_computed_tokens >= sched.requests[r].num_tokens
                            for r in ids
                        ]
                        sched.update_from_output(
                            out,
                            ModelRunnerOutput(
                                req_ids=ids,
                                sampled_token_ids=[[7] if s else [] for s in sampled],
                                logprobs=None,
                                prompt_logprobs_dict={},
                                pooler_output=[],
                            ),
                        )
                        sched.update_draft_token_ids(
                            DraftTokenIds(ids, [[7, 7, 7] if s else [] for s in sampled])
                        )

                    # Two decodes take 2 blocks each (4 blocks total), leaving 2 free blocks (32 slots).
                    _add_req(sched, "d0", 17, 12, token_val=1)
                    _add_req(sched, "d1", 17, 12, token_val=2)
                    while any(r.num_computed_tokens < r.num_prompt_tokens for r in sched.requests.values()):
                        step()

                    req = _add_req(sched, "v", num_tokens, max_tokens, token_val=3)
                    step()
                    self.assertEqual(req in sched.waiting, expects_wait)

                    for _ in range(100):
                        if not sched.requests:
                            break
                        step()
                    self.assertFalse(sched.requests)
                    self.assertEqual(req.num_preemptions, 0)
                    # All 6 usable blocks cleanly returned to the pool.
                    self.assertEqual(sched.kv_cache_manager.get_num_free_blocks(), 6)

    def test_terminal_prefill_still_reserves_lookahead_for_chunked_prompt(self):
        """Upstream #77406: final prefill chunk still allocates num_lookahead_tokens,
        so with 32 usable slots and lookahead=3, 29 tokens admits and 30 tokens waits."""
        for num_tokens, admitted in ((29, True), (30, False)):
            with self.subTest(num_tokens=num_tokens):
                sched = _make_fa_scheduler(
                    block_size=16,
                    num_blocks=3,  # 2 usable blocks = 32 slots
                    max_num_batched_tokens=20,
                    max_model_len=128,
                    enable_prefix_caching=False,
                    num_speculative_tokens=3,
                    num_lookahead_tokens=3,
                )
                req = _add_req(sched, "chunked", num_tokens, max_tokens=1)
                out = sched.schedule()
                if not admitted:
                    self.assertFalse(out.num_scheduled_tokens)
                    continue
                self.assertEqual(out.num_scheduled_tokens, {"chunked": 20})
                sched.update_from_output(
                    out,
                    ModelRunnerOutput(
                        req_ids=["chunked"],
                        sampled_token_ids=[[]],
                        logprobs=None,
                        prompt_logprobs_dict={},
                        pooler_output=[],
                    ),
                )
                out2 = sched.schedule()
                self.assertEqual(out2.num_scheduled_tokens, {"chunked": num_tokens - 20})
                sched.update_from_output(
                    out2,
                    ModelRunnerOutput(
                        req_ids=["chunked"],
                        sampled_token_ids=[[7]],
                        logprobs=None,
                        prompt_logprobs_dict={},
                        pooler_output=[],
                    ),
                )
                self.assertEqual(req.status, RequestStatus.FINISHED_LENGTH_CAPPED)
                self.assertEqual(sched.kv_cache_manager.get_num_free_blocks(), 2)

    def test_diffusion_num_sampled_zero_still_reserves_decode_step_for_max_tokens_1(self):
        """When num_sampled_tokens_per_step == 0 (diffusion), prefill samples no token,
        so even max_tokens=1 must keep the full decode-step reservation."""
        sched = _make_fa_scheduler(
            block_size=16,
            num_blocks=3,  # 32 usable slots
            max_num_batched_tokens=64,
            max_model_len=128,
            num_speculative_tokens=3,
        )
        sched.num_sampled_tokens_per_step = 0
        _add_req(sched, "diff", 30, max_tokens=1)
        out = sched.schedule()
        self.assertFalse(out.num_scheduled_tokens)

    def test_max_model_len_prompt_clamps_decode_tokens_and_never_hangs(self):
        """Adding num_decode_step_tokens must clamp to max_model_len so an exact
        max_model_len prompt admits cleanly on an empty pool."""
        sched = _make_fa_scheduler(
            block_size=16,
            num_blocks=5,  # 4 usable blocks = 64 slots == max_model_len
            max_num_batched_tokens=64,
            max_model_len=64,
            num_speculative_tokens=3,
        )
        req = _add_req(sched, "full", 64, max_tokens=4)
        out = sched.schedule()
        self.assertEqual(out.num_scheduled_tokens, {"full": 64})
        # Also verify get_request_remaining_blocks clamps after adding extra tokens.
        self.assertEqual(sched.kv_cache_manager.get_request_remaining_blocks(req, num_extra_tokens=10), 0)

    def test_resumed_request_near_max_tokens_skips_decode_step(self):
        """A preempted/resumed request with 1 output token left (num_output_tokens + 1 >= max_tokens)
        takes the terminal-prefill admission relief (29 + lookahead 3 = 32 slots fits in 2 blocks)."""
        sched = _make_fa_scheduler(
            block_size=16,
            num_blocks=3,  # 32 usable slots
            max_num_batched_tokens=64,
            max_model_len=128,
            num_speculative_tokens=3,
            num_lookahead_tokens=3,
        )
        req = _add_req(sched, "resumed", 26, max_tokens=4)
        req.append_output_token_ids([101, 102, 103])  # num_tokens=29, 3 of 4 output tokens already produced
        out = sched.schedule()
        self.assertEqual(out.num_scheduled_tokens, {"resumed": 29})
        sched.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=["resumed"],
                sampled_token_ids=[[104]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
        self.assertEqual(req.status, RequestStatus.FINISHED_LENGTH_CAPPED)
        self.assertEqual(sched.kv_cache_manager.get_num_free_blocks(), 2)

    def test_flash_hybrid_scheduler_reserve_full_isl_and_scoring_release(self):
        """On the real Flash 422B hybrid GDP+Attention scheduler, scheduler_reserve_full_isl is True,
        _decode_step_tokens replaces _spec_decode_step_blocks, and /score (ml5_scoring, max_tokens=1)
        admits and releases KV blocks with zero leaks."""
        import test_serving

        sched = test_serving.scheduler(4)
        self.assertTrue(sched.scheduler_reserve_full_isl)
        self.assertFalse(hasattr(sched, "_spec_decode_step_blocks"))
        expected_main = 1 + sched.num_spec_tokens if sched.num_spec_tokens else 0
        self.assertEqual(sched._decode_step_main_tokens, expected_main)
        self.assertEqual(
            sched._decode_step_tokens,
            expected_main + sched.num_lookahead_tokens if sched.num_spec_tokens else 0,
        )
        free_before = sched.kv_cache_manager.get_num_free_blocks()

        test_serving.add(
            sched,
            0,
            64,
            max_tokens=1,
            logprob_token_ids=[11, 12],
            extra_args={"ml5_scoring": True},
        )
        out = sched.schedule()
        self.assertTrue(out.ml5_scoring)
        self.assertEqual(out.num_scheduled_tokens, {"0": 64})
        sched.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=["0"],
                sampled_token_ids=[[11]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
        self.assertFalse(sched.requests)
        self.assertEqual(sched.kv_cache_manager.get_num_free_blocks(), free_before)
        # Also verify _request_remaining_blocks on the real Flash hybrid scheduler is positive
        # for an unallocated decode request and cleans up cleanly on abort.
        test_serving.add(sched, 1, 128, max_tokens=4)
        self.assertGreater(sched._request_remaining_blocks(sched.requests["1"]), 0)
        sched.finish_requests(["1"], RequestStatus.FINISHED_ABORTED)
        self.assertEqual(sched.kv_cache_manager.get_num_free_blocks(), free_before)

    def test_recyclable_hit_blocks_counts_sole_owner_suffix_only(self):
        """num_recyclable_hit_blocks returns 0 for non-capped managers and counts ref_cnt==1
        non-null suffix blocks for recycling-capped (SWA) managers."""
        from vllm.v1.core.kv_cache_utils import KVCacheBlock
        from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager

        null_b = KVCacheBlock(block_id=0)
        null_b.is_null = True
        b1 = KVCacheBlock(block_id=1)
        b1.ref_cnt = 1
        b2 = KVCacheBlock(block_id=2)
        b2.ref_cnt = 2
        b3 = KVCacheBlock(block_id=3)
        b3.ref_cnt = 1
        # Only suffix after null_b is counted; ref_cnt == 1 only -> b1 and b3 -> 2.
        self.assertEqual(SingleTypeKVCacheManager._num_recyclable_blocks([b1, null_b, b1, b2, b3]), 2)

    def test_allocate_slots_full_sequence_respects_reserved_blocks_and_watermark(self):
        """Full-sequence admission check must subtract reserved_blocks and account for
        num_decode_step_tokens + watermark consistently."""
        sched = _make_fa_scheduler(
            block_size=16,
            num_blocks=5,  # 4 usable blocks
            max_num_batched_tokens=64,
            max_model_len=128,
            num_speculative_tokens=3,
        )
        req = _add_req(sched, "r", 30, max_tokens=4)
        # 30 + 4 = 34 tokens -> 3 blocks needed. With 2 reserved blocks, only 2 free -> rejected!
        self.assertIsNone(
            sched.kv_cache_manager.allocate_slots(
                req,
                30,
                full_sequence_must_fit=True,
                reserved_blocks=2,
                num_decode_step_tokens=4,
            )
        )
        # Terminal prefill (num_decode_step_tokens=0) needs 2 blocks -> fits beside 2 reserved blocks!
        blocks = sched.kv_cache_manager.allocate_slots(
            req,
            30,
            full_sequence_must_fit=True,
            reserved_blocks=2,
            num_decode_step_tokens=0,
        )
        self.assertIsNotNone(blocks)
        sched.kv_cache_manager.free(req)
        self.assertEqual(sched.kv_cache_manager.get_num_free_blocks(), 4)

    def test_hybrid_mamba_block_boundary_first_decode_and_terminal_relief(self):
        """Regression test (Astra P1-3): prefix-cached hybrid Attention+Mamba at an exact
        block boundary (block_size=16, prompt=16) for both K=3 and K=6:
        - Decode admission reserves prefill (FA 2 + Mamba 1+K) + 1 retained first-decode Mamba block.
        - Under tight pool pressure (exactly prefill blocks free), ordinary max_tokens=4 waits
          while terminal max_tokens=1 / /score reserves 0 extra Mamba decode blocks, completes
          immediately with 0 preemptions, and releases 100% of blocks.
        - With +1 block free, max_tokens=4 admits, reports remaining_blocks==1 after prefill,
          completes first decode cleanly with 0 preemptions, and drops remaining_blocks to 0.
        - Prompts that do NOT cross a Mamba block boundary on first decode (prompt=12, K=3)
          add 0 extra Mamba blocks (no over-reservation)."""
        for spec_k, lookahead in ((3, 3), (6, 3)):
            with self.subTest(spec_k=spec_k, lookahead=lookahead):
                # Prefill blocks for prompt=16 with lookahead=3:
                #   FA: cdiv(16 + 3, 16) = 2 blocks
                #   Mamba: cdiv(16, 16) + spec_k = 1 + spec_k blocks
                # First decode crosses block boundary (16 + 1 + spec_k > 16):
                #   Mamba retains block 0 while allocating block 1 -> +1 block!
                prefill_blocks = 2 + (1 + spec_k)  # 6 for K=3, 9 for K=6
                tight_pool = prefill_blocks + 1  # +1 for null block 0

                # 1. Tight pool: ordinary decode waits; terminal /score admits & finishes cleanly!
                sched = _make_hybrid_scheduler(
                    block_size=16,
                    num_blocks=tight_pool,
                    max_num_batched_tokens=64,
                    max_model_len=128,
                    num_speculative_tokens=spec_k,
                    num_lookahead_tokens=lookahead,
                    enable_prefix_caching=True,
                )
                req_dec = _add_req(sched, "dec_tight", 16, max_tokens=4, token_val=5)
                self.assertFalse(sched.schedule().num_scheduled_tokens)
                self.assertIn(req_dec, sched.waiting)
                sched.finish_requests(["dec_tight"], RequestStatus.FINISHED_ABORTED)

                req_score = _add_req(
                    sched, "score_tight", 16, max_tokens=1, token_val=6,
                    logprob_token_ids=[11, 12],
                    extra_args={"ml5_scoring": True},
                )
                out = sched.schedule()
                self.assertTrue(out.ml5_scoring)
                self.assertEqual(out.num_scheduled_tokens, {"score_tight": 16})
                sched.update_from_output(
                    out,
                    ModelRunnerOutput(
                        req_ids=["score_tight"],
                        sampled_token_ids=[[42]],
                        logprobs=None,
                        prompt_logprobs_dict={},
                        pooler_output=[],
                    ),
                )
                self.assertEqual(req_score.status, RequestStatus.FINISHED_LENGTH_CAPPED)
                self.assertEqual(req_score.num_preemptions, 0)
                self.assertEqual(sched.kv_cache_manager.get_num_free_blocks(), prefill_blocks)

                # 2. Pool with +1 Mamba decode-boundary block: max_tokens=4 admits,
                # reports remaining==1 after prefill, runs first decode with 0 preemptions,
                # then reports remaining==0!
                sched2 = _make_hybrid_scheduler(
                    block_size=16,
                    num_blocks=tight_pool + 1,
                    max_num_batched_tokens=64,
                    max_model_len=128,
                    num_speculative_tokens=spec_k,
                    num_lookahead_tokens=lookahead,
                    enable_prefix_caching=True,
                )
                req2 = _add_req(sched2, "dec_ok", 16, max_tokens=4, token_val=7)
                out1 = sched2.schedule()
                self.assertEqual(out1.num_scheduled_tokens, {"dec_ok": 16})
                sched2.update_from_output(
                    out1,
                    ModelRunnerOutput(
                        req_ids=["dec_ok"],
                        sampled_token_ids=[[8]],
                        logprobs=None,
                        prompt_logprobs_dict={},
                        pooler_output=[],
                    ),
                )
                sched2.update_draft_token_ids(DraftTokenIds(["dec_ok"], [[8] * spec_k]))
                # After prefill (16 tokens), first decode still needs +1 Mamba block!
                self.assertEqual(sched2._request_remaining_blocks(req2), 1)
                out2 = sched2.schedule()
                self.assertEqual(out2.num_scheduled_tokens, {"dec_ok": 1 + spec_k})
                self.assertEqual(req2.num_preemptions, 0)
                # After first decode allocates the new Mamba block, remaining drops to 0.
                self.assertEqual(sched2._request_remaining_blocks(req2), 0)
                sched2.finish_requests(["dec_ok"], RequestStatus.FINISHED_ABORTED)
                self.assertEqual(sched2.kv_cache_manager.get_num_free_blocks(), prefill_blocks + 1)

        # 3. Non-boundary prompt (12 + 4 == 16 <= 16 for K=3): 0 extra Mamba decode blocks!
        # FA needs cdiv(12 + 4 + 3, 16) = 2; Mamba needs 1 + 3 = 4 -> total 6 usable blocks fits!
        sched_nb = _make_hybrid_scheduler(
            block_size=16,
            num_blocks=7,  # 6 usable blocks
            max_num_batched_tokens=64,
            max_model_len=128,
            num_speculative_tokens=3,
            num_lookahead_tokens=3,
            enable_prefix_caching=True,
        )
        _add_req(sched_nb, "no_cross", 12, max_tokens=4, token_val=9)
        self.assertEqual(sched_nb.schedule().num_scheduled_tokens, {"no_cross": 12})

    def test_tp4_live_verify_tokens_6_terminal_vs_decode_admission(self):
        """Cover TP4's live VERIFY_TOKENS=6 (num_speculative_tokens=6, DRAFTS=[[1,15,3],[16,16,2]]):
        decode admission accounts for 1 + 6 + lookahead while max_tokens=1 reserves only lookahead."""
        sched = _make_fa_scheduler(
            block_size=16,
            num_blocks=3,  # 2 usable blocks = 32 slots
            max_num_batched_tokens=64,
            max_model_len=128,
            num_speculative_tokens=6,
            num_lookahead_tokens=3,
        )
        self.assertEqual(sched._decode_step_tokens, 1 + 6 + 3)
        # 29 tokens: max_tokens=4 needs 29 + 10 = 39 slots (3 blocks -> blocked);
        # max_tokens=1 needs 29 + 3 = 32 slots (2 blocks -> admitted immediately!).
        req_decode = _add_req(sched, "tp4_dec", 29, max_tokens=4)
        self.assertFalse(sched.schedule().num_scheduled_tokens)
        sched.finish_requests([req_decode.request_id], RequestStatus.FINISHED_ABORTED)

        req_term = _add_req(sched, "tp4_term", 29, max_tokens=1)
        out = sched.schedule()
        self.assertEqual(out.num_scheduled_tokens, {"tp4_term": 29})
        sched.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=["tp4_term"],
                sampled_token_ids=[[42]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
        self.assertEqual(req_term.status, RequestStatus.FINISHED_LENGTH_CAPPED)
        self.assertEqual(sched.kv_cache_manager.get_num_free_blocks(), 2)


if __name__ == "__main__":
    unittest.main()
