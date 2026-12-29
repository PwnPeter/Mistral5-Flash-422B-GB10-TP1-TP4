"""Patch 0304: a prefill step cut in two, where one half computes while the other's all-reduces are on the
wire, gives the outputs and the states of the whole step.

The cut, the metadata of the halves, the threads and their hand-offs are vLLM's own patched code. The model
is a toy (float64) that follows the rules the GDP and attention kernels follow for states and pages."""

import faulthandler
import sys
import threading
import unittest
from collections.abc import Mapping
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np
import torch

from patched import pieces, site_packages

VLLM = site_packages() / "vllm"
PAGE, LAYERS, DIM, DRAFTS = 16, 3, 4, 3
MODES = SimpleNamespace(FULL="full", NONE="none")
now = ModuleType("vllm.forward_context")  # the forward context of the thread that runs
now.ForwardContext, now._forward_context = object, None
stream = threading.local()  # the CUDA stream a thread issues work on
Stream = type("Stream", (), {"wait_event": lambda self, event: None})
Event = type("Event", (), {"record": lambda self, stream: None})
COMPUTE, COMM = Stream(), Stream()


faulthandler.dump_traceback_later(60, exit=True)  # a half that fails leaves the other waiting for ever


def current_stream():
    return getattr(stream, "now", COMPUTE)


def ubatching() -> dict[str, ModuleType]:
    """The modules that ``ubatching.py`` and the all-reduce import."""
    modules = {name: ModuleType(name) for name in ("vllm", "vllm.utils", "vllm.utils.torch_utils", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.ubatching")}
    modules["vllm"].forward_context = modules["vllm.forward_context"] = now
    modules["vllm.utils.torch_utils"].current_stream = current_stream
    with mock.patch.dict(sys.modules, modules):
        path = VLLM / "v1/worker/ubatching.py"
        exec(compile(path.read_text(), str(path), "exec"), modules["vllm.v1.worker.ubatching"].__dict__)
    return modules


MODULES = ubatching()
OVERLAP = MODULES["vllm.v1.worker.ubatching"]
InputBatch = pieces(VLLM / "v1/worker/gpu/input_batch.py", "InputBatch", dataclass=dataclass).InputBatch
cut = pieces(VLLM / "v1/worker/ubatch_utils.py", "UBatchSlice", "_pad_out_ubatch_slices", "maybe_create_ubatch_slices", dataclass=dataclass, np=np)
hybrid = pieces(
    VLLM / "v1/worker/gpu/model_states/mamba_hybrid.py", "MambaHybridAttnMetadata", "MambaHybridModelState.prepare_attn",
    dataclass=dataclass, Mapping=Mapping, ModelSpecificAttnMetadata=object, CUDAGraphMode=MODES, np=np, torch=torch,
    Mamba2AttentionMetadataBuilder=type("Mamba2", (), {}), build_attn_metadata=lambda **arguments: metadata(**arguments),
)  # fmt: skip
runner = pieces(
    VLLM / "v1/worker/gpu/ubatch_utils.py", "create_ubatch_slices", "_chunk_split_point", "_slice_checkpoints", "_slice_input_batch", "_slice_query_start_loc", "_slice_seq_lens",
    "slice_model_inputs", "merge_ubatch_outputs", "adjacent_rows", "UBatchState", "UBatchRunner.prepare", "UBatchRunner.begin_capturable_run",
    np=np, torch=torch, replace=replace, threading=threading, ExitStack=ExitStack, CUDAGraphMode=MODES, current_stream=current_stream,
    NamedTuple=__import__("typing").NamedTuple, UBatchSlice=cut.UBatchSlice, maybe_create_ubatch_slices=cut.maybe_create_ubatch_slices,
    build_slot_mappings_by_layer=lambda slots, config: slots[0], IntermediateTensors=type("Unused", (), {}),
    make_ubatch_contexts=OVERLAP.make_ubatch_contexts, override_forward_context=lambda context: nullcontext(),
    logger=mock.Mock(),
)  # fmt: skip
wire = pieces(VLLM / "distributed/parallel_state.py", "GroupCoordinator._all_reduce_out_place", torch=torch)


def metadata(attn_groups, ubatch_idx, model_specific_attn_metadata, query_start_loc_gpu, seq_lens, block_tables, num_reqs, **rest):
    """What the metadata builders keep of a (half) step."""
    extra = model_specific_attn_metadata
    states = attn_groups[1][0].get_metadata_builder(ubatch_idx).mamba_aligned_state_indices
    return SimpleNamespace(
        rows=num_reqs, starts=query_start_loc_gpu, lengths=seq_lens, pages=block_tables[0], states=states,
        drafts=extra.num_decode_draft_tokens_cpu, accepted=extra.num_accepted_tokens, prefilling=extra.is_prefilling,
        checkpoints=(extra.mamba_prefill_checkpoints or {}).get(1, {}),
    )  # fmt: skip


class Toy:
    """Layers of a recurrence over a pool of states and a mean over the pages of a KV cache, each all-reduced."""

    def __init__(self):
        random = torch.Generator().manual_seed(5)
        draw = lambda *shape: torch.randn(shape, dtype=torch.float64, generator=random)  # noqa: E731
        self.embedding, self.mix = draw(50, DIM), draw(LAYERS, DIM, DIM) / 3
        self.states, self.kv = draw(LAYERS, 64, DIM), draw(LAYERS, 64 * PAGE, DIM)
        self.reductions = []
        group = SimpleNamespace(device_communicator=self)
        wire._all_reduce_out_place.__globals__["_TP"] = group
        self.reduce = lambda x: wire._all_reduce_out_place(group, x)

    def all_reduce(self, x):  # of two ranks with the same share
        self.reductions.append((OVERLAP.dbo_current_ubatch_id(), current_stream()))
        return 2 * x

    def __call__(self, input_ids, positions):
        step = now._forward_context
        x = self.embedding[input_ids]
        for layer in range(LAYERS):
            x = x + self.reduce(self.recurrence(layer, x, step.metadata))
            x = x + self.reduce(self.attention(layer, x, step))
        return x

    def recurrence(self, layer, x, step):
        out, pool = torch.empty_like(x), self.states[layer]
        for row in range(step.rows):
            start, stop = step.starts[row : row + 2].tolist()
            window = step.drafts[row] >= 0  # verification: the state after each token is kept
            assert window != step.prefilling[row]
            resumed = step.lengths[row] > stop - start
            state = pool[step.states[row, step.accepted[row] - 1 if window else 0]] if resumed else torch.zeros(DIM, dtype=x.dtype)
            offset, block = step.checkpoints.get(row, (0, None))
            for token in range(start, stop):
                state = out[token] = torch.tanh(self.mix[layer] @ state + x[token])
                if token - start + 1 == offset:
                    pool[block] = state.clone()
                if window or token == stop - 1:
                    pool[step.states[row, token - start if window else 0]] = state.clone()
        return out

    def attention(self, layer, x, step):
        out, cache = torch.empty_like(x), self.kv[layer]
        cache[step.slots] = x
        step = step.metadata
        for row in range(step.rows):
            start, stop = step.starts[row : row + 2].tolist()
            for token in range(start, stop):
                seen = torch.arange(int(step.lengths[row]) - (stop - token) + 1)
                out[token] = cache[step.pages[row][seen // PAGE] * PAGE + seen % PAGE].mean(0)
        return out


class PrefillOverlap(unittest.TestCase):
    # tokens of the step, tokens computed before it, prompt length; None: decoding, with 3 drafts to verify
    ROWS = ((4, 37, None), (5, 0, 5), (200, 20, 237))

    def step(self, halves: bool, rows=ROWS, checkpoints=None):
        """Outputs, model after one step of ``rows``, and the slices it was cut in. ``checkpoints``: for a row, after how
        many of its tokens the prefix cache wants its state, and in which block."""
        lengths = np.array([n for n, _, _ in rows])
        before = np.array([b for _, b, _ in rows])
        prefilling = np.array([prompt is not None for _, _, prompt in rows])
        starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
        count, tokens = len(rows), int(starts[-1])
        pages = torch.arange(count * 20).reshape(count, 20).flip(1)  # any one-to-one table
        positions = torch.cat([torch.arange(b, b + n) for n, b, _ in rows])
        owner = torch.repeat_interleave(torch.arange(count), torch.from_numpy(lengths))
        slots = pages[owner, positions // PAGE] * PAGE + positions % PAGE
        seq_lens = torch.from_numpy((before + lengths).astype(np.int32))
        fields = dict.fromkeys(InputBatch.__dataclass_fields__) | dict(
            req_ids=[str(r) for r in range(count)], num_reqs=count, num_reqs_after_padding=count,
            idx_mapping=torch.arange(count), idx_mapping_np=np.arange(count), num_scheduled_tokens=lengths,
            num_tokens=tokens, num_tokens_after_padding=tokens, num_draft_tokens=DRAFTS * int((~prefilling).sum()),
            num_draft_tokens_per_req=np.where(prefilling, 0, DRAFTS).astype(np.int32), query_start_loc=torch.from_numpy(starts.copy()),
            query_start_loc_np=starts, seq_lens=seq_lens, seq_lens_cpu_upper_bound=seq_lens.clone(), num_computed_tokens_np=before,
            prefill_len_np=before, num_computed_prefill_tokens_np=before, is_prefilling_np=prefilling, has_prefill=True,
            input_ids=torch.arange(tokens) % 50, positions=positions, is_padding=torch.zeros(tokens, dtype=torch.bool),
            mamba_prefill_checkpoints=checkpoints and {1: checkpoints},
        )  # fmt: skip
        batch = InputBatch(**fields)
        aligned = torch.zeros(1, count, DRAFTS + 1, dtype=torch.long)

        def compute_aligned_state_indices(seq_lens, num_reqs):  # as the kernel: always into the one buffer
            for row in range(num_reqs):
                first = max((int(seq_lens[row]) - 1) // PAGE, 0)
                aligned[0, row] = pages[row, first : first + DRAFTS + 1]
            return aligned[:, :num_reqs]

        builders = [SimpleNamespace(mamba_aligned_state_indices=None) for _ in range(2)]
        groups = [[], [SimpleNamespace(get_metadata_builder=builders.__getitem__)]]
        model, state = Toy(), SimpleNamespace(
            num_speculative_tokens=DRAFTS, prefix_caching=True, _use_replayssm_trackers=False, recoverssm=None,
            num_accepted_tokens_gpu=torch.tensor([3, 1, 1]), _mamba_num_accepted_tokens_batch=torch.zeros(count, dtype=torch.long),
            _mamba_ctx=SimpleNamespace(mamba_group_ids=[1], aligned_state_indices=aligned, compute_aligned_state_indices=compute_aligned_state_indices),
        )  # fmt: skip
        state.prepare_attn = lambda *a, **k: hybrid.prepare_attn(state, *a, **k)
        inputs = {"input_ids": batch.input_ids, "positions": positions}
        if not halves:
            now._forward_context = SimpleNamespace(metadata=state.prepare_attn(batch, MODES.NONE, (pages,), slots[None], groups, None), slots=slots)
            return model(**inputs), model, None
        context = lambda slices, metadata, slots, padding: [SimpleNamespace(metadata=m, slots=s) for m, s in zip(metadata, slots)]  # noqa: E731
        run = SimpleNamespace(
            num_ubatches=2, dcp_size=1, dcp_rank=0, cp_interleave=1, model_state=state, attn_groups=groups, kv_cache_config=None,
            ubatch_query_start_loc=[torch.zeros(count + 1, dtype=torch.int32) for _ in range(2)],
            ubatch_seq_lens=[torch.zeros(count, dtype=torch.int32) for _ in range(2)], ubatch_dcp_local_seq_lens=[None, None],
            sm_control=nullcontext(), _make_forward_contexts=context, comm_stream=COMM, device=torch.device("cpu", 0),
            ready_barrier=threading.Barrier(3), parallel_config=SimpleNamespace(dbo_schedule="all-reduce-overlap"),
            vllm_config=SimpleNamespace(model_config=SimpleNamespace(dtype=torch.float64)),
        )  # fmt: skip
        plan = runner.prepare(run, batch, (pages,), slots[None], SimpleNamespace(cg_mode=MODES.NONE, uniform_token_count=None))
        with (
            mock.patch.dict(sys.modules, MODULES), mock.patch.object(torch, "Event", Event),
            mock.patch.object(torch.cuda, "set_stream", lambda new: setattr(stream, "now", new)),
            mock.patch.object(torch.accelerator, "set_device_index", lambda index: None),
        ):  # fmt: skip
            return runner.begin_capturable_run(run, model, inputs, plan)(), model, plan.slices

    def compare(self, rows, checkpoints=None):
        with mock.patch.dict(sys.modules, MODULES):
            whole, reference, _ = self.step(False, rows, checkpoints)
        halves, model, slices = self.step(True, rows, checkpoints)
        torch.testing.assert_close(halves, whole, rtol=0, atol=0)
        torch.testing.assert_close(model.states, reference.states, rtol=0, atol=0)
        torch.testing.assert_close(model.kv, reference.kv, rtol=0, atol=0)
        # Every all-reduce goes out on the comm stream, and hands over to the other half.
        self.assertEqual(model.reductions, [(half, COMM) for _ in range(2 * LAYERS) for half in (0, 1)])
        return slices

    def test_two_halves_give_what_the_whole_step_gives(self):
        slices = self.compare(self.ROWS)
        self.assertEqual([s.request_slice for s in slices], [slice(0, 3), slice(2, 3)])  # the long prompt is in both

    def test_a_cut_between_two_prompts_and_a_fresh_long_prompt(self):
        slices = self.compare(((4, 37, None), (26, 50, 90), (30, 0, 30)))
        self.assertEqual([s.request_slice for s in slices], [slice(0, 2), slice(2, 3)])
        self.compare(((40, 0, 90), (3, 0, 3)))

    def test_the_prefix_cache_gets_the_states_of_the_whole_step(self):
        """In either half, and for the prompt that is in both: before and after the cut, which is after its token 64."""
        untouched = Toy().states
        for checkpoints in ({2: (128, 63)}, {2: (64, 63)}, {1: (5, 62), 2: (192, 63)}):
            with self.subTest(checkpoints):
                self.compare(self.ROWS, checkpoints)
                self.assertTrue((self.step(True, self.ROWS, checkpoints)[1].states[:, 63] != untouched[:, 63]).all())


if __name__ == "__main__":
    unittest.main()
