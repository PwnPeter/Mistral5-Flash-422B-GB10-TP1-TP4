"""vLLM's own scheduler, KV cache planner and model runner on the fake Spark, with a small model of every kind of layer.

What a step is made of is real: which tokens it has, how it is cut, the metadata of every layer, the drafter's loop. The
kernels that compute with these numbers run from their own source, one program after the other; those of the model do
nothing. `launches` has the names of all. Import this before anything of vLLM."""

import copy
import ctypes
import itertools
import os
import sys
import tempfile
import threading
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

os.environ.update(VLLM_ML5_LATENT_UP_SHARD="1", VLLM_ML5_GDP_FUSED_DECODE="1", VLLM_ML5_GDP_B12X_PREFILL="1", VLLM_DBO_COMM_SMS="0")

import patched

sys.path[:0] = [str(patched.site_packages()), str(patched.ROOT), str(patched.ROOT / "third_party/sparknet")]

import torch  # noqa: E402

launches: list[str] = []
program = threading.local()


class Pointer:
    """Where a kernel reads and writes: elements of the memory that a tensor is in."""

    def __init__(self, memory: torch.Tensor, at=0):
        self.memory, self.at = memory, at

    def __add__(self, offset):
        return Pointer(self.memory, self.at + offset)

    def __sub__(self, offset):
        return self + -offset

    @classmethod
    def of(cls, x):
        """What a kernel gets for this argument."""
        return cls(torch.empty(0, dtype=x.dtype).set_(x.untyped_storage()), x.storage_offset()) if isinstance(x, torch.Tensor) else x

    @classmethod
    def cast(cls, address, dtype):
        return cls(torch.frombuffer((ctypes.c_char * (1 << 30)).from_address(int(address)), dtype=dtype))

    def reach(self, mask, *others) -> list[torch.Tensor]:
        at, mask, *others = torch.broadcast_tensors(*map(torch.as_tensor, (self.at, mask, *others)))
        assert (at[mask] >= 0).all(), "before the first element"  # where torch counts from the end
        return [at, mask, *others]

    def load(self, mask=True, other=0, **_):
        at, mask = self.reach(mask)
        return self.memory[at.where(mask, 0)].where(mask, torch.tensor(other, dtype=self.memory.dtype))

    def store(self, value, mask=True, **_):
        at, mask, value = self.reach(mask, value)
        self.memory[at[mask]] = value[mask].to(self.memory.dtype)


class Kernel:
    """A Triton kernel. It runs if it is in one of these modules, but for the sampler's noise."""

    RUN = ("vllm.v1.worker.gpu.", "vllm.v1.attention.ops.metadata", "vllm.v1.attention.backends.mla.")

    def __init__(self, func):
        self.func = func

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            launches.append(self.func.__name__)
            if self.func.__module__.startswith(self.RUN) and "gumbel" not in self.func.__name__:
                program.grid = grid if isinstance(grid, tuple) else (grid,)
                args, kwargs = [*map(Pointer.of, args)], {key: Pointer.of(x) for key, x in kwargs.items() if key != "num_warps"}
                for program.id in itertools.product(*map(range, program.grid)):
                    self.func(*args, **kwargs)

        return launch

    def __call__(self, *args, **kwargs):  # one of the functions that a kernel is made of
        return self.func(*args, **kwargs)


class Quiet:
    """A stream or an event: everything here happens in order anyway."""

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


torch.cuda.Stream = torch.cuda.Event = torch.Stream = torch.Event = Quiet
torch.Tensor.pin_memory = lambda self, *args, **kwargs: self

import vllm.triton_utils as triton_utils  # noqa: E402

triton_utils.triton.jit = lambda *args, **options: Kernel(args[0]) if args and callable(args[0]) else Kernel
triton_utils.triton.next_power_of_2 = lambda n: 1 << (int(n) - 1).bit_length()
tensors = lambda function: lambda *args: function(*map(torch.as_tensor, args))  # noqa: E731
for name, function in dict(
    program_id=lambda axis: program.id[axis], num_programs=lambda axis: program.grid[axis], range=range, load=Pointer.load, store=Pointer.store,
    cast=Pointer.cast, pointer_type=lambda dtype: dtype, multiple_of=lambda pointer, _: pointer, int32=torch.int32, int64=torch.int64,
    arange=torch.arange, sum=torch.sum, where=tensors(torch.where), minimum=tensors(torch.minimum), maximum=tensors(torch.maximum),
    full=lambda shape, value, dtype: torch.full(shape, value, dtype=dtype),
).items():  # fmt: skip
    setattr(triton_utils.tl, name, function)

import spark  # noqa: E402
import vllm._custom_ops as custom_ops  # noqa: E402
import vllm.utils.torch_utils as torch_utils  # noqa: E402
import vllm.v1.sample.ops.topk_topp_sampler as topk_topp  # noqa: E402
import vllm.v1.worker.gpu.sample.sampler as sampler  # noqa: E402
from vllm.config import set_current_vllm_config  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.model_executor.model_loader.utils import initialize_model  # noqa: E402
from vllm.models.mistral.mistral_large5.nvidia import gdp  # noqa: E402
from vllm.platforms import current_platform  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts, resolve_kv_cache_layout  # noqa: E402
from vllm.v1.core import kv_cache_planning, kv_cache_utils  # noqa: E402
from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
from vllm.v1.request import Request, RequestStatus  # noqa: E402
from vllm.v1.structured_output import StructuredOutputManager  # noqa: E402
from vllm.v1.worker.gpu.attn_utils import get_kv_cache_layer_configs  # noqa: E402
from vllm.v1.worker.gpu.model_runner import GPUModelRunner  # noqa: E402
from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext  # noqa: E402
from vllm.v1.worker.worker_base import get_current_attn_backends  # noqa: E402
from vllm.v1.worker.workspace import init_workspace_manager  # noqa: E402

_stream, _main = threading.local(), Quiet()
torch.cuda.current_stream = torch.accelerator.current_stream = lambda *_: getattr(_stream, "now", _main)
torch_utils.prev_set_stream = lambda new: setattr(_stream, "now", new)  # below vLLM's own `torch.cuda.set_stream`
torch.accelerator.set_stream = torch.cuda.set_stream
torch.accelerator.current_device_index = lambda: 0
torch.accelerator.set_device_index = lambda index: None
topk_topp.flashinfer_sampler_supported = sampler.flashinfer_sampler_supported = lambda: False
# The noise kernels are absent in the shim. All test requests use greedy sampling.
sampler.gumbel_sample = lambda logits, *args, **kwargs: logits.argmax(dim=-1)
type(current_platform).graph_pool_handle = classmethod(lambda cls: (0, 0))
type(current_platform).get_current_memory_usage = classmethod(lambda cls, device=None: 0)
spark.Group.device_communicator = None

def aligned_indices(ctx, lengths, num_reqs):
    """CPU equivalent of get_aligned_state_indices_multi_group_kernel, including dummy null blocks."""
    result = ctx.aligned_state_indices[:, :num_reqs]
    columns = ((lengths[:num_reqs].long() - 1) // ctx.block_size).clamp(min=0)
    indices = columns[:, None] + torch.arange(result.size(2))
    for group, address in enumerate(ctx.aligned_index_block_table_ptrs.tolist()):
        table = (ctypes.c_int32 * (num_reqs * ctx.block_table_stride_req)).from_address(address)
        rows = torch.frombuffer(table, dtype=torch.int32).view(num_reqs, ctx.block_table_stride_req)
        result[group].copy_(rows.gather(1, indices))
    return result


MambaSpecDecodeGPUContext.compute_aligned_state_indices = aligned_indices
custom_ops.vocab_parallel_embedding = lambda ids, weight, *_: torch.zeros(len(ids), weight.shape[1], dtype=weight.dtype)

SMALL = copy.deepcopy(spark.PARAMS) | {"dim": 64, "n_layers": 6, "hybrid_layer_pattern": "M-*EME"}
SMALL["dsa"] |= {"sharing": "off,off,full,off,off,off"}
SMALL["moe"] |= {"expert_latent_dim": 96}
SMALL["vision_encoder"] |= {"num_hidden_layers": 2, "hidden_size": 128}


class OnHost(spark.OnHost):
    """Also where the GPU is not named as `device=`."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        on_gpu = lambda x: isinstance(x, torch.device) and x.type == "cuda"  # noqa: E731
        return super().__torch_function__(func, types, tuple("cpu" if on_gpu(x) else x for x in args), kwargs)


def plan_cache(config):
    """The KV cache as the engine core plans it for its workers, of the layers that ``config`` knows: the scheduler's view
    and a worker's."""
    current_platform.update_block_size_for_backend(config)  # as a worker does: a block has room for whole GDP states
    layers = [get_kv_cache_layer_configs(config)]
    if (block := kv_cache_planning.resolve_mamba_block_size(config, layers)) is not None:
        config.cache_config.mamba_block_size = block
        layers = [get_kv_cache_layer_configs(config)]
    names = [layout.name for layout in get_supported_kv_cache_layouts(get_current_attn_backends(config))]
    resolve_kv_cache_layout(config, [names], [layer for rank in layers for layer in rank.values()])
    groups = kv_cache_planning.get_global_kv_cache_groups(config, layers)
    cache, (worker_cache,) = kv_cache_planning.plan_kv_cache(config, layers, [config.cache_config.kv_cache_memory_bytes], groups)
    config.cache_config.num_gpu_blocks = cache.num_blocks
    return cache, worker_cache


class Engine:
    """One rank's runner and its scheduler. `overlap` cuts long prefill steps in two."""

    def __init__(self, tp_size: int = 2, overlap: bool = True, params: dict = SMALL, **settings):
        settings = {"max_num_seqs": 4, "max_model_len": 16384, "kv_cache_memory_bytes": 1 << 28} | settings
        if overlap:
            settings |= {"enable_dbo": True, "dbo_schedule": "all-reduce-overlap", "dbo_prefill_token_threshold": 2048}
            settings |= {"dbo_decode_token_threshold": 1000000}
        with tempfile.TemporaryDirectory() as directory:
            self.config = config = spark.engine_config(
                params, tp_size, Path(directory), enable_prefix_caching=True, mm_encoder_attn_backend="TORCH_SDPA", **settings
            )
        group, alone = spark.Group(tp_size), spark.Group(1)
        group.exchange = lambda x: [x] + [torch.zeros_like(x)] * (tp_size - 1)  # the others have nothing to add
        parallel_state._TP = parallel_state._WORLD = group
        parallel_state._PP = parallel_state._DP = parallel_state._EP = parallel_state._DCP = parallel_state._PCP = alone
        init_workspace_manager(torch.device("cpu"))
        with self.here():
            self.runner = GPUModelRunner(config, torch.device("cuda", 0))

            def draft(speculator, target, names):
                self.head_for_drafter = target.get_language_model().lm_head.weight
                return _model(speculator.vllm_config, speculator.speculative_config.draft_model_config)

            with mock.patch.object(type(self.runner.speculator), "load_draft_model", draft):
                self.runner.load_model(model=_model(config, config.model_config))
            cache = self._plan_cache()
        kv_cache_utils.init_none_hash(sha256)
        with mock.patch.object(config.model_config, "multimodal_config", None):  # its processor needs a tokenizer
            blocks = {"block_size": self.block_size, "hash_block_size": self.hash_block_size}
            self.scheduler = Scheduler(config, cache, StructuredOutputManager(config), **blocks)

    def here(self) -> ExitStack:
        """Within the engine's configuration, with the GPU's memory on the host."""
        stack = ExitStack()
        stack.enter_context(set_current_vllm_config(self.config))
        stack.enter_context(OnHost("cpu"))
        return stack

    def _plan_cache(self):
        """Returns the scheduler's view of the KV cache."""
        config, runner = self.config, self.runner
        cache, worker_cache = plan_cache(config)
        config.cache_config.block_size = min(g.block_size for g in cache.kv_cache_groups if g.prefix_cacheable)
        sizes = kv_cache_utils.resolve_kv_cache_block_sizes(cache, config)
        self.block_size, self.hash_block_size = sizes
        aligned = kv_cache_utils.resolve_cache_hit_alignment_tokens(cache, config, *sizes)
        for part in (cache, worker_cache, config.cache_config):
            part.hash_block_size, part.cache_hit_alignment_tokens = self.hash_block_size, aligned
        runner.initialize_kv_cache(worker_cache)
        runner._init_kv_zero_meta()
        return cache

    def add(self, name: str, prompt: list[int], max_tokens: int = 8) -> None:
        params = SamplingParams(max_tokens=max_tokens, temperature=0.0)
        params.update_from_generation_config({}, 2)
        hasher = kv_cache_utils.get_request_block_hasher(self.hash_block_size, sha256)
        self.scheduler.add_request(Request(name, prompt, params, None, arrival_time=0, block_hasher=hasher))

    def clear(self) -> None:
        """No requests, and nothing in the prefix cache."""
        self.scheduler.finish_requests(list(self.scheduler.requests), RequestStatus.FINISHED_ABORTED)
        self.runner.execute_model_state = None
        assert self.scheduler.reset_prefix_cache()

    def step(self):
        """Schedules a step and runs it up to and past the model, whose output is zeros. Returns what the scheduler
        asked for, and the forward contexts and slices of the halves: None where the step ran whole."""
        plan, halves = self.scheduler.schedule(), None

        def run_halves(model, inputs, state):
            nonlocal halves
            halves = state
            return torch.zeros(sum(s.num_tokens for s in state.slices), SMALL["dim"])

        whole = lambda **inputs: torch.zeros(len(inputs["positions"]), SMALL["dim"])  # noqa: E731
        run_model = mock.patch.object(type(self.runner.model), "forward", lambda _, *args, **inputs: whole(**inputs))
        with self.here(), run_model, mock.patch.object(self.runner.ubatch_runner or mock.Mock(), "run", run_halves):
            self.runner.execute_model(plan)
        return plan, halves

    def draft(self) -> Counter:
        """Samples the step that just ran and drafts what may follow. Returns how often the drafter's methods ran."""
        speculator, calls = self.runner.speculator, Counter()

        def counted(name: str):
            method = getattr(type(speculator), name)
            return mock.patch.object(type(speculator), name, lambda *args, **kwargs: (calls.update([name]), method(*args, **kwargs))[1])

        run_model = lambda _, positions, **inputs: torch.zeros(len(positions), SMALL["dim"])  # noqa: E731
        with ExitStack() as stack:
            stack.enter_context(self.here())
            stack.enter_context(mock.patch.object(type(speculator.model), "forward", run_model))
            for name in ("_build_attn_metadata", "_update_draft_decode_metadata", "_decode"):
                stack.enter_context(counted(name))
            self.runner.sample_tokens(None)
        return calls


def _model(config, model_config):
    with torch.device("meta"), spark.OnHost("meta"):
        return initialize_model(config, model_config=model_config)


def mixers(engine: Engine) -> list[str]:
    """The names of the layers with a recurrent state."""
    layers = engine.config.compilation_config.static_forward_context
    return [name for name, layer in layers.items() if isinstance(layer, gdp.MistralGDPAttention)]
