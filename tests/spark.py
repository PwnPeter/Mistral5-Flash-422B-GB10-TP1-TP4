"""The real patched vLLM on a machine without a GPU, made to believe that it runs on a DGX Spark.

Its configuration, model and loader code is vLLM's own. Only what needs the hardware is stood in for: the platform
queries, the compiled extensions, and the CUDA kernels, which each test replaces by reference code where it runs them.
Import this before anything of vLLM, with the settings that vLLM reads at import in the environment.
"""

import copy
import json
import os
import sys
import tempfile
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import patched

SITE = patched.site_packages()
sys.path[:0] = [str(SITE), str(patched.ROOT)]
os.environ.update(HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", VLLM_LOGGING_LEVEL="ERROR", TORCHDYNAMO_DISABLE="1")
_tmp = tempfile.TemporaryDirectory()  # nothing outlives the test
os.environ.update(VLLM_CACHE_ROOT=f"{_tmp.name}/cache", VLLM_CONFIG_ROOT=f"{_tmp.name}/config")

import torch  # noqa: E402
from torch.overrides import TorchFunctionMode  # noqa: E402

for extension in ("_C_stable_libtorch", "_C", "vllm_flash_attn._vllm_fa2_C", "vllm_flash_attn._vllm_fa3_C"):
    sys.modules[f"vllm.{extension}"] = ModuleType(extension)
_ops = torch.library.Library("_C", "DEF")  # what vLLM asks the extensions while it is imported or builds a model
for _name in ("cutlass_scaled_mm_supports_block_fp8", "cutlass_scaled_mm_supports_fp8"):
    _ops.define(f"{_name}(int capability) -> bool")
    _ops.impl(_name, lambda capability: True, "CompositeExplicitAutograd")
_ops.define("silu_and_mul(Tensor! out, Tensor input) -> ()")

import vllm.platforms as platforms  # noqa: E402
from vllm.platforms.cuda import NonNvmlCudaPlatform  # noqa: E402
from vllm.platforms.interface import DeviceCapability  # noqa: E402


class Spark(NonNvmlCudaPlatform):
    get_device_capability = classmethod(lambda cls, device_id=0: DeviceCapability(12, 1))
    get_device_name = classmethod(lambda cls, device_id=0: "NVIDIA GB10")
    get_device_total_memory = classmethod(lambda cls, device_id=0: 120 << 30)
    device_count = classmethod(lambda cls: 1)
    check_if_supports_dtype = classmethod(lambda cls, dtype: None)
    is_integrated_gpu = classmethod(lambda cls, device_id=0: True)
    num_compute_units = classmethod(lambda cls, device_id=0: 48)
    is_pin_memory_available = classmethod(lambda cls: False)


platforms.current_platform = platforms._current_platform = Spark()
torch.cuda.current_device = torch.accelerator.current_device_index = lambda: 0
# CPU-only Linux wheels have no CUDA or MPS allocator behind this API.
torch.accelerator.empty_cache = lambda: None
torch.cuda.get_device_properties = lambda device=None: SimpleNamespace(is_integrated=True)
torch.cuda.is_current_stream_capturing = lambda: False

import vllm.utils.b12x as b12x  # noqa: E402

b12x._HAS_B12X = True
b12x._B12X_SUBMODULES["b12x.moe.fused_moe"] = SimpleNamespace(is_supported=lambda: True)

import vllm.model_executor.layers.sparse_attn_indexer as sparse_attn_indexer  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.engine.arg_utils import EngineArgs  # noqa: E402
from vllm.model_executor.models import registry  # noqa: E402
from vllm.model_executor.model_loader.utils import initialize_model  # noqa: E402
from vllm.utils.torch_utils import set_default_torch_dtype  # noqa: E402
from vllm.v1.worker.workspace import init_workspace_manager  # noqa: E402

sparse_attn_indexer.has_deep_gemm = lambda: True
registry._run_in_subprocess = lambda inspect: inspect()  # a process of its own would not have these stand-ins

PARAMS = json.loads((Path(__file__).parent / "fixtures/params.json").read_text())


class Group:
    """A process group whose ranks are threads of this process; `Group.here.rank` is the thread's own."""

    here = threading.local()
    device_communicator = None

    def __init__(self, size: int):
        self.world_size, self.ranks, self.device = size, list(range(size)), torch.device("cpu")
        self.device_group = self.cpu_group = None
        self.barrier, self.sent, self.collectives = threading.Barrier(size, timeout=60), [None] * size, []

    rank = rank_in_group = property(lambda self: getattr(self.here, "rank", 0) if self.world_size > 1 else 0)
    is_first_rank = property(lambda self: self.rank == 0)
    is_last_rank = property(lambda self: self.rank == self.world_size - 1)

    def exchange(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Every rank's tensor."""
        self.sent[self.rank] = x
        if self.barrier.wait() == 0:
            self.collectives.append(tuple(x.shape))
        everyone = list(self.sent)
        self.barrier.wait()
        return everyone

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack(self.exchange(x)).sum(0)

    def reduce_scatter(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        assert x.shape[dim] % self.world_size == 0
        return self.all_reduce(x).chunk(self.world_size, dim)[self.rank]

    def all_gather(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return torch.cat(self.exchange(x), dim)

    def gather(self, x: torch.Tensor, dst: int = 0, dim: int = -1) -> torch.Tensor | None:
        everyone = self.exchange(x)
        return torch.cat(everyone, dim) if self.rank == dst else None

    def run(self, *work) -> list:
        """What each rank's function returns, each run in its own thread."""
        results, errors = [None] * self.world_size, []

        def rank_main(rank: int) -> None:
            self.here.rank = rank
            try:
                with torch.no_grad():
                    results[rank] = work[rank]()
            except BaseException as error:  # noqa: BLE001
                errors.append(error)
                self.barrier.abort()  # do not leave the others waiting

        threads = [threading.Thread(target=rank_main, args=(rank,)) for rank in range(self.world_size)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for error in errors:
            if not isinstance(error, threading.BrokenBarrierError):
                raise error
        return results


class OnHost(TorchFunctionMode):
    """Allocations on the GPU go to `device` instead."""

    def __init__(self, device: str):
        super().__init__()
        self.device = device

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if "cuda" in str(kwargs.get("device")) or isinstance(kwargs.get("device"), int):
            kwargs["device"] = self.device
        return func(*args, **kwargs)


def engine_config(params: dict, tp_size: int, directory: Path, **settings):
    """vLLM's configuration for `launch.py`'s model settings, a checkpoint with these params and this many ranks."""
    (directory / "params.json").write_text(json.dumps(params))
    arguments = {
        "max_model_len": 65536,
        "max_num_seqs": 16,
        "max_num_batched_tokens": 16384,
        "speculative_config": {"method": "mtp", "num_speculative_tokens": 3},
    } | settings
    return EngineArgs(
        model=str(directory),
        tokenizer_mode="mistral",
        config_format="mistral",
        load_format="mistral",
        skip_tokenizer_init=True,
        tensor_parallel_size=tp_size,
        nnodes=tp_size,
        master_addr="127.0.0.1",
        distributed_executor_backend="mp",
        moe_backend="b12x",
        **arguments,
    ).create_engine_config()


def build(config, group: Group, rank: int, *, device: str, dtype: torch.dtype = torch.bfloat16, draft: bool = False):
    """One rank's target or draft model, as vLLM's loader initialises it."""
    alone = Group(1)
    parallel_state._TP = parallel_state._WORLD = group
    parallel_state._PP = parallel_state._DP = parallel_state._EP = parallel_state._DCP = parallel_state._PCP = alone
    group.here.rank = rank
    init_workspace_manager(torch.device(device))
    config = copy.copy(config)
    config.compilation_config = copy.copy(config.compilation_config)
    config.compilation_config.static_forward_context = {}
    config.model_config.dtype = dtype
    model_config = config.speculative_config.draft_model_config if draft else config.model_config
    model_config.dtype = dtype
    with set_default_torch_dtype(dtype), torch.device(device), OnHost(device):
        model = initialize_model(config, model_config=model_config)
    model.layers_by_name = config.compilation_config.static_forward_context
    return model


def checkpoint(params: dict) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Name, type and shape of every tensor in Mistral's checkpoint for these params."""
    p, moe, dsa, gdp, dim = params, params["moe"], params["dsa"], params["gdp"], params["dim"]
    heads, latent = p["n_heads"] * p["head_dim"], moe["expert_latent_dim"]
    kv, hidden, n_experts = p["n_kv_heads"] * p["head_dim"], moe["expert_hidden_dim"], moe["num_experts"]
    q_gdp, v_gdp, updates = gdp["n_qk_heads"] * gdp["qk_head_dim"], gdp["n_v_heads"] * gdp["v_head_dim"], gdp["num_householder"]
    streams = params["residual"]["wide_residual"]["num_residuals"]
    tensors: dict[str, tuple[str, tuple[int, ...]]] = {}

    def add(prefix: str, dtype: str = "BF16", **shapes: tuple[int, ...]) -> None:
        for name, shape in shapes.items():
            tensors[prefix + name.replace("__", ".")] = dtype, shape

    def connection(at: str, name: str) -> None:
        add(f"{at}{name}_connection.", reader__read_logit=(streams,), writer__write_logit=(streams,))
        add(f"{at}{name}_connection.", writer__discount__retention_logit=(streams,))

    def sparse_attention(at: str) -> None:
        add(f"{at}attention.", wq__weight=(heads, dim), wk__weight=(kv, dim), wv__weight=(kv, dim), wo__weight=(dim, heads))
        add(f"{at}attention.indexer.", wq_b__weight=(dsa["n_heads"] * dsa["head_dim"], dim), wk__weight=(dsa["head_dim"], dim))
        add(f"{at}attention.indexer.", weights_proj__weight=(dsa["n_heads"], dim))
        add(f"{at}attention.indexer.", q_input_norm__weight=(dim,), q_input_norm__bias=(dim,))
        add(f"{at}attention.indexer.", k_norm__weight=(dsa["head_dim"],), k_norm__bias=(dsa["head_dim"],))

    def experts(at: str) -> None:
        for e in range(n_experts):
            add(f"{at}experts.{e}.", "U8", w1__weight=(hidden, latent // 2), w1__weight_scale=(hidden, latent // 32))
            add(f"{at}experts.{e}.", "U8", w2__weight=(latent, hidden // 2), w2__weight_scale=(latent, hidden // 32))
        add(at, gate__weight=(n_experts, dim), routed_expert_norm__weight=(latent,))
        add(at, routed_expert_down_proj__weight=(latent, dim), routed_expert_up_proj__weight=(dim, latent))
        add(at, "F32", router_biases=(n_experts,))
        add(f"{at}shared_experts.", w1__weight=(hidden, dim), w2__weight=(dim, hidden))

    for i, kind in enumerate(p["hybrid_layer_pattern"]):
        at = f"layers.{i - (kind == 'E')}."  # an MoE is under the number of the attention or GDP before it
        if kind in "M*":
            add(at, attention_norm__weight=(dim,))
            connection(at, "attention")
        else:
            add(at, ffn_norm__weight=(dim,))
            connection(at, "ffn")
        if kind == "M":
            add(f"{at}attention.", wq__weight=(q_gdp, dim), wk__weight=(updates * q_gdp, dim), wv__weight=(updates * v_gdp, dim))
            add(f"{at}attention.", wo_gate__weight=(v_gdp, dim), wo__weight=(dim, v_gdp), o_norm__weight=(v_gdp,))
            add(f"{at}attention.", w_decay__weight=(gdp["n_v_heads"], dim), w_beta__weight=(updates * gdp["n_v_heads"], dim))
            add(f"{at}attention.", decay__A_log=(gdp["n_v_heads"],), decay__dt_bias=(gdp["n_v_heads"],))
            for name, size in (("q", q_gdp), ("k", updates * q_gdp), ("v", updates * v_gdp)):
                add(f"{at}attention.{name}_conv1d.", weight=(size, gdp["conv_kernel_size"]))
        elif kind == "*":
            sparse_attention(at)
        elif kind == "-":
            add(f"{at}ffn.ffn.", w1__weight=(p["hidden_dim"], dim), w2__weight=(dim, p["hidden_dim"]))
        else:
            add(at, shortcut_moe_pre_norm__weight=(dim,), shortcut_moe_reader__read_logit=(streams,))
            experts(at)
    vocab = p["vocab_size"], dim
    add("", tok_embeddings__weight=vocab, output__weight=vocab, norm__weight=(dim,), wide_residual_readout__read_logit=(streams,))
    if p.get("mtp"):
        add("", mtp_linear__weight=(dim, 2 * dim), mtp_norm__weight=(dim,), mtp_norm_e__weight=(dim,), mtp_norm_h__weight=(dim,))
        add("mtp_layers.0.", attention_norm__weight=(dim,), ffn_norm__weight=(dim,))
        sparse_attention("mtp_layers.0.")
        experts("mtp_layers.0.")
    if vision := p.get("vision_encoder"):
        wide, inner, merge = vision["hidden_size"], vision["intermediate_size"], vision["spatial_merge_size"] ** 2
        patch = wide, vision["num_channels"], vision["patch_size"], vision["patch_size"]
        add("", pre_mm_projector_norm__weight=(wide,), patch_merger__merging_layer__weight=(wide, merge * wide))
        add("vision_language_adapter.", w_in__weight=(dim, wide), w_out__weight=(dim, dim))
        add("vision_encoder.", patch_conv__weight=patch, ln_pre__weight=(wide,))
        for i in range(vision["num_hidden_layers"]):
            at = f"vision_encoder.transformer.layers.{i}."
            add(f"{at}attention.", **{f"{name}__weight": (wide, wide) for name in ("wq", "wk", "wv", "wo")})
            add(f"{at}feed_forward.", w1__weight=(inner, wide), w2__weight=(wide, inner), w3__weight=(inner, wide))
            add(at, attention_norm__weight=(wide,), ffn_norm__weight=(wide,))
    return tensors
