"""Three Sparks and their memory: Wave 1 ran out of it. What vLLM takes for its buffers, and in a step with as much of a
prompt as it may have, comes from vLLM's own runner and model at their real width, with shapes instead of numbers. What
nothing here can show, from CUDA to Python, is what Wave 1 measured on the Sparks."""

import copy
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "third_party/sparknet")]
from ml5_spark import launch  # noqa: E402

# As the launcher starts it, but with the trunk in BF16: only the image has the kernels for MXFP8.
# Keep the historical quantizer workspace estimate as a conservative upper bound.
MXFP8 = {f"VLLM_ML5_{key}": "mxfp8" for key in ("TRUNK", "GDP", "LATENT")}
os.environ.update({name: value for name, value in launch.ENVIRONMENT.items() if name.startswith("VLLM_ML5_") and name not in MXFP8})

import runner  # first
import spark
import torch
from ledger import Ledger
from torch._subclasses import FakeTensorMode
from vllm.config import set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.models.mistral.mistral_large5.nvidia import prefetch
from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity

# One layer of each kind: the others would use the same memory after them.
ONE_OF_EACH = copy.deepcopy(spark.PARAMS) | {"n_layers": 6, "hybrid_layer_pattern": "M-*EME"}
ONE_OF_EACH["dsa"] |= {"sharing": "off,off,full,off,off,off"}
ONE_OF_EACH["vision_encoder"] |= {"num_hidden_layers": 2}


# MiB that b12x's kernel for the experts works in, by the number of Sparks and the tokens of a step: what its own
# `plan_tp_moe_arena_layout` answers for a GB10 and the experts that are in memory.
B12X = {(3, 16384): 576, (4, 16384): 431, (3, 8192): 366, (2, 16384): 760, (1, 16384): 1307}
GEMM = spark.SITE / "flashinfer/experimental/b12x/gemm"
b12x = runner.patched.pieces(GEMM / "blockscaled/_preparation.py", "_mxfp8_bases_nbytes")
TILES = re.findall(r"^(MXFP8_SCALE_\w+) = (\d+)", (GEMM / "_shared/wo_mxfp8.py").read_text(), re.M)
sys.modules["b12x.gemm._shared.wo_mxfp8"] = SimpleNamespace(**{name: int(value) for name, value in TILES})  # where it looks for them
ATTENTION = json.loads(launch.SERVE[launch.SERVE.index("--attention-config") + 1])
DOCUMENT = (ROOT / "ARCHITECTURE.md").read_text()


def used(tp: int, tokens: int, context: int, users: int, **settings) -> float:
    """GiB beside weights and KV cache."""
    settings |= {"max_num_batched_tokens": tokens, "max_model_len": context, "max_num_seqs": users}
    cache = (9 if context > 1 << 18 else 3) << 30
    with Ledger() as buffers:
        engine = runner.Engine(tp, overlap=tp > 1, params=ONE_OF_EACH, kv_cache_memory_bytes=cache, **settings)
    parallel_state._TP.all_reduce = lambda x: x  # in place, as on the Sparks
    model, steps, shapes = engine.runner.model, [], FakeTensorMode(allow_non_fake_inputs=True)
    weights = sum(weight.nbytes for weight in {*model.parameters(), *engine.runner.speculator.model.parameters()})
    for module in model.modules():
        for name, weight in module._parameters.items():
            if weight is not None:
                with shapes:
                    weight = torch.empty(weight.shape, dtype=weight.dtype, device="cpu")
                module._parameters[name] = torch.nn.Parameter(weight, requires_grad=False)

    def forward(self, *args, **inputs):
        with torch.no_grad(), shapes, Ledger() as step:
            hidden = model_forward(self, *args, **inputs)
        steps.append(step.most)
        return torch.zeros(hidden.shape)

    model_forward = type(model).forward
    engine.add("long", [i % 1000 for i in range(tokens)])
    norm = mock.patch.object(RMSNorm, "forward", lambda self, x: torch.empty_like(x))  # fused, on the Sparks
    with engine.here(), norm, mock.patch.object(type(model), "forward", forward):
        engine.runner.execute_model(engine.scheduler.schedule())
    return (buffers.now - weights - cache + steps[0]) / 2**30 + B12X[tp, tokens] / 1024


def quantized(tp: int, *tokens: int) -> float:
    """GiB that b12x keeps for the inputs of the trunk's MXFP8 layers: a buffer for each shape of layer, and each power of
    two that steps of so many tokens reach."""
    with mock.patch.dict(os.environ, MXFP8), tempfile.TemporaryDirectory() as directory:
        config = spark.engine_config(spark.PARAMS, tp, Path(directory))
        models = [spark.build(config, spark.Group(tp), 0, device="meta", draft=draft) for draft in (False, True)]
    weights = [module._parameters.get("weight") for model in models for module in model.modules()]
    shapes = {weight.shape for weight in weights if weight is not None and weight.dtype == torch.float8_e4m3fn}
    rows = {1 << (n - 1).bit_length() for n in tokens}
    return sum(b12x._mxfp8_bases_nbytes(SimpleNamespace(num_tokens=m, padded_in_features=k)) for _, k in shapes for m in rows) / 2**30


class Memory(unittest.TestCase):
    def test_the_plan_covers_what_vllm_takes(self):
        """Wave 1 on three Sparks: of the 116.5 GiB that each has available, 83.97 of weights and 6 of KV cache left 10028 MiB,
        while it captured its graphs, of up to 64 tokens. The same sum is right for its four Sparks: 58.6 of weights and 16 of
        KV cache left 23.8 to 25.2 GiB, after prompts of every length."""
        measured = 116.5 - 83.97 - 6 - 10028 / 1024
        with mock.patch.object(prefetch, "OVERLAP_SHORTCUT", False):  # which is new
            elsewhere = measured - used(3, 16384, 262144, 8) - quantized(3, *range(1, 65), 16384)
            four = elsewhere + used(4, 16384, 1048576, 16) + quantized(4, *range(1, 16385))
        self.assertTrue(23.8 <= 116.5 - 58.6 - 16 - four <= 25.2, four)
        needed = {}
        for tp in launch.ENGINE_GIB:
            here = used(tp, launch.CHUNK[tp], launch.CONTEXT[tp], launch.USERS[tp], attention_config=ATTENTION)
            needed[tp] = elsewhere + here + quantized(tp, *range(1, launch.CHUNK[tp] + 1))
            if tp in (3, 4):
                # BF12 companions and peak temporary Strands workspace. Count no savings.
                needed[tp] += 0.4 + {4: 0.5, 3: 0.25}[tp]
        for tp, gib in needed.items():
            print(f"{tp} Sparks: {gib:.1f} GiB beside weights and KV cache, where Wave 1 took {measured:.1f} on three")
            with self.subTest(tp):
                self.assertTrue(launch.ENGINE_GIB[tp] - 1.1 < gib <= launch.ENGINE_GIB[tp], gib)
        row = " | ".join(["| In use beside them, as computed", *(f"{gib:.1f}" for gib in needed.values())])
        self.assertIn(f"{row} |\n", DOCUMENT)

    def test_what_the_cache_holds(self):
        """By vLLM's own planner, with every layer of the real model and its drafter: at once four of the benchmark's long
        prompts with their answers, on one Spark one."""
        rows = {"Key/value cache, tokens": [], "Tokens in a block of the cache": [], "Prompts of 97K tokens in the cache at once": []}
        for tp in launch.KV_GIB:
            settings = {"max_model_len": launch.CONTEXT[tp], "max_num_seqs": launch.USERS[tp], "max_num_batched_tokens": launch.CHUNK[tp]}
            settings |= {"kv_cache_memory_bytes": launch.KV_GIB[tp] << 30, "attention_config": ATTENTION}
            with tempfile.TemporaryDirectory() as directory:
                config = spark.engine_config(spark.PARAMS, tp, Path(directory), enable_prefix_caching=True, **settings)
            with set_current_vllm_config(config):
                models = [spark.build(config, spark.Group(tp), 0, device="meta", draft=draft) for draft in (False, True)]
                config.compilation_config.static_forward_context = {**models[0].layers_by_name, **models[1].layers_by_name}
                cache, _ = runner.plan_cache(config)

                def prompts(length):
                    config.model_config.max_model_len = length + 512  # noqa: B023
                    return int(get_kv_cache_capacity(config, cache)[1])  # noqa: B023

                size, _ = get_kv_cache_capacity(config, cache)  # what vLLM's log says
                held = prompts(96_700)
                with self.subTest(tp):
                    if tp in (3, 4):
                        block = config.cache_config.block_size
                        self.assertGreaterEqual(launch.CHUNK[tp] // block * block, launch.DBO_THRESHOLD[tp])
                    self.assertGreaterEqual(held, 4 if tp > 1 else 1)
                    self.assertGreaterEqual(prompts(100_000), 4 if tp > 2 else 1)  # what the brief asks of three Sparks
                    if tp == 4:
                        # Even reserving draft layers, the BF16 control must still fit a full 1M.
                        ref = launch.memory_plan(tp, SimpleNamespace(reference=True, kv_gib=None))
                        config.model_config.max_model_len = launch.CONTEXT[tp]
                        config.cache_config.kv_cache_memory_bytes = ref["KV cache"] << 30
                        control, _ = runner.plan_cache(config)
                        self.assertGreaterEqual(get_kv_cache_capacity(config, control)[1], 1)
            for cells, cell in zip(rows.values(), (f"{size / 1e6:.2f}M", f"{config.cache_config.block_size:,}", f"{held}"), strict=True):
                cells.append(cell)
        for name, cells in rows.items():
            self.assertIn(f"| {' | '.join([name, *cells])} |\n", DOCUMENT)


if __name__ == "__main__":
    unittest.main()
