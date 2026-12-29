"""One, two, three and four Sparks compute the same numbers, bit for bit, as the dense model written out in this file.

vLLM's own model, weight loader, sharding and communication calls run here on the CPU, with a thread for each Spark. Every
count that the Sparks have to share is real: 32 attention and 40 GDP heads, 22,528 and 7,168 neurons, 512 experts, 262,144
tokens. Only the hidden width is small. This file's reference code stands in for the CUDA kernels. It works in float64 and
puts its results on a grid so coarse that no later sum has to round, so any difference is a wrong number and not noise.
"""

import contextlib
import copy
import functools
import json
import math
import os
import tempfile
import threading
import unittest
import zlib
from pathlib import Path
from unittest import mock

os.environ.update(VLLM_ML5_LATENT_UP_SHARD="1", VLLM_ML5_GDP_FUSED_DECODE="1", VLLM_ML5_GDP_B12X_PREFILL="1")

import spark
import torch
import vllm.forward_context as forward_context
from torch.nn.functional import softplus
from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe.b12x import B12xExperts
from vllm.model_executor.layers.fused_moe.runner import moe_runner
from vllm.model_executor.layers.layernorm import RMSNorm, RMSNormGated
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter, MambaPrefillCheckpointMetadata
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.models.mistral.mistral_large5.nvidia import gdp, indexer, model, prefetch
from vllm.models.mistral.mistral_large5.quant_config import MistralLarge5QuantConfig
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.utils import torch_utils
from vllm.v1.attention.ops import vit_attn_wrappers

from ml5_spark import sm121

PATTERN = "M-*EME"  # each kind of sublayer, and both kinds of attention before an MoE
SMALL = copy.deepcopy(spark.PARAMS) | {"dim": 64, "n_layers": len(PATTERN), "hybrid_layer_pattern": PATTERN}
SMALL["dsa"] |= {"topk": 8, "sharing": "off,off,full,off,off,off"}
SMALL["mtp"]["dsa"]["topk"] = 8
SMALL["moe"] |= json.loads(os.environ.get("ML5_TEST_MOE", '{"expert_latent_dim": 96}'))  # test_paged.py has other needs
SMALL["unemb_logits_in_fp32"] = False
SMALL["vision_encoder"] |= {"num_hidden_layers": 2, "hidden_size": 128}
CHECKPOINT = spark.checkpoint(SMALL)
CLAMP, EPS, UPDATES = SMALL["squared_relu_tanh_clamp_scale"], SMALL["norm_eps"], SMALL["gdp"]["num_householder"]

# Two requests' tokens, with those at both ends of every Spark's share of the vocabulary.
EDGES = [i * 262144 // n + d for n in (1, 2, 4) for i in range(1, n) for d in (-1, 0)] + [87423, 87424, 174847, 174848, 262143, 0]
TEXTS = [(EDGES + [i * 99991 % 262144 for i in range(1, 17)])[request::2] for request in range(2)]
PROMPTS = (5, 4)
# Speculative windows of four tokens: for each request the position it starts at and how many of its tokens are right.
WINDOWS = [((5, 2), (4, 1)), ((7, 4), (5, 3)), ((11, 4), (8, 4))]
IMAGES = [torch.linspace(-2, 2, 3 * h * w, dtype=torch.float64).sin().view(3, h, w) for h, w in ((56, 84), (28, 140))]


# The checkpoint: small integers over powers of two.

_random = torch.Generator().manual_seed(5)
CODES = torch.randint(0, 256, (1 << 23,), dtype=torch.uint8, generator=_random)
SCALES = {name: torch.randint(low, low + 3, (1 << 22,), dtype=torch.uint8, generator=_random) for name, low in (("w1", 121), ("w2", 118))}


def tensor(name: str) -> torch.Tensor:
    dtype, shape = CHECKPOINT[name]
    seed = zlib.crc32(name.encode())
    if dtype == "U8":  # an expert's: a window of its own over random bytes
        pool = CODES if name.endswith("weight") else SCALES[name.split(".")[-2]]
        start = seed % (len(pool) - math.prod(shape))
        return pool[start : start + math.prod(shape)].view(shape)
    integers = torch.randint(-7, 8, shape, generator=torch.Generator().manual_seed(seed))
    if len(shape) > 1:
        values = integers * 2.0 ** -round(math.log2(4.3 * math.sqrt(shape[-1])))
    elif "norm" in name and name.endswith("weight"):
        values = 1 + integers / 16
    else:
        values = integers / 8 - 2 * name.endswith("A_log")
    return values.to({"BF16": torch.bfloat16, "F32": torch.float32}[dtype])


# The kernels, one reference for the sharded and the dense model.


def on_grid(x: torch.Tensor) -> torch.Tensor:
    return torch.round(x * 64) / 64


def rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return on_grid(x * weight / (x.square().mean(-1, keepdim=True) + EPS).sqrt())


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(-1, keepdim=True)
    return on_grid(x * weight / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt() + bias)


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def gated_norm(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The norm of each head's 64 gated values."""
    return rms_norm((x * silu(gate)).unflatten(-1, (-1, 64)), weight.view(-1, 64)).flatten(-2)


def clamped_relu2(x: torch.Tensor) -> torch.Tensor:
    return on_grid((CLAMP * torch.tanh(x / CLAMP)).relu().square())


def convolve(history: torch.Tensor, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Each channel's causal convolution over the [tokens, channels] of `x`, which follow the three of `history`."""
    inputs = torch.cat((history.double(), x))
    return on_grid(silu(sum(weight[:, i] * inputs[i : i + len(x)] for i in range(4))))


def delta_rule(state, q, k, v, decay, beta, a_log, dt_bias):
    """One request's gated delta products: the [tokens, heads, 64] outputs, and the state after each token."""

    def unit(x):
        return x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()

    q, k, strength = unit(q) / math.sqrt(q.shape[-1]), unit(k), beta.sigmoid()
    log_decay = (-a_log.double().exp() * softplus(decay + dt_bias)).clamp_min(SMALL["gdp"]["decay"]["lower_bound"])
    outputs, states = [], []
    for t in range(len(q)):
        state = state.double() * log_decay[t].exp()[:, None, None]
        for j in range(UPDATES):
            error = v[t, :, j] - (state * k[t, :, j, None]).sum(-1)
            state = state + (strength[t, :, j, None] * error)[..., None] * k[t, :, j, None]
        state = state.float()
        outputs.append((state.double() * q[t, :, None]).sum(-1))
        states.append(state)
    return on_grid(torch.stack(outputs)), states


def best_rows(q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """The rows of `k` that one token attends to: those its eight index heads score highest."""
    return ((q @ k.T).relu() * weights[:, None]).sum(0).topk(min(SMALL["dsa"]["topk"], len(k))).indices


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return on_grid(torch.softmax(q @ k.T / 16, -1) @ v)


MXFP4 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
MXFP4 = torch.cat((MXFP4, -MXFP4))


def dequantized(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    values = MXFP4[torch.stack((codes & 15, codes >> 4), -1).flatten(-2).long()]
    return values * torch.exp2(scales.double() - 127).repeat_interleave(32, -1)


def experts(x, routing, ids, weights_of) -> torch.Tensor:
    """The weighted sum of each token's experts, whose `weights_of` give the w1 and w2 of one."""
    out = torch.zeros_like(x)
    for expert in ids[ids >= 0].unique().tolist():
        rows, places = (ids == expert).nonzero(as_tuple=True)
        w1, w2 = weights_of(expert)
        out[rows] += clamped_relu2(x[rows] @ w1.T) @ w2.T * (torch.round(routing[rows, places, None] * 256) / 256).double()
    return out


# The dense model, straight from the checkpoint's names: no shards, no padding, no vLLM.


class Dense:
    def __init__(self):
        self.tensors: dict[str, torch.Tensor] = {}

    def __call__(self, name: str) -> torch.Tensor:
        if name not in self.tensors:
            self.tensors[name] = tensor(name).double()
        return self.tensors[name]

    def linear(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return x @ self(f"{name}.weight").T

    def gdp(self, at: str, x: torch.Tensor) -> torch.Tensor:
        def per_head(name: str, *shape: int) -> torch.Tensor:
            inputs = self.linear(f"{at}w{name}", x)
            nothing = torch.zeros(3, inputs.shape[1])
            return convolve(nothing, inputs, self(f"{at}{name}_conv1d.weight")).view(len(x), 40, *shape)

        q, k, v = per_head("q", 128), per_head("k", UPDATES, 128), per_head("v", UPDATES, 64)
        decay, beta = self.linear(f"{at}w_decay", x), self.linear(f"{at}w_beta", x).view(len(x), 40, UPDATES)
        rates = self(f"{at}decay.A_log"), self(f"{at}decay.dt_bias")
        out, _ = delta_rule(torch.zeros(40, 64, 128), q, k, v, decay, beta, *rates)
        gated = gated_norm(out.flatten(1), self.linear(f"{at}wo_gate", x), self(f"{at}o_norm.weight"))
        return self.linear(f"{at}wo", gated)

    def sparse_attention(self, at: str, x: torch.Tensor) -> torch.Tensor:
        index = f"{at}indexer."
        q_index = self.linear(f"{index}wq_b", layer_norm(x, self(f"{index}q_input_norm.weight"), self(f"{index}q_input_norm.bias")))
        k_index = layer_norm(self.linear(f"{index}wk", x), self(f"{index}k_norm.weight"), self(f"{index}k_norm.bias"))
        weights = self.linear(f"{index}weights_proj", x)
        q, k, v = self.linear(f"{at}wq", x).view(len(x), 32, 256), self.linear(f"{at}wk", x), self.linear(f"{at}wv", x)
        out = []
        for t in range(len(x)):
            rows = best_rows(q_index[t].view(8, 128), k_index[: t + 1], weights[t])
            out.append(attend(q[t], k[rows], v[rows]).flatten())
        return self.linear(f"{at}wo", torch.stack(out))

    def feed_forward(self, at: str, x: torch.Tensor) -> torch.Tensor:
        return self.linear(f"{at}w2", clamped_relu2(self.linear(f"{at}w1", x)))

    def moe(self, at: str, x: torch.Tensor, shortcut: torch.Tensor) -> torch.Tensor:
        logits = self.linear(f"{at}gate", shortcut).float()
        ids = (logits + self(f"{at}router_biases").float()).topk(10).indices
        scores = torch.sigmoid(logits).gather(1, ids)
        routing = scores / scores.sum(-1, keepdim=True) * SMALL["moe"]["routed_scale"]

        def weights_of(expert: int) -> list[torch.Tensor]:
            names = [f"{at}experts.{expert}.{w}.weight" for w in ("w1", "w2")]
            return [dequantized(tensor(name), tensor(f"{name}_scale")) for name in names]

        routed = experts(self.linear(f"{at}routed_expert_down_proj", shortcut), routing, ids, weights_of)
        routed = self.linear(f"{at}routed_expert_up_proj", rms_norm(routed, self(f"{at}routed_expert_norm.weight")))
        return routed + self.feed_forward(f"{at}shared_experts.", x)

    def hidden(self, tokens: list[int]) -> torch.Tensor:
        """The trunk's output for each of one request's tokens."""
        streams = self("tok_embeddings.weight")[tokens].unsqueeze(1).expand(-1, 3, -1)

        def read(reader: str, norm: str) -> torch.Tensor:
            mix = torch.sigmoid(self(f"{reader}.read_logit").float()).double()
            return rms_norm(torch.matmul(mix, streams), self(f"{norm}.weight"))

        for i, kind in enumerate(PATTERN):
            at, part = f"layers.{i - (kind == 'E')}.", "attention" if kind in "M*" else "ffn"  # an MoE has the attention's number
            x = read(f"{at}{part}_connection.reader", f"{at}{part}_norm")
            if part == "attention":
                if PATTERN[i + 1] == "E":  # an MoE's routed experts skip the attention before it
                    shortcut = read(f"{at}shortcut_moe_reader", f"{at}shortcut_moe_pre_norm")
                update = (self.gdp if kind == "M" else self.sparse_attention)(f"{at}attention.", x)
            else:
                update = self.moe(at, x, shortcut) if kind == "E" else self.feed_forward(f"{at}ffn.ffn.", x)
            write = 2 * torch.sigmoid(self(f"{at}{part}_connection.writer.write_logit").float())
            forget = torch.sigmoid(-self(f"{at}{part}_connection.writer.discount.retention_logit").float())
            keep = 1 - SMALL["residual"]["wide_residual"]["retention"]["max_forget"] * forget
            streams = streams * keep.double()[:, None] + update[:, None] * write.double()[:, None]
        return read("wide_residual_readout", "norm")

    def drafted(self, tokens: list[int], hidden: torch.Tensor) -> torch.Tensor:
        """The draft model's output for each token, given the trunk's for the one before it."""
        embedded = rms_norm(self("tok_embeddings.weight")[tokens], self("mtp_norm_e.weight"))
        hidden = rms_norm(hidden, self("mtp_norm_h.weight"))
        start, at = self.linear("mtp_linear", torch.cat((embedded, hidden), -1)), "mtp_layers.0."
        x = start + self.sparse_attention(f"{at}attention.", rms_norm(start, self(f"{at}attention_norm.weight")))
        normed = rms_norm(x, self(f"{at}ffn_norm.weight"))
        return rms_norm(x + self.moe(at, normed, normed), self("mtp_norm.weight"))

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.linear("output", hidden)


# The same kernels behind vLLM's calls. `here` holds what belongs to one Spark's thread.

here = threading.local()


class Context:
    """vLLM's forward context is one per process; here each thread has its own."""

    def __getattr__(self, name):
        return getattr(here.context, name)

    def __setattr__(self, name, value):
        setattr(here.context, name, value)


def _silu_and_mul(out, x):
    gate, up = x.chunk(2, -1)
    out.copy_(silu(gate) * up)


forward_context._forward_context = Context()
_on_cpu = torch.library.Library("vllm", "IMPL")
_on_cpu.impl("mistral_large5_gdp_attention", gdp.mistral_large5_gdp_attention, "CPU")
_on_cpu.impl("mistral_large5_clamped_relu2", lambda x, clamp: clamped_relu2(x), "CPU")
_on_cpu.impl("moe_forward", moe_runner._moe_forward, "CPU")
_on_cpu.impl("torch_sdpa_wrapper", vit_attn_wrappers.torch_sdpa_wrapper, "CPU")
_extension_on_cpu = torch.library.Library("_C", "IMPL")
_extension_on_cpu.impl("silu_and_mul", _silu_and_mul, "CPU")


def seen(module, name: str, new: torch.Tensor) -> list[torch.Tensor]:
    """Each request's rows of a cache that `module` keeps, after storing those of this step."""
    cache = module.__dict__.setdefault(f"test_{name}", [new.new_zeros(16, new.shape[-1]) for _ in TEXTS])
    for (request, position), row in zip(here.rows, new, strict=True):
        cache[request][position] = row
    return cache


def _rms_norm(self, x, residual=None):
    if residual is None:
        return rms_norm(x, self.weight)
    return rms_norm(x + residual, self.weight), x + residual


def _index(self, x):
    q, _ = self.wq_b(layer_norm(x, self.q_input_norm.weight, self.q_input_norm.bias))
    k, weights = self.wk_weights_proj(x)[0].split([self.head_dim, self.n_heads], -1)
    keys = seen(self, "k", layer_norm(k, self.k_norm.weight, self.k_norm.bias))
    self.topk_indices_buffer.fill_(-1)
    for row, (request, position) in enumerate(here.rows):
        best = best_rows(q[row].view(self.n_heads, self.head_dim), keys[request][: position + 1], weights[row])
        self.topk_indices_buffer[row, : len(best)] = best


def _sparse_attention(self, query, key, value):
    keys, values, out = seen(self, "k", key), seen(self, "v", value), []
    for row, (request, _) in enumerate(here.rows):
        best = self.topk_indices_buffer[row]
        best = best[best >= 0].long()
        out.append(attend(query[row].view(-1, 256), keys[request][best], values[request][best]).flatten())
    return torch.stack(out)


def _experts(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
    def weights_of(expert: int) -> list[torch.Tensor]:
        weights = [(getattr(layer, name)[expert], getattr(layer, f"{name}_scale")[expert]) for name in ("w13_weight", "w2_weight")]
        return [dequantized(*pair) for pair in weights]

    return experts(x, topk_weights, topk_ids, weights_of)


def _conv_prefill(x, weight, bias, *, conv_states, has_initial_state, cache_indices, query_start_loc, **_):
    out = []
    for slot, begun, start, end in zip(cache_indices, has_initial_state, query_start_loc, query_start_loc[1:]):
        rows = x[:, start:end].T
        history = conv_states[slot, :, :3].T if begun else torch.zeros(3, rows.shape[1])
        out.append(convolve(history, rows, weight))
        conv_states[slot, :, :3] = torch.cat((history, rows))[-3:].T
    return torch.cat(out).T


def _conv_decode(x, conv_state, weight, *_, conv_state_indices, num_accepted_tokens, query_start_loc, **__):
    out = []
    for slot, accepted, start, end in zip(conv_state_indices, num_accepted_tokens, query_start_loc, query_start_loc[1:]):
        history = conv_state[slot, :, accepted - 1 : accepted + 2].T.clone()
        out.append(convolve(history, x[start:end], weight))
        conv_state[slot] = torch.cat((history[1:], x[start:end])).T
    return torch.cat(out)


def _gdp_prefill(q, k, v, decay, beta, a_log, dt_bias, lower_bound, ssm_state, slots, begun, starts, output, exports, checkpoint):
    assert lower_bound == SMALL["gdp"]["decay"]["lower_bound"] and exports
    for row, (slot, begun_here, start, end) in enumerate(zip(slots, begun, starts, starts[1:])):
        rows = [x[start:end] for x in (q, k, v, decay, beta)]
        state = ssm_state[slot] if begun_here else torch.zeros(ssm_state.shape[1:])
        output[start:end], states = delta_rule(state, *rows, a_log, dt_bias)
        ssm_state[slot] = states[-1]
        if checkpoint and (offset := checkpoint.offsets[row]):
            ssm_state[checkpoint.state_indices[row]] = states[offset - 1]


def _export_window(self, checkpoint, *, raw_qkv, conv_state, cu_seqlens):
    for start, offset, slot in zip(cu_seqlens, checkpoint.offsets, checkpoint.state_indices):
        if offset:
            conv_state[slot, :, :3] = raw_qkv[start + offset - 3 : start + offset].T


def _gdp_decode(*, q, k, v, ssm_state, state_indices, query_start_loc, num_accepted_tokens, decay, beta_logits, a_log, dt_bias, out, **_):
    for slots, accepted, start, end in zip(state_indices, num_accepted_tokens, query_start_loc, query_start_loc[1:]):
        rows = [x[start:end] for x in (q, k, v, decay, beta_logits)]
        out[start:end], states = delta_rule(ssm_state[slots[accepted - 1]], *rows, a_log, dt_bias)
        ssm_state[slots] = torch.stack(states)


RMSNorm.forward, RMSNormGated.forward = _rms_norm, lambda self, x, gate: gated_norm(x, gate, self.weight)
indexer.MistralLarge5Indexer.forward, Attention.forward, Mxfp4MoEMethod.apply = _index, _sparse_attention, _experts
# Both would refuse float64.
B12xExperts.is_supported_config = staticmethod(lambda *_: (True, None))
MistralLarge5QuantConfig.get_supported_act_dtypes = classmethod(lambda cls: [torch.bfloat16, torch.float64])
gdp.causal_conv1d_fn, gdp.causal_conv1d_update = _conv_prefill, _conv_decode
gdp._run_b12x_gdp_prefill, gdp.fused_recurrent_gdp_decode = _gdp_prefill, _gdp_decode
MambaPrefillCheckpointExporter.export = _export_window


class Rank:
    """One rank's target and draft model, with the caches of the two requests."""

    def __init__(self, config, group: spark.Group, rank: int):
        models = [spark.build(config, group, rank, device="cpu", dtype=torch.float64, draft=draft) for draft in (False, True)]
        self.model, self.draft, self.target = *models, models[0].language_model
        self.target.model.embed_tokens.use_fused_embedding = False  # vLLM's own code for it, instead of its CUDA kernel
        # The draft model shares the target's embedding and output, as vLLM's loader sees to.
        self.draft.model.embed_tokens, self.draft.lm_head = self.target.model.embed_tokens, self.target.lm_head
        weights = {name: weight for model in models for name, weight in model.named_parameters() if weight.is_floating_point()}
        for weight in weights.values():
            weight.data.fill_(torch.nan)
        for model in models:
            self.load(model)
        unfilled = [name for name, weight in weights.items() if weight.isnan().any()]
        assert not unfilled, unfilled
        self.layers = [layer.self_attn for layer in self.target.model.layers if isinstance(layer.self_attn, gdp.MistralGDPAttention)]
        for layer in self.layers:  # a slot for each token of a window, and vLLM's unused slot 0
            layer.kv_cache = [torch.full((1 + 4 * len(TEXTS), *shape), torch.nan, dtype=torch.float32) for shape in layer.get_state_shape()]

    def load(self, model) -> None:
        model.load_weights((name, tensor(name)) for name in CHECKPOINT)

    def forward(self, model, chunks: list[tuple[int, int, list[int]]], metadata=None, **inputs) -> torch.Tensor:
        """The output rows for `chunks`, each a request, a position and the tokens from there."""
        here.rows = [(request, start + i) for request, start, tokens in chunks for i in range(len(tokens))]
        here.context = forward_context.ForwardContext(
            no_compile_layers=self.model.layers_by_name | self.draft.layers_by_name,
            attn_metadata={layer.prefix: metadata for layer in self.layers},
            slot_mapping={},
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
        )
        tokens = torch.tensor([token for *_, chunk in chunks for token in chunk])
        return model(tokens, torch.tensor([position for _, position in here.rows]), **inputs)

    def prefill(self, chunks, slots=None, checkpoint=None) -> torch.Tensor:
        """`checkpoint`: after how many of its tokens, and in which slot, the prefix cache wants the only chunk's state."""
        starts = torch.tensor([0, *(len(tokens) for *_, tokens in chunks)]).cumsum(0)
        slots, begun = torch.tensor(slots or [1 + 4 * request for request, *_ in chunks]), torch.tensor([start > 0 for _, start, _ in chunks])
        if checkpoint:
            offset, slot = checkpoint
            checkpoint = MambaPrefillCheckpointMetadata(torch.tensor([offset]), torch.tensor([slot]), [offset], [int(starts[-1])])
        metadata = GDNAttentionMetadata(
            len(chunks), int(starts[-1]), 0, 0, 0, 0, int(starts[-1]),
            has_initial_state=begun, non_spec_query_start_loc=starts, non_spec_state_indices_tensor=slots,
            prefill_has_initial_state=begun, prefill_query_start_loc=starts, prefill_state_indices=slots, checkpoint=checkpoint,
        )  # fmt: skip
        return self.forward(self.target, chunks, metadata)

    def verify(self, chunks, accepted: list[int]) -> torch.Tensor:
        rows = 4 * len(chunks)
        metadata = GDNAttentionMetadata(
            0, 0, 0, 0, len(chunks), rows, rows,
            spec_query_start_loc=torch.arange(0, rows + 1, 4), num_accepted_tokens=torch.tensor(accepted),
            spec_state_indices_tensor=torch.tensor([[1 + 4 * request + i for i in range(4)] for request, *_ in chunks]),
        )  # fmt: skip
        return self.forward(self.target, chunks, metadata)

    def resume(self) -> tuple[torch.Tensor, torch.Tensor]:
        """A prompt's last tokens, once computed with the rest and once from the state kept inside that step."""
        text = TEXTS[0][:7]
        whole = self.prefill([(0, 0, text)], checkpoint=(4, 5))
        return whole[4:], self.prefill([(0, 4, text[4:])], slots=[5])

    def run(self) -> dict[str, torch.Tensor]:
        """Everything the requests get to see: the prompts in chunks, then windows with right and wrong drafts."""
        a, b = TEXTS
        steps = [self.prefill([(0, 0, a[:3])]), self.prefill([(0, 3, a[3:5]), (1, 0, b[:4])])]
        accepted = [1, 1]
        for window in WINDOWS:
            chunks = []
            for request, (start, right) in enumerate(window):
                wrong = [token ^ 1 for token in TEXTS[request][start + right : start + 4]]
                chunks.append((request, start, TEXTS[request][start : start + right] + wrong))
            steps.append(self.verify(chunks, accepted))
            accepted = [right for _, right in window]
        everything = [(request, 0, text[1:]) for request, text in enumerate(TEXTS)]
        before = torch.cat([DENSE_HIDDEN[request][:-1] for request in range(len(TEXTS))])
        drafted = self.forward(self.draft, everything, hidden_states=before)
        hidden = torch.cat(steps)
        return {
            "hidden states": hidden,
            "logits": self.target.compute_logits(hidden),
            "drafted hidden states": drafted,
            "draft logits": self.draft.compute_logits(drafted),
            "drafted tokens": self.draft.get_top_tokens(drafted),
            "image embeddings": torch.cat(self.model.embed_multimodal(images=IMAGES)),
        }


DENSE = Dense()
DENSE_HIDDEN = [DENSE.hidden(text) for text in TEXTS]


def sparks(count: int, work=Rank.run) -> list:
    """What `work` gives on each of this many Sparks."""
    with tempfile.TemporaryDirectory() as directory:
        config = spark.engine_config(
            SMALL, count, Path(directory), enforce_eager=True, mm_encoder_attn_backend="TORCH_SDPA", enable_prefix_caching=True
        )
    group = spark.Group(count)
    ranks = [Rank(config, group, rank) for rank in range(count)]
    return group.run(*(functools.partial(work, rank) for rank in ranks))


def binary_score(logits, labels):
    from vllm.entrypoints.generate.generative_scoring.serving import ServingGenerativeScoring
    logprobs = logits[0].double().log_softmax(dim=0)
    return ServingGenerativeScoring._compute_probabilities(
        None, {label: float(logprobs[label]) for label in labels}, True
    )[labels[0]]


class Equivalence(unittest.TestCase):
    def test_resident_scoring_uses_fresh_forwards_in_both_label_orders(self):
        from vllm.model_executor.layers.fused_moe.b12x import score_in_order

        def read(rank):
            key = score_in_order.set(True)
            try:
                return [rank.target.compute_logits(rank.prefill([(0, 0, TEXTS[0][:16])])[-1:]) for _ in range(2)]
            finally:
                score_in_order.reset(key)

        for count in (3, 4):
            first, second = sparks(count, read)[0]
            self.assertTrue(torch.equal(first, second))
            self.assertTrue(torch.equal(first, DENSE.logits(DENSE_HIDDEN[0][:16][-1:])))
            total = binary_score(first, (1024, 1025)) + binary_score(second, (1025, 1024))
            self.assertLessEqual(abs(total - 1), .02)
            self.assertEqual(total, 1.)


    def test_every_number_of_sparks_computes_the_dense_model(self):
        (one,) = sparks(1)
        self.check_against_the_dense_model(one)
        for count in (2, 3, 4):
            ranks = sparks(count)
            for name, expected in one.items():
                self.assertTrue(torch.equal(ranks[0][name], expected), f"{name} on {count} Sparks")
            for rank in ranks[1:]:
                self.assertTrue(torch.equal(rank["hidden states"], ranks[0]["hidden states"]))
                self.assertTrue(torch.equal(rank["drafted tokens"], ranks[0]["drafted tokens"]))

    def test_a_prompt_routes_while_the_mixer_is_summed(self):
        """The router and the experts' input of an MoE from what its block started with, by the op that sums the mixer. One
        Spark, as the threads here would share what each Spark has for itself."""
        overlapped, quiet = [], mock.MagicMock()
        for op in ("ml5_shortcut_all_reduce", "ml5_prefetch_all_reduce"):
            torch_utils.vllm_lib.impl(op, getattr(prefetch, op.removeprefix("ml5")), "CPU")
        with (
            mock.patch.object(model, "PREFETCH_ENABLED", True), mock.patch.object(prefetch, "OVERLAP_SHORTCUT", True),
            mock.patch.object(prefetch, "MAX_ROWS", 3),  # of the steps with 3, 6 and 8, the first only reads ahead
            mock.patch.object(prefetch, "current_stream", quiet), mock.patch.object(torch.cuda, "Stream", quiet),
            mock.patch.object(torch.cuda, "stream", lambda stream: overlapped.append(stream) or contextlib.nullcontext()),
            mock.patch.object(torch.Tensor, "record_stream", quiet), mock.patch.object(sm121, "launch_prefetch", quiet),
        ):  # fmt: skip
            (one,) = sparks(1)
        self.check_against_the_dense_model(one)
        self.assertEqual(len(overlapped), PATTERN.count("E") * (1 + len(WINDOWS)))

    def test_a_prompt_goes_on_from_the_state_kept_inside_an_earlier_step(self):
        """What the prefix cache gives the next turn of a chat: the prefill stores it on its way, without a step of its own."""
        for whole, resumed in sparks(2, Rank.resume):
            self.assertGreater(whole.unique().numel(), 100)
            self.assertTrue(torch.equal(resumed, whole))

    def check_against_the_dense_model(self, one):
        a, b = DENSE_HIDDEN
        rows, expected = list(range(9)), [a[:3], a[3:5], b[:4]]
        for i, window in enumerate(WINDOWS):
            for request, (start, right) in enumerate(window):  # what follows a wrong draft is never used
                rows += range(9 + 8 * i + 4 * request, 9 + 8 * i + 4 * request + right)
                expected.append(DENSE_HIDDEN[request][start : start + right])
        expected = torch.cat(expected)
        self.assertGreater(expected.unique().numel(), 100)
        self.assertTrue(torch.equal(one["hidden states"][rows], expected))
        self.assertTrue(torch.equal(one["logits"][rows], DENSE.logits(expected)))
        drafted = torch.cat([DENSE.drafted(text[1:], hidden[:-1]) for text, hidden in zip(TEXTS, DENSE_HIDDEN)])
        self.assertTrue(torch.equal(one["drafted hidden states"], drafted))
        self.assertTrue(torch.equal(one["draft logits"], DENSE.logits(drafted)))
        self.assertTrue(torch.equal(one["drafted tokens"], DENSE.logits(drafted).argmax(-1)))


if __name__ == "__main__":
    unittest.main()
