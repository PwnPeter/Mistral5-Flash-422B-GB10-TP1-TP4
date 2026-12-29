"""How far the served weights are from the checkpoint's, by the image's own conversion code.

MXFP8 (trunk projections) rounds: the bounds below are the guarantee. BF12 (output head) does not.
The routed experts are served in the MXFP4 of the checkpoint and pass through no conversion.
"""

import ast
import sys
import tarfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledger import Ledger  # noqa: E402
from patched import B12X, site_packages  # noqa: E402

BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn
BF12_WEIGHT = "flashinfer/experimental/b12x/gemm/bf12_csr_gemv/_weight.py"


def functions(path: Path, *names: str) -> SimpleNamespace:
    """These functions of a vLLM file, without importing vLLM."""
    source = path.read_text()
    space = {"torch": torch, "MXFP8_VALUE_DTYPE": FP8, "current_platform": SimpleNamespace(is_cuda=lambda: False)}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), str(path), "exec"), space)
    return SimpleNamespace(**{name: space[name] for name in names})


def module(name: str, source: str) -> ModuleType:
    made = sys.modules[name] = ModuleType(name)
    exec(compile(source, name, "exec"), made.__dict__)
    return made


def setUpModule():
    global mxfp8, bf12
    site = site_packages()
    mxfp8 = functions(
        site / "vllm/models/mistral/mistral_large5/nvidia/model.py",
        "mxfp8_scale_exponents", "quantize_weight_to_mxfp8", "_mxfp8_weight_scale", "_synthesize_mxfp8",
    )  # fmt: skip
    bf12 = module("bf12_weight", (site / BF12_WEIGHT).read_text())


def convert(weight, spark=True):
    """What loading makes of ``weight``: on a Spark, or on a GPU with memory of its own."""
    with mock.patch.object(torch.cuda, "get_device_properties", lambda: SimpleNamespace(is_integrated=spark)):
        return mxfp8._synthesize_mxfp8(weight)


def decode(codes, exponents):
    """The definition of MXFP8: E4M3 values, and an E8M0 scale for each 32 along a row."""
    scale = torch.exp2(exponents.double() - 127)
    return codes.double() * scale.repeat_interleave(32, 1), scale


def gaussian(rows, columns, sigma, seed):
    return (sigma * torch.randn(rows, columns, generator=torch.Generator().manual_seed(seed))).to(BF16)


def heavy_tailed(rows, columns, sigma, seed):
    """Most weights small and a few 100 times larger, as in projections of real models."""
    g = torch.Generator().manual_seed(seed)
    return (sigma * torch.randn(rows, columns, generator=g) * torch.exp(torch.randn(rows, columns, generator=g))).to(BF16)


class Mxfp8Test(unittest.TestCase):
    def assert_within_bounds(self, weight):
        codes, exponents = convert(weight)
        decoded, scale = decode(codes, exponents)
        w = weight.double()
        error = (decoded - w).abs()
        # Half a unit in the last of E4M3's 3 mantissa bits; below 2^-6, half of its 2^-9 steps.
        bound = torch.maximum(w.abs() / 16, scale.repeat_interleave(32, 1) / 1024)
        self.assertTrue((error <= bound).all().item(), (error / bound).max().item())
        # So no weight moves by more than a 16th of the largest in its block of 32.
        blocks = w.abs().unflatten(1, (-1, 32)).amax(2)
        self.assertTrue((error.unflatten(1, (-1, 32)).amax(2) <= blocks / 16).all().item())
        return (error.square().mean() / w.square().mean()).sqrt().item()

    def test_error_bounds_on_weights(self):
        for name, weight, rmse in (
            ("gaussian", gaussian(512, 5632, 0.02, 1), 0.027),
            ("heavy tailed", heavy_tailed(512, 5632, 0.004, 2), 0.027),
            ("tiny", gaussian(64, 5632, 1e-6, 3), 0.027),
        ):
            with self.subTest(name):
                self.assertLess(self.assert_within_bounds(weight), rmse)

    def test_every_bf16_value(self):
        """Each finite BF16 value shares a block with zeros, then with a value 1000 times larger."""
        values = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(BF16)
        values = values[values.isfinite() & (values.abs() < 1e30) & ((values.abs() > 1e-25) | (values == 0))]
        self.assertGreater(len(values), 45_000)
        for partner in (0, 1000):
            block = torch.zeros(len(values), 32, dtype=BF16)
            block[:, 0], block[:, 1] = values, values * partner
            with self.subTest(partner=partner):
                self.assert_within_bounds(block)

    def test_the_nearest_code_is_chosen(self):
        table = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(FP8).double()
        table = table[table.isfinite()].unique()
        weight = heavy_tailed(64, 1024, 0.01, 4)
        codes, exponents = convert(weight)
        decoded, scale = decode(codes, exponents)
        scaled = weight.double() / scale.repeat_interleave(32, 1)
        best = (scaled.unsqueeze(-1) - table).abs().amin(-1)
        self.assertTrue(torch.equal((codes.double() - scaled).abs(), best))

    def test_scales_are_the_smallest_that_fit(self):
        weight = heavy_tailed(256, 1408, 0.01, 5)
        _, exponents = convert(weight)
        scale = torch.exp2(exponents.double() - 127)
        largest = weight.double().abs().unflatten(1, (-1, 32)).amax(2)
        self.assertTrue(((largest <= 448 * scale) & (largest > 224 * scale)).all().item())

    def test_a_spark_converts_as_other_gpus_do(self):
        weight = heavy_tailed(128, 5632, 0.01, 6)
        weight[3] = 0
        for a, b in zip(convert(weight, spark=True), convert(weight, spark=False), strict=True):
            self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
            self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))
        self.assertEqual(convert(weight)[0][3].float().abs().max().item(), 0)


class Bf12Test(unittest.TestCase):
    def assert_lossless(self, weight):
        packed = bf12.pack_bf12_csr_weight(weight)
        back = bf12.unpack_bf12_csr_weight(packed)
        self.assertTrue(torch.equal(back.view(torch.uint16).int(), weight.view(torch.uint16).int()))
        return packed

    def test_every_bit_pattern_survives(self):
        """All 65,536 of them: both zeros, subnormals, infinities and NaN payloads too."""
        patterns = torch.arange(65536, dtype=torch.int32)
        shuffled = patterns[torch.randperm(65536, generator=torch.Generator().manual_seed(0))]
        for order in (patterns, shuffled):
            self.assert_lossless(order.to(torch.uint16).view(BF16).reshape(64, 1024).contiguous())

    def test_gdp_sign_exponent_planes_are_bit_exact(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from ml5_spark.projections import decay_planes

        patterns = torch.randperm(65536, generator=torch.Generator().manual_seed(7)).int()
        for w in (patterns.short().view(BF16).reshape(64, 1024), gaussian(40, 5632, 0.02, 1)):
            sm, pairs, base = decay_planes(w)
            codes = torch.stack((pairs & 15, pairs >> 4), dim=-1).view_as(w)
            bits = ((sm.int() & 128) << 8) | ((base + codes.int()) << 7) | (sm & 127)
            original = w.view(torch.int16)
            self.assertTrue(torch.equal(torch.where(codes == 15, original, bits.short()), original))
            if len(w) == 40:
                self.assertLess((codes == 15).float().mean().item(), 0.001)

    def test_head_weights_take_12_bits(self):
        """15 exponents cover nearly every weight. The others cost 4 bytes each, so a step reads
        a quarter less than for a BF16 head."""
        for weight in (gaussian(256, 5632, 0.02, 7), heavy_tailed(256, 5632, 0.01, 8)):
            packed = self.assert_lossless(weight)
            self.assertEqual(packed.packed_dense.numel(), weight.numel() * 3 // 2)
            self.assertLess(packed.total_bytes / weight.numel(), 1.51)


    def test_a_head_is_packed_in_little_memory(self):
        """b12x's own code makes integers of the whole head at once, nine times its size: 8 GiB on each of three Sparks.
        A thousand rows at a time, the result is the same."""
        with tarfile.open(B12X) as tar:
            original = module("bf12_weight_of_b12x", tar.extractfile(f"./{BF12_WEIGHT}").read().decode())
        weight = heavy_tailed(16384, 512, 0.01, 9)
        weight[5000:5004] = torch.arange(2048, dtype=torch.int32).mul(32).to(torch.uint16).view(BF16).view(4, 512)  # and rare ones
        with Ledger() as memory:
            packed = bf12.pack_bf12_csr_weight(weight)
        self.assertLess(memory.most, 2 * weight.nbytes)
        want = original.pack_bf12_csr_weight(weight)
        self.assertEqual((packed.exp_lut, packed.shape), (want.exp_lut, want.shape))
        self.assertGreater(want.nnz, 1000)
        for name, tensor in want.tensors().items():
            self.assertTrue(torch.equal(packed.tensors()[name], tensor), name)


if __name__ == "__main__":
    unittest.main()
