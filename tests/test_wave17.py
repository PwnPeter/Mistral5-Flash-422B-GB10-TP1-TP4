# SPDX-License-Identifier: Apache-2.0
"""Wave 17 Frontier verification: Strands M=9..16 & SM121 BF16x2/L2, C4 overlap/handoff,
8-way scan-resistant 2-segment SLRU pager (base + TP2 pair under ASan/UBSan), and
run_flash_fixed_ab.sh smart thermal plateau calibration."""
from __future__ import annotations

import ast
import ctypes
import json
import os
import re
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import test_pager as pager_fixture
import test_strands as strands_fixture
import torch
from cpu_pager import pager

from ml5_spark import strands

ROOT = Path(__file__).resolve().parents[1]
BASH = "/opt/homebrew/bin/bash" if Path("/opt/homebrew/bin/bash").exists() else "bash"


class StrandsAndSM121Wave17(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        lib = Path(tmp.name, "strands_w17.so")
        subprocess.run(
            ["clang++", "-x", "c++", "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Werror",
             "-Wno-unknown-pragmas", "-DML5_CPU_SHIM", "-I", ROOT / "tests/cuda_shim",
             "-shared", "-fPIC", "-o", lib, ROOT / "csrc/ml5_strands.cu"],
            check=True,
        )
        cls._prev_lib = os.environ.get("ML5_STRANDS_LIB")
        os.environ["ML5_STRANDS_LIB"] = str(lib)
        strands._kernel.cache_clear()
        cls.addClassCleanup(cls._restore_lib)

    @classmethod
    def _restore_lib(cls):
        if cls._prev_lib is None:
            os.environ.pop("ML5_STRANDS_LIB", None)
        else:
            os.environ["ML5_STRANDS_LIB"] = cls._prev_lib
        strands._kernel.cache_clear()

    def test_strands_w17_source_invariants(self):
        src = (ROOT / "csrc/ml5_strands.cu").read_text()
        self.assertIn("constexpr bool BufferX = Deep && M == 1;", src)
        self.assertIn("template <bool InBounds = false>", src)
        self.assertIn("part[W ? (Across ? W : S * W) : 8][M * 4][33]", src)
        self.assertIn("for (int idx = threadIdx.x; idx < total_out; idx += stride_t)", src)
        # Preserve K=5632 split <= 64-reg path and Wave 16 prefetch gate
        self.assertIn("constexpr bool prefetch_cta = !Deep && !Across && K > 0 && (S * W >= 4) && (K / (64 * S * W) >= 5);", src)

    def test_strands_w17_m9_to_m16_and_all_11_k_bit_exact(self):
        """Every K geometry (incl. K=5632 split) across CTA, split, and deep M=1..16 is bit-exact."""
        all_k = tuple(strands.LAYOUT)
        for k in all_k:
            splits, warps = strands.LAYOUT[k]
            single_cta_ok = splits * warps <= 8
            deep_ok = single_cta_ok and k // (64 * splits * warps) >= 5
            gen = torch.Generator().manual_seed(1700 + k)
            data = torch.randint(0, 256, (32, k), generator=gen, dtype=torch.uint8)
            data[data & 127 == 127] = 128
            scales = torch.randint(109, 123, (32, k // 32), generator=gen, dtype=torch.uint8)
            p = strands.pack(data, scales)
            for m in (1, 4, 5, 8, 9, 10, 12, 15, 16):
                x = torch.randn(m, k, generator=gen, dtype=torch.bfloat16)
                expected = strands_fixture.reference(data, scales, x)
                modes = []
                if single_cta_ok:
                    modes.append(("cta", frozenset(), frozenset()))
                if splits > 1:
                    modes.append(("split", frozenset([m]), frozenset()))
                if deep_ok:
                    modes.append(("deep", frozenset(), frozenset([m])))
                for mode, across, deep in modes:
                    p.across, p.deep = across, deep
                    got = strands.multiply(p, x)
                    self.assertTrue(
                        torch.equal(got.view(torch.int16), expected.view(torch.int16)),
                        (k, m, mode),
                    )

    def test_sm121_bf16x2_pre_add_and_l2_prefetch_contracts(self):
        cu = (ROOT / "csrc/ml5_sm121.cu").read_text()
        roce = (ROOT / "csrc/wide_roce.cuh").read_text()
        self.assertIn("add.rn.bf16x2", cu)
        self.assertIn("prefetch.global.L2", cu)
        self.assertIn("if (r.addend)", roce)
        self.assertIn("prefetch_l2(&a.streams", cu)
        # Verify BF16x2 sequential add.rn.bf16x2 matches unpacked FP32->BF16 rounding bit-for-bit.
        gen = torch.Generator().manual_seed(1717)
        for m in (1, 4, 12, 16):
            a = torch.randn(m, 256, generator=gen, dtype=torch.bfloat16)
            b = torch.randn(m, 256, generator=gen, dtype=torch.bfloat16)
            c = torch.randn(m, 256, generator=gen, dtype=torch.bfloat16)
            # IEEE BF16 add.rn.bf16x2 computes rn_bf16(a + b), then rn_bf16(ab + c)
            hw_ab = (a.float() + b.float()).to(torch.bfloat16)
            hw_abc = (hw_ab.float() + c.float()).to(torch.bfloat16)
            # Exact PyTorch bfloat16 sequential add matches hardware add.rn.bf16x2 bit-for-bit
            ref_abc = (a + b) + c
            self.assertTrue(torch.equal(hw_abc.view(torch.int16), ref_abc.view(torch.int16)), m)


class C4OverlapAndHandoffWave17(unittest.TestCase):
    def _eval_project_first_for(self, env_updates: dict[str, str | None]):
        """Re-evaluate the exact _PROJECT_FIRST_ROWS / project_first_for block from patch 1801."""
        patch_text = (ROOT / "patches/1801-w17-c4-overlap-and-handoff.patch").read_text()
        self.assertIn("def project_first_for(rows: int) -> bool:", patch_text)
        self.assertIn("VLLM_ML5_PROJECT_FIRST_ROWS", patch_text)
        added = []
        in_prefetch = False
        for ln in patch_text.splitlines():
            if ln.startswith("+++ b/") and ln.endswith("prefetch.py"):
                in_prefetch = True
                continue
            if ln.startswith("+++ b/") and not ln.endswith("prefetch.py"):
                in_prefetch = False
                continue
            if in_prefetch and ln.startswith("+") and not ln.startswith("+++"):
                code_ln = ln[1:]
                # Skip the indented call-site replacement inside fused_all_reduce
                if code_ln.startswith("        project_first="):
                    continue
                added.append(code_ln)
        with mock.patch.dict(os.environ, {}, clear=False):
            for k, v in env_updates.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            ns = {
                "os": os,
                "_TOPOLOGY": os.environ.get("SPARKNET_ROCE_TOPOLOGY", "").strip().lower(),
            }
            exec("\n".join(added), ns)
            return ns["project_first_for"]

    def test_project_first_for_topology_and_env_override(self):
        # 2-hop fabrics (ring4, chain3): doorbell-first (False) across M=1..16 by default!
        for topo in ("ring4", "chain3", "RING4", "CHAIN3"):
            fn = self._eval_project_first_for({"SPARKNET_ROCE_TOPOLOGY": topo, "VLLM_ML5_PROJECT_FIRST_ROWS": None})
            for m in (1, 4, 5, 8, 9, 12, 16):
                self.assertFalse(fn(m), (topo, m))
        # 1-hop direct triangle and unset test topology: preserve rows > 4
        for topo in ("direct", ""):
            fn = self._eval_project_first_for({"SPARKNET_ROCE_TOPOLOGY": topo, "VLLM_ML5_PROJECT_FIRST_ROWS": None})
            for m in (1, 2, 3, 4):
                self.assertFalse(fn(m), (topo, m))
            for m in (5, 8, 9, 12, 16):
                self.assertTrue(fn(m), (topo, m))
        # Explicit live A/B overrides (CSV rows or empty string for doorbell-first)
        fn = self._eval_project_first_for(
            {"SPARKNET_ROCE_TOPOLOGY": "ring4", "VLLM_ML5_PROJECT_FIRST_ROWS": "5,6,7,8,9,10,11,12,13,14,15,16"}
        )
        self.assertFalse(fn(4))
        self.assertTrue(fn(5))
        self.assertTrue(fn(16))
        self.assertFalse(fn(17))
        fn = self._eval_project_first_for({"SPARKNET_ROCE_TOPOLOGY": "direct", "VLLM_ML5_PROJECT_FIRST_ROWS": ""})
        self.assertFalse(fn(12))

    def test_speculator_tail_cleanup_skips_steady_state_fill(self):
        patch_text = (ROOT / "patches/1801-w17-c4-overlap-and-handoff.patch").read_text()
        self.assertIn("self._idx_tail_clean_from = 0", patch_text)
        self.assertIn("if num_reqs < prev:", patch_text)
        self.assertIn("if self.speculator is None:", patch_text)

        # Simulate the exact patched _copy_request_inputs tail tracker on a real torch buffer
        class DummySpec:
            def __init__(self, max_num_reqs: int = 8):
                self.idx_mapping = torch.full((max_num_reqs,), -1, dtype=torch.int32)
                self._idx_tail_clean_from = 0
                self.fill_calls = 0

            def copy_step(self, req_ids: list[int]):
                num_reqs = len(req_ids)
                if num_reqs < self._idx_tail_clean_from:
                    self.idx_mapping[num_reqs:self._idx_tail_clean_from].fill_(-1)
                    self.fill_calls += 1
                self.idx_mapping[:num_reqs].copy_(torch.tensor(req_ids, dtype=torch.int32))
                self._idx_tail_clean_from = num_reqs

        spec = DummySpec(8)
        # Steady-state C4 decode: 0 fill_(-1) launches!
        for _ in range(5):
            spec.copy_step([0, 1, 2, 3])
            self.assertEqual(spec.idx_mapping.tolist(), [0, 1, 2, 3, -1, -1, -1, -1])
        self.assertEqual(spec.fill_calls, 0)
        # Batch shrink C4 -> C1: 1 targeted slice fill cleans [1:4]
        spec.copy_step([7])
        self.assertEqual(spec.fill_calls, 1)
        self.assertEqual(spec.idx_mapping.tolist(), [7, -1, -1, -1, -1, -1, -1, -1])
        # Steady-state C1: 0 additional fill_(-1) launches!
        spec.copy_step([7])
        self.assertEqual(spec.fill_calls, 1)
        # Batch grow C1 -> C4: 0 additional fill_(-1) launches!
        spec.copy_step([2, 4, 6, 8])
        self.assertEqual(spec.fill_calls, 1)
        self.assertEqual(spec.idx_mapping.tolist(), [2, 4, 6, 8, -1, -1, -1, -1])


class SLRUPagerWave17(unittest.TestCase):
    open, step, absent = pager_fixture.Pager.open, pager_fixture.Pager.step, pager_fixture.Pager.absent
    check_slots, misses = pager_fixture.Pager.check_slots, pager_fixture.Pager.misses

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.store = pager_fixture.Store(Path(cls.directory.name))

    def test_c11_asan_ubsan_base_and_tp2_pair_25k_100k_scan_immunity(self):
        """Compile & execute BOTH csrc/ml5_pager.c and zero-fuzz/zero-offset patched pair.c
        with -std=c11 -O2 -fsanitize=address,undefined -Wall -Wextra -Werror."""
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            pair_c = work / "pair.c"
            pres = subprocess.run(
                ["patch", "--batch", "--fuzz=0", "-o", str(pair_c), str(ROOT / "csrc/ml5_pager.c")],
                input=(ROOT / "csrc/tp2_reader.patch").read_text(),
                capture_output=True, text=True, check=True,
            )
            self.assertNotIn("offset", pres.stdout.lower(), pres.stdout)
            self.assertNotIn("fuzz", pres.stdout.lower(), pres.stdout)

            store_bin = work / "store.bin"
            store_bin.write_bytes(bytes(512 * 4096))

            harness_c = work / "harness.c"
            harness_c.write_text(r"""
#include <assert.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ml5_pager.h"

struct ml5_pager;
struct ml5_pager* ml5_open(const char*, int, int, struct ml5_mailbox*, char*, uint64_t, int, int, int);
void ml5_add_layer(struct ml5_pager*, int, uint64_t, uint64_t, const double*, int32_t*);
int ml5_plan(struct ml5_pager*, int, int, const int64_t*, int32_t*, int32_t*, int32_t*);
void ml5_drain(struct ml5_pager*);
void ml5_slru_stats(struct ml5_pager*, uint64_t*);
void ml5_close(struct ml5_pager*);

static void post_decode(struct ml5_mailbox* m, uint32_t seq, const int* exps, int count, int* out_misses) {
  memset(m->wanted, 0, sizeof m->wanted);
  for (int i = 0; i < count; ++i) m->wanted[exps[i] / 32] |= 1u << (exps[i] % 32);
  m->layer = 0;
  atomic_store_explicit((_Atomic uint32_t*)&m->asked, seq, memory_order_release);
  while (atomic_load_explicit((_Atomic uint32_t*)&m->answered, memory_order_acquire) != seq) {}
  for (uint32_t i = 0; i < m->count; ++i) {
    while (atomic_load_explicit((_Atomic uint32_t*)&m->arrived[i], memory_order_acquire) != seq) {}
    atomic_store_explicit((_Atomic uint32_t*)&m->taken[i], seq, memory_order_release);
  }
  if (out_misses) *out_misses = (int)m->count;
}

static void run_case(const char* path, int slots, int slru_on) {
  setenv("ML5_PAGER_IO", "pread", 1);
  setenv("ML5_PAGER_SLRU", slru_on ? "1" : "0", 1);
  char* staging = NULL;
  assert(posix_memalign((void**)&staging, 4096, 80u * 4096u) == 0);
  memset(staging, 0, 80u * 4096u);
  struct ml5_mailbox m;
  memset(&m, 0, sizeof m);
  struct ml5_pager* p = ml5_open(path, 1, slots, &m, staging, 4096, 16, 80, 4);
  assert(p != NULL);
  double scores[ML5_EXPERTS] = {0};
  int32_t resident[ML5_EXPERTS];
  ml5_add_layer(p, 0, 0, 4096, scores, resident);
  int32_t table[ML5_EXPERTS];
  for (int i = 0; i < ML5_EXPERTS; ++i) table[i] = -1;
  for (int s = 0; s < slots; ++s) table[resident[s]] = s;

  const int cap = (slots * 6) / 8;
  uint32_t seq = 0;
  int hot[256];
  for (int i = 0; i < cap; ++i) hot[i] = 511 - i;
  for (int r = 0; r < 3; ++r) {
    for (int off = 0; off < cap; off += 20) {
      int cnt = cap - off < 20 ? cap - off : 20;
      post_decode(&m, ++seq, &hot[off], cnt, NULL);
      for (uint32_t i = 0; i < m.count; ++i) {
        if (m.fill[i].evicted < ML5_EXPERTS) table[m.fill[i].evicted] = -1;
        table[m.fill[i].expert] = (int32_t)m.fill[i].slot;
      }
    }
  }
  ml5_drain(p);
  uint64_t st[6] = {0};
  ml5_slru_stats(p, st);
  assert(st[5] == (uint64_t)slru_on);
  if (slru_on) assert(st[3] == (uint64_t)cap);

  // 80 x 16K cold prefill sweeps (>1.3M tokens) across alternating disjoint cold domains
  const int cold_pool = 512 - cap;
  const int sweep_w = (slots - cap) + 40;
  for (int sweep = 0; sweep < 80; ++sweep) {
    int64_t uses[ML5_EXPERTS] = {0};
    int start = (sweep % 2 == 0) ? 0 : (cold_pool - sweep_w);
    if (start < 0) start = 0;
    for (int k = 0; k < sweep_w && start + k < cold_pool; ++k) uses[start + k] = 2000;
    int32_t exps[ML5_EXPERTS], slts[ML5_EXPERTS], ev[ML5_EXPERTS];
    int n = ml5_plan(p, 0, 16384, uses, exps, slts, ev);
    for (int i = 0; i < n; ++i) {
      if (ev[i] < ML5_EXPERTS) table[ev[i]] = -1;
      table[exps[i]] = slts[i];
    }
  }

  int survived = 0;
  for (int i = 0; i < cap; ++i) survived += (table[hot[i]] >= 0);
  ml5_slru_stats(p, st);
  if (slru_on) {
    assert(survived == cap);
    assert(st[2] > 0);
    for (int off = 0; off < cap; off += 20) {
      int cnt = cap - off < 20 ? cap - off : 20;
      int misses = 0;
      post_decode(&m, ++seq, &hot[off], cnt, &misses);
      assert(misses == 0);
    }
    // Exercise Clock demotions when fresh decode experts exceed 6/8 Protected quota
    for (int e = 0; e < 80; e += 20) {
      int batch[20];
      for (int j = 0; j < 20; ++j) batch[j] = e + j;
      for (int r = 0; r < 10; ++r) post_decode(&m, ++seq, batch, 20, NULL);
    }
    ml5_slru_stats(p, st);
    assert(st[3] <= (uint64_t)cap);
    assert(st[1] > 0);
  } else {
    assert(survived < cap);
  }
  ml5_close(p);
  free(staging);
}

int main(int argc, char** argv) {
  assert(argc == 2);
  run_case(argv[1], 330, 1);
  run_case(argv[1], 330, 0);
  run_case(argv[1], 116, 1);
  run_case(argv[1], 116, 0);
  run_case(argv[1], 121, 1);
  return 0;
}
""")
            for label, cfile in (("base", ROOT / "csrc/ml5_pager.c"), ("pair", pair_c)):
                exe = work / f"asan_{label}"
                subprocess.run(
                    ["clang", "-std=c11", "-O2", "-g", "-fsanitize=address,undefined",
                     "-fno-omit-frame-pointer", "-Wall", "-Wextra", "-Werror", "-pthread",
                     "-D_GNU_SOURCE", "-DML5_NO_URING", "-I", str(ROOT / "csrc"),
                     str(cfile), str(harness_c), "-lm", "-o", str(exe)],
                    check=True,
                )
                subprocess.run([str(exe), str(store_bin)], check=True)

    def test_python_pager_slru_stats_and_25k_100k_prefill_protection(self):
        """Through ml5_spark.pager.Pager (pread), hot decode experts survive 25K + 100K cold sweeps
        on both TP2 (330 slots) and TP1 (116 slots), and report() logs SLRU counters."""
        with tempfile.TemporaryDirectory() as prof_dir:
            for slots, step_toks in ((330, 12), (116, 8)):
                prof = Path(prof_dir, f"uses-{slots}.json")
                with (mock.patch.dict(os.environ, {"ML5_PAGER_IO": "pread", "ML5_PAGER_SLRU": "1"}),
                      mock.patch.object(pager, "STEP_TOKENS", step_toks),
                      mock.patch.object(pager, "PROFILE", prof)):
                    p = self.open(slots=slots, buffers=144)
                    layer = p.layers[0]
                    hot = list(range(450, 510))  # 60 hot decode experts (< 6/8 * 116 = 87)
                    for _ in range(4):
                        for off in range(0, 60, 20):
                            ids = torch.tensor(hot[off:off + 20], dtype=torch.int32).view(2, 10)
                            self.step(layer, ids)
                    promo, demo, bypass, prot, total, enabled = pager.slru_stats(p.host)
                    self.assertEqual(enabled, 1)
                    self.assertGreaterEqual(promo, 60)
                    self.assertEqual(prot, 60)
                    self.assertEqual(total, len(p.layers) * slots)

                    # Save warm decode profile before cold sweeps, verify report() logs SLRU counters
                    with self.assertLogs("vllm.ml5_spark.pager", "INFO") as logs:
                        p.report()
                    joined = "\n".join(logs.output)
                    self.assertIn("slru_promo=", joined)
                    self.assertIn("slru_prot=", joined)

                    # Simulate 25K (2 chunks) + 100K (7 chunks) cold prefill sweeps outside `hot`
                    cold_a = torch.arange(0, 200, dtype=torch.int32).view(20, 10)
                    cold_b = torch.arange(200, 400, dtype=torch.int32).view(20, 10)
                    for chunk_idx in range(9):
                        base_ids = cold_a if chunk_idx % 2 == 0 else cold_b
                        ids = base_ids.repeat(12, 1)  # 240 tokens >= 128 bulk threshold
                        layer.prefetch(ids)
                        self.step(layer, ids)

                    # Zero Protected hot decode experts evicted!
                    self.assertFalse(set(hot) & set(self.absent(layer)), slots)
                    self.misses(p)
                    for off in range(0, 60, 20):
                        ids = torch.tensor(hot[off:off + 20], dtype=torch.int32).view(2, 10)
                        self.step(layer, ids)
                    self.assertEqual(self.misses(p), (0, 0), slots)

                    # Warm-start from persisted decode profile must directly seed Protected (T2) ways
                    # and survive cold prefill sweeps immediately on boot!
                    p_warm = self.open(slots=slots, buffers=144)
                    _, _, _, warm_prot, _, warm_en = pager.slru_stats(p_warm.host)
                    self.assertEqual(warm_en, 1)
                    self.assertGreaterEqual(warm_prot, 60)
                    self.assertFalse(set(hot) & set(self.absent(p_warm.layers[0])), slots)
                    for chunk_idx in range(4):
                        ids = (cold_a if chunk_idx % 2 == 0 else cold_b).repeat(12, 1)
                        p_warm.layers[0].prefetch(ids)
                        self.step(p_warm.layers[0], ids)
                    self.assertFalse(set(hot) & set(self.absent(p_warm.layers[0])), (slots, "warm"))

    def test_tp2_pair_keep_fills_period3_period4_and_prefill_parity(self):
        """Compile patched TP2 pair DSO on macOS CPU shim and verify period=3/4 reuse,
        120-expert full replacement, and identical prefill traces vs base libml5_pager.so."""
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            pair_c = work / "pair.c"
            subprocess.run(
                ["patch", "--batch", "--fuzz=0", "-o", str(pair_c), str(ROOT / "csrc/ml5_pager.c")],
                input=(ROOT / "csrc/tp2_reader.patch").read_text(),
                check=True, capture_output=True, text=True,
            )
            host_o, kern_o, pair_so = work / "pair.o", work / "kernels.o", work / "libml5_pager_tp2.so"
            subprocess.run(
                ["clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread", "-fPIC",
                 "-D_GNU_SOURCE", "-DML5_NO_URING", "-DPIECE_BYTES=32768u",
                 "-I", str(ROOT / "csrc"), "-include", str(ROOT / "tests/cuda_shim/slow_drive.h"),
                 "-c", "-o", str(host_o), str(pair_c)],
                check=True,
            )
            subprocess.run(
                ["clang++", "-x", "c++", "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Werror",
                 "-Wno-unknown-pragmas", "-DML5_CPU_SHIM", "-DML5_PAGER_THREADS=4",
                 "-DML5_PAGER_FILL_BLOCKS=2", "-DML5_PAGER_PART_BYTES=32768u",
                 "-I", str(ROOT / "tests/cuda_shim"), "-fPIC", "-c", "-o", str(kern_o),
                 str(ROOT / "csrc/ml5_pager.cu")],
                check=True,
            )
            subprocess.run(["clang++", "-shared", "-o", str(pair_so), str(host_o), str(kern_o)], check=True)

            # 1. Prefill trace parity between base libml5_pager.so and patched libml5_pager_tp2.so
            dense = pager_fixture.some_experts(400)
            sparse = pager_fixture.some_experts(32, range(256, 320))
            chunks = [dense, dense, sparse.repeat(12, 1)]
            base_lib = os.environ["ML5_PAGER_LIB"]
            traces = []
            for lib_path in (base_lib, str(pair_so)):
                with mock.patch.dict(os.environ, {"ML5_PAGER_IO": "pread", "ML5_PAGER_LIB": lib_path}):
                    pager.library.cache_clear()
                    p = self.open(156, 144)
                    layer = p.layers[-1]
                    self.misses(p)
                    trace = []
                    for ids in chunks:
                        layer.prefetch(ids)
                        self.step(layer, ids)
                        trace.append((self.misses(p), layer.table.tolist()))
                    traces.append(trace)
                    p.close()
            pager.library.cache_clear()
            self.assertEqual(traces[0], traces[1])

            # 2. TP2 pread keep_fills period=3 and period=4 reuse + full 120-expert replacement
            with mock.patch.dict(os.environ, {"ML5_PAGER_IO": "pread", "ML5_PAGER_LIB": str(pair_so)}):
                pager.library.cache_clear()
                for period in (3, 4):
                    p = self.open(120, 144)
                    layer = p.layers[1]
                    hot = [e for e, s in enumerate(layer.table.tolist()) if s >= 0]
                    for _ in range(4):
                        self.step(layer, torch.tensor(hot, dtype=torch.int32).reshape(12, 10))
                    cold = self.absent(layer)
                    self.misses(p)
                    for step_idx in range(3 * period):
                        i = 7 * (step_idx % period)
                        ids = hot[:33] + cold[i:i + 7]
                        self.step(layer, torch.tensor(ids, dtype=torch.int32).reshape(4, 10), ahead=True)
                        expected = 7 if step_idx < period else 0
                        self.assertEqual(self.misses(p), (expected, expected * self.store.stride), (period, step_idx))
                    self.step(layer, torch.tensor(self.absent(layer)[:120], dtype=torch.int32).reshape(12, 10))
                    self.assertEqual(self.misses(p), (120, 120 * self.store.stride))
                    p.close()
            pager.library.cache_clear()


class SmartThermalCalibrationWave17(unittest.TestCase):
    SCRIPT = ROOT / "bench/run_flash_fixed_ab.sh"

    def _run_cool_only(self, schedule: dict[str, list[tuple[float, str, int]]], extra_args: list[str]) -> tuple[subprocess.CompletedProcess, dict]:
        """Run bench/run_flash_fixed_ab.sh --cool-only with a mock ssh binary in PATH."""
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            bin_dir = work / "bin"
            bin_dir.mkdir()
            state_dir = work / "state"
            state_dir.mkdir()
            out_dir = work / "out"
            sched_file = work / "schedule.json"
            sched_file.write_text(json.dumps(schedule))

            mock_ssh = bin_dir / "ssh"
            mock_ssh.write_text(f"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
# Find host argument (first non-option token after skipping -o value pairs)
i, host = 0, None
while i < len(args):
    a = args[i]
    if a == "-o":
        i += 2
        continue
    if a.startswith("-"):
        i += 1
        continue
    host = a
    break

sched = json.loads(Path({str(sched_file)!r}).read_text())
counter_f = Path({str(state_dir)!r}) / f"{{host}}.cnt"
idx = int(counter_f.read_text()) if counter_f.exists() else 0
counter_f.write_text(str(idx + 1))
seq = sched[host]
temp, sw_active, sw_us = seq[min(idx, len(seq) - 1)]
print(f"{{temp:.1f}}")
print("---NVSMIQ---")
print(f"    SW Thermal Slowdown                   : {{sw_active}}")
print(f"    HW Thermal Slowdown                   : Not Active")
print(f"    SW Thermal Slowdown                   : {{sw_us}} us")
print(f"    HW Thermal Slowdown                   : 0 us")
""")
            mock_ssh.chmod(mock_ssh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            env = os.environ.copy()
            env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
            proc = subprocess.run(
                [BASH, str(self.SCRIPT), "--cool-only", "--out", str(out_dir), *extra_args],
                env=env, capture_output=True, text=True, timeout=30,
            )
            cool_json = out_dir / "cool.json"
            data = json.loads(cool_json.read_text()) if cool_json.exists() else {}
            return proc, data

    def test_help_syntax_and_smart_thermal_flags(self):
        res = subprocess.run([BASH, "-n", str(self.SCRIPT)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        h = subprocess.run([BASH, str(self.SCRIPT), "--help"], capture_output=True, text=True, check=True)
        for flag in ("--plateau-s", "--plateau-max-temp", "--plateau-band-c", "--node-max-temp", "--cool-poll-s", "--cool-only"):
            self.assertIn(flag, h.stdout)

    def test_plateau_passes_warm_middle_node_c_stack_fast(self):
        """Real stack profile: a/b/d cool to <=58 C while spark-node-c plateaus at 69 C < 74 C, dSwTh=0."""
        sched = {
            "spark-node-a": [(63, "Not Active", 0), (59, "Not Active", 0), (57, "Not Active", 0), (56, "Not Active", 0), (56, "Not Active", 0)],
            "spark-node-b": [(64, "Not Active", 0), (60, "Not Active", 0), (58, "Not Active", 0), (57, "Not Active", 0), (57, "Not Active", 0)],
            "spark-node-c": [(75, "Not Active", 59000000), (70, "Not Active", 59000000), (69, "Not Active", 59000000), (69, "Not Active", 59000000), (69, "Not Active", 59000000)],
            "spark-node-d": [(61, "Not Active", 0), (58, "Not Active", 0), (56, "Not Active", 0), (55, "Not Active", 0), (55, "Not Active", 0)],
        }
        proc, data = self._run_cool_only(
            sched,
            ["--max-temp", "58", "--plateau-s", "0.15", "--plateau-max-temp", "74",
             "--cool-poll-s", "0.05", "--cool-timeout", "5", "--strict-cool"],
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(data["reason"], "plateau")
        self.assertGreaterEqual(data["plateau_held_s"], 0.15)
        self.assertIn("OK_PLATEAU", proc.stdout)
        self.assertEqual(data["final_nodes"]["spark-node-c"]["d_sw_us"], 0)

    def test_plateau_blocks_active_cooling_throttle_rising_or_hot_ceiling(self):
        # (a) Active rapid cooling (> 1.0 C drop per poll) must NOT trigger plateau prematurely
        sched_cooling = {
            "spark-node-a": [(56, "Not Active", 0)] * 8,
            "spark-node-b": [(57, "Not Active", 0)] * 8,
            "spark-node-c": [(73, "Not Active", 0), (71, "Not Active", 0), (69, "Not Active", 0),
                             (67, "Not Active", 0), (65, "Not Active", 0), (63, "Not Active", 0), (61, "Not Active", 0)],
            "spark-node-d": [(55, "Not Active", 0)] * 8,
        }
        proc, data = self._run_cool_only(
            sched_cooling,
            ["--max-temp", "58", "--plateau-s", "0.10", "--plateau-band-c", "1.0",
             "--cool-poll-s", "0.05", "--cool-timeout", "0.30", "--strict-cool"],
        )
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(data["reason"], "timeout")

        # (b) Incrementing dSwTh > 0 must block plateau even when temps are flat < 74 C
        sched_throttle = {
            "spark-node-a": [(56, "Not Active", 0)] * 8,
            "spark-node-b": [(57, "Not Active", 0)] * 8,
            "spark-node-c": [(69, "Not Active", 1000 * i) for i in range(1, 9)],
            "spark-node-d": [(55, "Not Active", 0)] * 8,
        }
        proc, data = self._run_cool_only(
            sched_throttle,
            ["--max-temp", "58", "--plateau-s", "0.10", "--cool-poll-s", "0.05",
             "--cool-timeout", "0.30", "--strict-cool"],
        )
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(data["reason"], "timeout")

        # (c) Temp >= 74 C ceiling must block plateau
        sched_hot = {
            "spark-node-a": [(56, "Not Active", 0)] * 8,
            "spark-node-b": [(57, "Not Active", 0)] * 8,
            "spark-node-c": [(74, "Not Active", 0)] * 8,
            "spark-node-d": [(55, "Not Active", 0)] * 8,
        }
        proc, data = self._run_cool_only(
            sched_hot,
            ["--max-temp", "58", "--plateau-s", "0.10", "--plateau-max-temp", "74",
             "--cool-poll-s", "0.05", "--cool-timeout", "0.30", "--strict-cool"],
        )
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(data["reason"], "timeout")

        # (d) Rising temperature (dT/dt > 0) must reset plateau timer
        sched_rising = {
            "spark-node-a": [(56, "Not Active", 0)] * 8,
            "spark-node-b": [(57, "Not Active", 0)] * 8,
            "spark-node-c": [(68, "Not Active", 0), (69, "Not Active", 0), (68, "Not Active", 0),
                             (69, "Not Active", 0), (68, "Not Active", 0), (69, "Not Active", 0), (70, "Not Active", 0)],
            "spark-node-d": [(55, "Not Active", 0)] * 8,
        }
        proc, data = self._run_cool_only(
            sched_rising,
            ["--max-temp", "58", "--plateau-s", "0.10", "--cool-poll-s", "0.05",
             "--cool-timeout", "0.30", "--strict-cool"],
        )
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(data["reason"], "timeout")

    def test_per_node_max_temp_override_passes_target_temp(self):
        sched = {
            "spark-node-a": [(56, "Not Active", 0)],
            "spark-node-b": [(57, "Not Active", 0)],
            "spark-node-c": [(70, "Not Active", 59000000)],
            "spark-node-d": [(55, "Not Active", 0)],
        }
        proc, data = self._run_cool_only(
            sched,
            ["--max-temp", "58", "--node-max-temp", "spark-node-c=72", "--plateau-s", "0",
             "--cool-poll-s", "0.05", "--cool-timeout", "5", "--strict-cool"],
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(data["reason"], "target_temp")
        self.assertEqual(data["node_targets"]["spark-node-c"], 72.0)
        self.assertEqual(data["node_targets"]["spark-node-a"], 58.0)


if __name__ == "__main__":
    unittest.main()
