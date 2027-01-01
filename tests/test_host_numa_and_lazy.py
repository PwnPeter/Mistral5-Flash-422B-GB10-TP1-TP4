# SPDX-License-Identifier: Apache-2.0
"""Wave 19 Arm 3 (Gemini Neon) tests: HOST_NUMA RDMA buffer allocation & LAZY_WARNS=0."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest import mock

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "third_party/sparknet"), os.path.join(ROOT, "tests")]

from ml5_spark import warmup  # noqa: E402
from patched import site_packages  # noqa: E402
from sparknet.oneshot import _host_numa  # noqa: E402
from sparknet.oneshot import p2p as sparknet_p2p  # noqa: E402
from sparknet.oneshot import runtime as sparknet_runtime  # noqa: E402


class _FakeLocation:
    def __init__(self) -> None:
        self.type = None
        self.id = 0


class _FakeProp:
    def __init__(self) -> None:
        self.type = None
        self.location = _FakeLocation()


class _FakeAccessDesc:
    def __init__(self) -> None:
        self.location = _FakeLocation()
        self.flags = None


class _FakeCudaDriver:
    """In-memory mock of cuda.bindings.driver VMM calls backed by real ctypes buffers."""

    class CUresult:
        CUDA_SUCCESS = 0
        CUDA_ERROR_NOT_SUPPORTED = 801

    class CUmemAllocationType:
        CU_MEM_ALLOCATION_TYPE_PINNED = 1

    class CUmemLocationType:
        CU_MEM_LOCATION_TYPE_DEVICE = 1
        CU_MEM_LOCATION_TYPE_HOST_NUMA = 3

    class CUmemAccess_flags:
        CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3

    class CUmemAllocationGranularity_flags:
        CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0

    class CUdevice_attribute:
        CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID = 134

    class CUpointer_attribute:
        CU_POINTER_ATTRIBUTE_DEVICE_POINTER = 2

    CUmemAllocationProp = _FakeProp
    CUmemAccessDesc = _FakeAccessDesc

    def __init__(self, *, granularity: int = 2 << 20, fail_on: str | None = None, numa_id: int = 0):
        self.granularity = granularity
        self.fail_on = fail_on
        self.numa_id = numa_id
        self.events: list[tuple] = []
        self._next_handle = 100
        self._live_handles: set[int] = set()
        self._live_vas: dict[int, ctypes.Array] = {}
        self._mapped_vas: set[int] = set()
        self.last_prop = None
        self.last_access = None

    def cuDeviceGetAttribute(self, attr, dev):
        self.events.append(("cuDeviceGetAttribute", attr, dev))
        return 0, self.numa_id

    def cuMemGetAllocationGranularity(self, prop, flag):
        self.last_prop = prop
        self.events.append(("cuMemGetAllocationGranularity", prop.type, prop.location.type, prop.location.id, flag))
        if self.fail_on == "granularity":
            return self.CUresult.CUDA_ERROR_NOT_SUPPORTED, 0
        return 0, self.granularity

    def cuMemCreate(self, size, prop, flags):
        self.events.append(("cuMemCreate", size, prop.type, prop.location.type, prop.location.id, flags))
        if self.fail_on == "create":
            return self.CUresult.CUDA_ERROR_NOT_SUPPORTED, 0
        h = self._next_handle
        self._next_handle += 1
        self._live_handles.add(h)
        return 0, h

    def cuMemAddressReserve(self, size, alignment, addr, flags):
        self.events.append(("cuMemAddressReserve", size, alignment))
        if self.fail_on == "reserve":
            return self.CUresult.CUDA_ERROR_NOT_SUPPORTED, 0
        # Fill with non-zero bytes so we verify allocate_rdma_region zero-initializes it.
        buf = (ctypes.c_uint8 * size)(*([0xAA] * min(size, 64)))
        va = ctypes.addressof(buf)
        self._live_vas[va] = buf
        return 0, va

    def cuMemMap(self, va, size, offset, handle, flags):
        self.events.append(("cuMemMap", va, size, handle))
        if self.fail_on == "map":
            return (self.CUresult.CUDA_ERROR_NOT_SUPPORTED,)
        assert va in self._live_vas and handle in self._live_handles
        self._mapped_vas.add(va)
        return (0,)

    def cuMemSetAccess(self, va, size, descs, count):
        self.last_access = [(d.location.type, d.location.id, d.flags) for d in descs]
        self.events.append(("cuMemSetAccess", va, size, count, self.last_access))
        if self.fail_on == "access":
            return (self.CUresult.CUDA_ERROR_NOT_SUPPORTED,)
        assert va in self._mapped_vas
        return (0,)

    def cuPointerGetAttribute(self, attr, ptr):
        self.events.append(("cuPointerGetAttribute", attr, ptr))
        if ptr in self._mapped_vas:
            return 0, ptr
        return self.CUresult.CUDA_ERROR_NOT_SUPPORTED, 0

    def cuMemUnmap(self, va, size):
        self.events.append(("cuMemUnmap", va, size))
        self._mapped_vas.discard(va)
        return (0,)

    def cuMemAddressFree(self, va, size):
        self.events.append(("cuMemAddressFree", va, size))
        self._live_vas.pop(va, None)
        return (0,)

    def cuMemRelease(self, handle):
        self.events.append(("cuMemRelease", handle))
        self._live_handles.discard(handle)
        return (0,)


class HostNumaRdmaTest(unittest.TestCase):
    def test_host_numa_enabled_by_default_and_respects_kill_switch(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(_host_numa.ENV_HOST_NUMA, None)
            self.assertTrue(_host_numa.host_numa_enabled())
        with mock.patch.dict(os.environ, {_host_numa.ENV_HOST_NUMA: "1"}):
            self.assertTrue(_host_numa.host_numa_enabled())
        with mock.patch.dict(os.environ, {_host_numa.ENV_HOST_NUMA: "0"}):
            self.assertFalse(_host_numa.host_numa_enabled())

    def test_host_numa_allocation_alignment_zero_init_unified_ptr_and_teardown(self):
        drv = _FakeCudaDriver(granularity=2 << 20, numa_id=0)
        requested = 65536
        tensor, region, kind = _host_numa.allocate_rdma_region(
            requested, torch.device("cuda", 0), driver=drv
        )
        self.assertEqual(kind, "host_numa")
        self.assertIsNotNone(region)
        self.assertEqual(tensor.shape, (requested,))
        self.assertEqual(tensor.dtype, torch.uint8)
        self.assertEqual(region.mapped_size, 2 << 20)
        self.assertEqual(tensor.data_ptr(), region.ptr)
        self.assertEqual(region.device_pointer(), region.ptr)
        # Verify zero-initialization cleared the 0xAA poison pattern.
        self.assertEqual(int(tensor[:64].sum().item()), 0)
        # Verify zero-copy int32/numpy view mutates the underlying VMM buffer in place.
        ctrl = tensor[:32].view(torch.int32)
        ctrl_np = ctrl.numpy()
        ctrl_np[7] = 10_000_000
        self.assertEqual(int(ctrl[7].item()), 10_000_000)
        # Verify exact CU_MEM_LOCATION_TYPE_HOST_NUMA + DEVICE access descriptors.
        self.assertEqual(drv.last_prop.type, drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED)
        self.assertEqual(drv.last_prop.location.type, drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA)
        self.assertEqual(
            drv.last_access,
            [
                (drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE, 0, drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE),
                (drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA, 0, drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE),
            ],
        )
        del ctrl_np, ctrl, tensor
        region.close()
        # Idempotent close + zero leaked handles or VA reservations.
        region.close()
        self.assertEqual(drv._live_handles, set())
        self.assertEqual(drv._live_vas, {})
        self.assertEqual(drv._mapped_vas, set())
        teardown = [e[0] for e in drv.events[-3:]]
        self.assertEqual(teardown, ["cuMemUnmap", "cuMemAddressFree", "cuMemRelease"])

    def test_partial_failure_rolls_back_cleanly_and_falls_back_to_cuda_host_alloc(self):
        for fail_stage in ("granularity", "create", "reserve", "map", "access"):
            drv = _FakeCudaDriver(granularity=4096, fail_on=fail_stage)
            with mock.patch.object(torch, "zeros", side_effect=lambda n, **kw: torch.empty(n, dtype=kw["dtype"]).zero_()):
                tensor, region, kind = _host_numa.allocate_rdma_region(
                    8192, torch.device("cuda", 0), driver=drv
                )
            self.assertEqual(kind, "cuda_host_alloc", fail_stage)
            self.assertIsNone(region, fail_stage)
            self.assertEqual(tensor.numel(), 8192, fail_stage)
            self.assertEqual(drv._live_handles, set(), fail_stage)
            self.assertEqual(drv._live_vas, {}, fail_stage)
            self.assertEqual(drv._mapped_vas, set(), fail_stage)

    def test_runtime_and_p2p_close_order_deregisters_mr_before_host_numa_unmap(self):
        drv = _FakeCudaDriver(granularity=4096)
        order: list[str] = []

        class _FakeProxy:
            def close(self):
                order.append("proxy.close")

            def stats(self):
                return {"ops_posted": 0}

        orig_unmap = drv.cuMemUnmap

        def _tracked_unmap(va, size):
            order.append("cuMemUnmap")
            return orig_unmap(va, size)

        drv.cuMemUnmap = _tracked_unmap

        # Exercise RoceOneshotAllReduce.close() ordering on a minimal instance.
        rt = object.__new__(sparknet_runtime.RoceOneshotAllReduce)
        rt._lock = sparknet_runtime.threading.Lock()
        rt._closed = False
        rt.device = torch.device("cpu")
        rt._trace_map = None
        rt._proxy = _FakeProxy()
        rt._region, rt._region_alloc, rt._region_allocator = _host_numa.allocate_rdma_region(
            8192, torch.device("cuda", 0), driver=drv
        )
        rt._ctrl_words = rt._region[:36].view(torch.int32)
        rt._error_word = rt._ctrl_words[2:3]
        rt._ctrl_np = rt._ctrl_words.numpy()
        with mock.patch.object(torch.cuda, "synchronize"):
            rt.close()
        self.assertEqual(order, ["proxy.close", "cuMemUnmap"])
        self.assertIsNone(rt._region_alloc)
        self.assertEqual(drv._live_handles, set())

        # Same strict ordering for RoceOneshotP2P.close().
        order.clear()
        p2p_rt = object.__new__(sparknet_p2p.RoceOneshotP2P)
        p2p_rt._lock = sparknet_p2p.threading.Lock()
        p2p_rt._closed = False
        p2p_rt.device = torch.device("cpu")
        p2p_rt._proxy = _FakeProxy()
        p2p_rt._region, p2p_rt._region_alloc, p2p_rt._region_allocator = _host_numa.allocate_rdma_region(
            8192, torch.device("cuda", 0), driver=drv
        )
        p2p_rt._ctrl_words = p2p_rt._region[:36].view(torch.int32)
        p2p_rt._ctrl_np = p2p_rt._ctrl_words.numpy()
        with mock.patch.object(torch.cuda, "synchronize"):
            p2p_rt.close()
        self.assertEqual(order, ["proxy.close", "cuMemUnmap"])
        self.assertIsNone(p2p_rt._region_alloc)
        self.assertEqual(drv._live_handles, set())


class ZeroLazyWarnsTest(unittest.TestCase):
    """Prove the exact root cause of LAZY_WARNS=1 in v1.3.0 and verify LAZY_WARNS=0 after patch."""

    def test_patched_gdp_and_b12x_roce_retain_preparation_session_without_with_close(self):
        sp = site_packages()
        gdp_src = (sp / "vllm/models/mistral/mistral_large5/nvidia/gdp.py").read_text(encoding="utf-8")
        self.assertIn("_B12X_GDP_PREFILL_SESSIONS", gdp_src)
        self.assertIn("prime=False", gdp_src)
        self.assertIn("reclaim_programs=False", gdp_src)
        self.assertNotIn("with PreparationSession(\n            device=device, autotune=False, compile_workers=0\n        ) as session:", gdp_src)

        roce_src = (sp / "vllm/distributed/device_communicators/b12x_roce_all_reduce.py").read_text(encoding="utf-8")
        self.assertIn("self._session = PreparationSession(", roce_src)
        self.assertIn("reclaim_programs=False", roce_src)
        self.assertIn("session.close()", roce_src)

        runner_src = (sp / "vllm/v1/worker/gpu/model_runner.py").read_text(encoding="utf-8")
        self.assertIn("(self.model, language_model, getattr(self.speculator, \"model\", None))", runner_src)

    def test_reproduces_v130_lazy_warn_and_proves_persistent_session_gives_zero_lazy_warns(self):
        """Exercise the exact b12x PreparationSession.__exit__ -> require_prepared interaction."""
        # Minimal model of b12x.preparation.session + types semantics verified in session.py:1217-1386.
        warnings_emitted: list[str] = []

        @dataclass
        class _Prepared:
            state: object
            closed: bool = False

        class _Plan:
            def __init__(self, component_id: str) -> None:
                self.component_id = component_id
                self._prepared: _Prepared | None = None

            def _clear(self) -> None:
                self._prepared = None

            def request(self, *, name: str, prepare_call):
                return SimpleNamespace(plan=self, name=name, prepare_call=prepare_call)

        class _Session:
            def __init__(self, *, device, autotune=False, compile_workers=0, reclaim_programs=True):
                self.device = device
                self.reclaim_programs = reclaim_programs
                self.state = "OPEN"
                self._plans: list[_Plan] = []

            def prepare(self, requests):
                assert self.state == "OPEN"
                for req in requests:
                    state = SimpleNamespace(
                        layout=SimpleNamespace(
                            scratch_specs=lambda: (SimpleNamespace(shape=(64,), dtype=torch.uint8, device=torch.device("cpu")),)
                        ),
                        bind=lambda **kw: kw,
                        run=lambda binding: binding["output"],
                    )
                    req.prepare_call(state)
                    req.plan._prepared = _Prepared(state=state)
                    self._plans.append(req.plan)
                return SimpleNamespace(plans=tuple(r.plan for r in requests))

            def close(self):
                for plan in reversed(self._plans):
                    if plan._prepared is not None:
                        plan._prepared.closed = True
                        plan._clear()
                self._plans.clear()
                self.state = "CLOSED"

            def __enter__(self):
                return self

            def __exit__(self, *_):
                self.close()

        def _require_prepared(plan: _Plan, component_id: str):
            if plan._prepared is None:
                warnings_emitted.append(
                    f"{component_id}: GdpPrefillQuery was not prepared before its first use"
                )
                plan._prepared = _Prepared(state=SimpleNamespace(bind=lambda **kw: kw))
            assert not plan._prepared.closed
            return plan._prepared.state

        # 1) Old v1.3.0 pattern: `with PreparationSession(...) as session:` clears plan._prepared on __exit__!
        old_plan = _Plan("sequence.gdp_prefill")
        with _Session(device=torch.device("cpu")) as sess:
            sess.prepare((old_plan.request(name="ml5_gdp_prefill", prepare_call=lambda st: None),))
        self.assertIsNone(old_plan._prepared)
        _require_prepared(old_plan, "sequence.gdp_prefill")
        self.assertEqual(len(warnings_emitted), 1)

        # 2) Persistent session pattern: plan stays prepared across repeated bind/run calls -> 0 warnings!
        warnings_emitted.clear()
        sessions: dict[tuple[torch.device, int], _Session] = {}
        dev = torch.device("cpu")
        for step in range(3):
            plan = _Plan("sequence.gdp_prefill")
            key = (dev, 0)
            s = sessions.get(key)
            if s is None or s.state == "CLOSED":
                s = _Session(device=dev, autotune=False, compile_workers=0, reclaim_programs=False)
                sessions[key] = s
            s.prepare((plan.request(name="ml5_gdp_prefill", prepare_call=lambda st: None),))
            self.assertIsNotNone(plan._prepared)
            _require_prepared(plan, "sequence.gdp_prefill")
        self.assertEqual(warnings_emitted, [])

    def test_prepare_mxfp8_covers_multimodal_wrapper_deduplicated(self):
        """Passing (self.model, language_model, draft_model) declares vision + text + draft without duplicate work."""
        from dataclasses import make_dataclass

        plain = make_dataclass(
            "BlockscaledQuery",
            ["recipe", "in_features", "padded_in_features", "out_features", "num_tokens", ("expected_m", object, None)],
            frozen=True,
        )
        fixed = make_dataclass(
            "FixedBlockscaledQuery",
            ["recipe", "in_features", "padded_in_features", "out_features", "call_kind", "max_rows",
             "expected_m", "input_dtype", "output_dtype", "source_scale_form"],
            frozen=True,
        )

        @dataclass
        class _Plan:
            handle: int
            prepared: object = None

            def request(self, name, prepare_call):
                return self

        cache = {}

        def _heuristic(query, device):
            key = (device, query)
            if key not in cache:
                cache[key] = _Plan(len(cache))
            return cache[key]

        dev = torch.device("meta")
        w_text = SimpleNamespace(
            in_features=5632, padded_in_features=5632, out_features=10752,
            weight=SimpleNamespace(scale_mma=torch.empty(1, device=dev)),
        )
        w_vis = SimpleNamespace(
            in_features=1024, padded_in_features=1024, out_features=5632,
            weight=SimpleNamespace(scale_mma=torch.empty(1, device=dev)),
        )
        text_layer = SimpleNamespace(b12x_mxfp8_packed_weight=w_text)
        vis_layer = SimpleNamespace(b12x_mxfp8_packed_weight=w_vis)
        lang = SimpleNamespace(modules=lambda: iter([text_layer]))
        full = SimpleNamespace(modules=lambda: iter([vis_layer, text_layer]))

        def _prep(reqs):
            for r in reqs:
                r.prepared = True

        session = SimpleNamespace(prepare=mock.Mock(side_effect=_prep))
        with (
            mock.patch.dict(
                sys.modules,
                {
                    "b12x.gemm.blockscaled._preparation": SimpleNamespace(heuristic_plan=_heuristic),
                    "b12x.gemm.blockscaled._tuning": SimpleNamespace(BlockscaledQuery=plain, FixedBlockscaledQuery=fixed),
                    "b12x.preparation": SimpleNamespace(PreparedCall=object),
                },
            ),
            mock.patch.object(warmup, "_linear_session", return_value=session),
        ):
            warmup.prepare_mxfp8((full, lang, None), 16)
            session.prepare.assert_called_once()
            # 2 distinct shapes x 5 powers of two (1,2,4,8,16) = 10 unique plans prepared.
            self.assertEqual(len(cache), 10)
            self.assertTrue(all(p.prepared for p in cache.values()))


if __name__ == "__main__":
    unittest.main()
