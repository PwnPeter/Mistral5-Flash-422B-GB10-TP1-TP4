"""CU_MEM_LOCATION_TYPE_HOST_NUMA RDMA collective region allocator for unified-memory GPUs.

On NVIDIA DGX Spark GB10 (SM 12.1a), pinned host memory from ``cudaHostAlloc``
reads at ~178.4 GB/s from GPU kernels, whereas CUDA VMM pinned allocations on
``CU_MEM_LOCATION_TYPE_HOST_NUMA`` (2 MiB granules mapped R/W to both the GPU
and host NUMA node at a single virtual address) read at full ~236.0 GB/s DRAM
bandwidth (+32%) while remaining directly RDMA-registrable by ConnectX-7
``ibv_reg_mr``.

Allocation and teardown sequence adapted from tu95/sparking (commit b3d2ecf7,
``engine/comm/ring.cpp``):

MIT License

Copyright (c) 2026 Andy Shu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
from typing import Any

import torch

logger = logging.getLogger(__name__)

# Default ON ("1"). Set SPARKNET_ROCE_HOST_NUMA=0 to force legacy cudaHostAlloc.
ENV_HOST_NUMA = "SPARKNET_ROCE_HOST_NUMA"


def host_numa_enabled() -> bool:
    """Return True unless explicitly disabled via ``SPARKNET_ROCE_HOST_NUMA=0``."""
    raw = os.getenv(ENV_HOST_NUMA)
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _cuda_ok(err: Any, driver: Any) -> bool:
    if isinstance(err, int):
        return err == 0
    ok = getattr(driver.CUresult, "CUDA_SUCCESS", 0)
    return err == ok or int(err) == 0


def _enum_val(driver: Any, enum_name: str, member: str) -> Any:
    enum_cls = getattr(driver, enum_name, None)
    if enum_cls is not None and hasattr(enum_cls, member):
        return getattr(enum_cls, member)
    if hasattr(driver, member):
        return getattr(driver, member)
    raise AttributeError(f"CUDA driver binding lacks {enum_name}.{member}")


def _resolve_host_numa_id(driver: Any, device_index: int) -> int:
    """Return the GPU's closest host NUMA node id, defaulting to 0 on single-socket hosts."""
    try:
        attr = _enum_val(driver, "CUdevice_attribute", "CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID")
        err, numa_id = driver.cuDeviceGetAttribute(attr, int(device_index))
        if _cuda_ok(err, driver) and int(numa_id) >= 0:
            return int(numa_id)
    except Exception:  # noqa: BLE001 - older drivers default to NUMA node 0
        pass
    return 0


class HostNumaRegion:
    """Owns a CUDA VMM ``CU_MEM_LOCATION_TYPE_HOST_NUMA`` allocation mapped to CPU + GPU.

    Callers MUST deregister any RDMA Memory Regions (``ibv_dereg_mr`` via
    ``proxy.close()``) and synchronize the GPU BEFORE calling ``close()``.
    """

    def __init__(
        self,
        *,
        driver: Any,
        va: int,
        mapped_size: int,
        requested_size: int,
        handle: Any,
        device_index: int,
        numa_id: int,
    ) -> None:
        self._driver = driver
        self._va = int(va)
        self._mapped_size = int(mapped_size)
        self._requested_size = int(requested_size)
        self._handle = handle
        self.device_index = int(device_index)
        self.numa_id = int(numa_id)
        self._closed = False
        # Zero-copy uint8 tensor backed directly by the unified VA.
        self._buf = (ctypes.c_uint8 * self._requested_size).from_address(self._va)
        self.tensor = torch.frombuffer(self._buf, dtype=torch.uint8)

    @property
    def ptr(self) -> int:
        return self._va

    @property
    def mapped_size(self) -> int:
        return self._mapped_size

    def device_pointer(self) -> int:
        """Verify and return the unified device pointer for this VMM allocation.

        Unlike ``cudaHostAlloc`` memory, ``cuMemCreate(HOST_NUMA)`` allocations
        are VMM-mapped at a single unified VA for both GPU and CPU; calling
        ``cudaHostGetDevicePointer`` on them is invalid. Query
        ``cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_DEVICE_POINTER)`` when
        available, falling back to the mapped VA guaranteed by
        ``cuMemSetAccess(CU_MEM_LOCATION_TYPE_DEVICE)``.
        """
        if self._closed:
            raise RuntimeError("HostNumaRegion is closed")
        driver = self._driver
        if hasattr(driver, "cuPointerGetAttribute"):
            try:
                attr = _enum_val(
                    driver, "CUpointer_attribute", "CU_POINTER_ATTRIBUTE_DEVICE_POINTER"
                )
                err, dev_ptr = driver.cuPointerGetAttribute(attr, self._va)
                if _cuda_ok(err, driver) and int(dev_ptr) != 0:
                    return int(dev_ptr)
            except Exception:  # noqa: BLE001 - some bindings differ on pointer-attribute signature
                pass
        return self._va

    def close(self) -> None:
        """Unmap, free VA reservation, and release the physical allocation handle."""
        if self._closed:
            return
        self._closed = True
        self.tensor = None
        self._buf = None
        driver = self._driver
        va, size, handle = self._va, self._mapped_size, self._handle
        self._va = 0
        self._handle = None
        with contextlib.suppress(Exception):
            driver.cuMemUnmap(va, size)
        with contextlib.suppress(Exception):
            driver.cuMemAddressFree(va, size)
        with contextlib.suppress(Exception):
            driver.cuMemRelease(handle)

    def __del__(self) -> None:  # pragma: no cover - defensive teardown
        with contextlib.suppress(Exception):
            self.close()


def _try_alloc_host_numa(
    nbytes: int,
    device_index: int,
    *,
    driver: Any | None = None,
) -> HostNumaRegion | None:
    """Attempt ``cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA)``; return None if unsupported."""
    if driver is None:
        try:
            from cuda.bindings import driver as cu_driver
        except Exception:  # noqa: BLE001
            return None
        driver = cu_driver

    pinned_type = _enum_val(driver, "CUmemAllocationType", "CU_MEM_ALLOCATION_TYPE_PINNED")
    loc_host_numa = _enum_val(driver, "CUmemLocationType", "CU_MEM_LOCATION_TYPE_HOST_NUMA")
    loc_device = _enum_val(driver, "CUmemLocationType", "CU_MEM_LOCATION_TYPE_DEVICE")
    prot_rw = _enum_val(driver, "CUmemAccess_flags", "CU_MEM_ACCESS_FLAGS_PROT_READWRITE")
    gran_min = _enum_val(
        driver,
        "CUmemAllocationGranularity_flags",
        "CU_MEM_ALLOC_GRANULARITY_MINIMUM",
    )

    numa_id = _resolve_host_numa_id(driver, device_index)
    prop = driver.CUmemAllocationProp()
    prop.type = pinned_type
    prop.location.type = loc_host_numa
    prop.location.id = numa_id

    err, gran = driver.cuMemGetAllocationGranularity(prop, gran_min)
    if not _cuda_ok(err, driver) or int(gran) <= 0:
        logger.debug("HOST_NUMA cuMemGetAllocationGranularity unavailable: %s", err)
        return None
    gran_i = int(gran)
    mapped_size = ((int(nbytes) + gran_i - 1) // gran_i) * gran_i

    err, handle = driver.cuMemCreate(mapped_size, prop, 0)
    if not _cuda_ok(err, driver):
        logger.debug("HOST_NUMA cuMemCreate(%d) unavailable: %s", mapped_size, err)
        return None

    va = 0
    mapped = False
    try:
        err, va_raw = driver.cuMemAddressReserve(mapped_size, gran_i, 0, 0)
        if not _cuda_ok(err, driver) or int(va_raw) == 0:
            raise RuntimeError(f"cuMemAddressReserve failed: {err}")
        va = int(va_raw)

        (err,) = driver.cuMemMap(va, mapped_size, 0, handle, 0)
        if not _cuda_ok(err, driver):
            raise RuntimeError(f"cuMemMap failed: {err}")
        mapped = True

        acc_dev = driver.CUmemAccessDesc()
        acc_dev.location.type = loc_device
        acc_dev.location.id = int(device_index)
        acc_dev.flags = prot_rw

        acc_host = driver.CUmemAccessDesc()
        acc_host.location.type = loc_host_numa
        acc_host.location.id = numa_id
        acc_host.flags = prot_rw

        (err,) = driver.cuMemSetAccess(va, mapped_size, [acc_dev, acc_host], 2)
        if not _cuda_ok(err, driver):
            raise RuntimeError(f"cuMemSetAccess failed: {err}")

        ctypes.memset(va, 0, mapped_size)
        return HostNumaRegion(
            driver=driver,
            va=va,
            mapped_size=mapped_size,
            requested_size=int(nbytes),
            handle=handle,
            device_index=device_index,
            numa_id=numa_id,
        )
    except Exception as exc:  # noqa: BLE001 - clean reverse-order rollback before fallback
        logger.warning(
            "HOST_NUMA RDMA buffer setup failed (%s); falling back to cudaHostAlloc", exc
        )
        if mapped:
            with contextlib.suppress(Exception):
                driver.cuMemUnmap(va, mapped_size)
        if va:
            with contextlib.suppress(Exception):
                driver.cuMemAddressFree(va, mapped_size)
        with contextlib.suppress(Exception):
            driver.cuMemRelease(handle)
        return None


def allocate_rdma_region(
    nbytes: int,
    device: torch.device,
    *,
    driver: Any | None = None,
) -> tuple[torch.Tensor, HostNumaRegion | None, str]:
    """Allocate a zero-initialized unified RDMA collective region.

    Returns ``(tensor, host_numa_region_or_none, allocator_name)`` where
    ``allocator_name`` is ``"host_numa"`` when ``CU_MEM_LOCATION_TYPE_HOST_NUMA``
    is active or ``"cuda_host_alloc"`` when falling back to ``torch.zeros(..., pin_memory=True)``.
    """
    if host_numa_enabled():
        is_integrated = True
        if driver is None:
            try:
                props = torch.cuda.get_device_properties(device)
                is_integrated = bool(getattr(props, "is_integrated", False))
            except Exception:  # noqa: BLE001
                is_integrated = False
        if is_integrated:
            dev_idx = 0 if device.index is None else int(device.index)
            region = _try_alloc_host_numa(int(nbytes), dev_idx, driver=driver)
            if region is not None:
                return region.tensor, region, "host_numa"
    tensor = torch.zeros(int(nbytes), dtype=torch.uint8, pin_memory=True)
    return tensor, None, "cuda_host_alloc"


__all__ = [
    "ENV_HOST_NUMA",
    "HostNumaRegion",
    "allocate_rdma_region",
    "host_numa_enabled",
]
