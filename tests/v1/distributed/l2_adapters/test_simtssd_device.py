# SPDX-License-Identifier: Apache-2.0
"""Tests for the ISP device contract and page allocator."""

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.device import IspDevice, PageAllocator
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import IspError, Status


class TestPageAllocator:
    def test_alloc_and_free_reuse(self) -> None:
        alloc = PageAllocator(page_size=16, total_pages=4)
        lba0 = alloc.alloc_pages(2)
        lba1 = alloc.alloc_pages(1)
        assert (lba0, lba1) == (0, 2)
        alloc.free_pages(lba0, 2)
        assert alloc.alloc_pages(2) == 0

    def test_exhaustion_raises(self) -> None:
        alloc = PageAllocator(page_size=16, total_pages=2)
        alloc.alloc_pages(2)
        with pytest.raises(IspError) as exc:
            alloc.alloc_pages(1)
        assert exc.value.status == Status.RESOURCE_EXHAUSTED

    def test_free_rejects_unknown_range(self) -> None:
        alloc = PageAllocator(page_size=16, total_pages=4)
        with pytest.raises(IspError):
            alloc.free_pages(lba=3, count=2)  # never allocated

    def test_double_free_rejected(self) -> None:
        alloc = PageAllocator(page_size=16, total_pages=4)
        lba = alloc.alloc_pages(1)
        alloc.free_pages(lba, 1)
        with pytest.raises(IspError):
            alloc.free_pages(lba, 1)


class TestIspDeviceAbstract:
    def test_cannot_instantiate_base(self) -> None:
        with pytest.raises(TypeError):
            IspDevice()  # type: ignore[abstract]
