# SPDX-License-Identifier: Apache-2.0
"""
ISP device contract shared by the emulated and NVMe backends.

``IspDevice`` exposes one submission model for both storage (blob
write/read over NAND pages) and compute (program execution). All tasks
are asynchronous: ``submit_*`` validates synchronously and returns a
task id; ``query_*`` returns ``None`` until the task completes.
"""

# Standard
from abc import ABC, abstractmethod

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.program import Op
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import (
    DeviceCaps,
    IspError,
    Status,
)

LoadedProgram = tuple[int, list[Op]]
"""Parsed form of a loaded program: (num_ranges, ops)."""


class PageAllocator:
    """First-fit page allocator over a flat NAND address space.

    Free space is tracked as merged ``[start, end)`` LBA intervals, so
    an unbounded (or huge) address space costs memory proportional to
    fragmentation, not capacity. Raises
    ``IspError(RESOURCE_EXHAUSTED)`` when out of space and rejects
    frees of unknown or double-freed ranges so accounting bugs surface
    immediately.
    """

    def __init__(self, page_size: int, total_pages: int) -> None:
        """
        Args:
            page_size: NAND page size in bytes.
            total_pages: Total allocatable pages (may be huge).
        """
        self.page_size = page_size
        self.total_pages = total_pages
        # Merged free intervals; ordered by start.
        self._free: list[list[int]] = [[0, total_pages]] if total_pages > 0 else []
        self._allocated: dict[int, int] = {}  # lba -> count

    def alloc_pages(self, count: int) -> int:
        """Allocate ``count`` contiguous pages.

        Args:
            count: Number of pages, >= 1.

        Returns:
            The base LBA.

        Raises:
            IspError: RESOURCE_EXHAUSTED if no contiguous window fits,
                or INVALID_RANGE for a non-positive count.
        """
        if count <= 0:
            raise IspError(Status.INVALID_RANGE, f"bad page count {count}")
        for i, (start, end) in enumerate(self._free):
            if end - start >= count:
                lba = start
                if end - start == count:
                    del self._free[i]
                else:
                    self._free[i] = [start + count, end]
                self._allocated[lba] = count
                return lba
        raise IspError(
            Status.RESOURCE_EXHAUSTED,
            f"need {count} contiguous pages, none free",
        )

    def free_pages(self, lba: int, count: int) -> None:
        """Free a previously allocated window.

        Args:
            lba: Base LBA returned by ``alloc_pages``.
            count: The same count passed at allocation.

        Raises:
            IspError: INVALID_RANGE when the window is unknown or
                already freed.
        """
        if self._allocated.get(lba) != count:
            raise IspError(
                Status.INVALID_RANGE, f"free of unallocated window lba={lba}"
            )
        del self._allocated[lba]
        start, end = lba, lba + count
        merged: list[list[int]] = []
        placed = False
        for s, e in self._free:
            if e < start or s > end:
                if s > end and not placed:
                    merged.append([start, end])
                    placed = True
                merged.append([s, e])
            else:
                start, end = min(s, start), max(e, end)
        if not placed:
            merged.append([start, end])
        self._free = merged


class IspDevice(ABC):
    """Abstract SIMT SSD device: storage + generic program offload.

    Implementations must be thread-safe: ``submit_*`` may be called
    from the L2 adapter's controller threads while a worker completes
    tasks.
    """

    @abstractmethod
    def caps(self) -> DeviceCaps:
        """Return the device capability report."""
        pass

    @abstractmethod
    def load_program(self, blob: bytes) -> int:
        """Load and parse a program blob.

        Args:
            blob: Program descriptor produced by ``encode_program``.

        Returns:
            A device-assigned program id.

        Raises:
            IspError: INVALID_PROGRAM / PROGRAM_TOO_LARGE.
        """
        pass

    @abstractmethod
    def activate_program(self, program_id: int) -> None:
        """Validate and activate a loaded program.

        Args:
            program_id: Id returned by ``load_program``.

        Raises:
            IspError: INVALID_PROGRAM when unknown.
        """
        pass

    @abstractmethod
    def delete_program(self, program_id: int) -> None:
        """Delete a program and release its device resources.

        Args:
            program_id: Id returned by ``load_program``.

        Raises:
            IspError: INVALID_PROGRAM when unknown.
        """
        pass

    @abstractmethod
    def submit_execute(self, program_id: int, ranges: list) -> int:
        """Submit a program execution.

        Args:
            program_id: Activated program id.
            ranges: Operand descriptors; HOST_DMA WRITE ranges must
                carry a ``handle`` the device writes results into.

        Returns:
            Task id for ``query_execute``.

        Raises:
            IspError: INVALID_PROGRAM / INVALID_RANGE on validation
                failure (synchronous, before enqueueing).
        """
        pass

    @abstractmethod
    def query_execute(self, task_id: int) -> Status | None:
        """Return the task status, or ``None`` while still running.

        The result is consumed once per task; pollers must stop asking
        once a status is returned.
        """
        pass

    @abstractmethod
    def wait_task(self, task_id: int, timeout_s: float = 30.0) -> Status:
        """Block until a task completes and return its status.

        Args:
            task_id: Id from any ``submit_*`` call.
            timeout_s: Max seconds to wait.

        Returns:
            The final status.

        Raises:
            TimeoutError: If the task does not complete in time.
        """
        pass

    @abstractmethod
    def alloc_pages(self, count: int) -> int:
        """Allocate ``count`` NAND pages; returns the base LBA."""
        pass

    @abstractmethod
    def free_pages(self, lba: int, count: int) -> None:
        """Free a window allocated by ``alloc_pages``."""
        pass

    @abstractmethod
    def submit_write(self, lba: int, data: bytes) -> int:
        """Submit a blob write at byte offset ``lba * page_size``.

        Args:
            lba: Base page (byte offset = lba * page_size).
            data: Payload; length may be unaligned to the page.

        Returns:
            Task id for ``query_write``.
        """
        pass

    @abstractmethod
    def query_write(self, task_id: int) -> Status | None:
        """Return the write task status, or ``None`` while running."""
        pass

    @abstractmethod
    def submit_read(self, lba: int, length: int, out: memoryview) -> int:
        """Submit a blob read into a host buffer.

        Args:
            lba: Base page (byte offset = lba * page_size).
            length: Number of bytes to read.
            out: Destination buffer of at least ``length`` bytes.

        Returns:
            Task id for ``query_read``.
        """
        pass

    @abstractmethod
    def query_read(self, task_id: int) -> Status | None:
        """Return the read task status, or ``None`` while running."""
        pass

    @abstractmethod
    def counters(self) -> dict[str, int]:
        """Return a snapshot of device traffic counters."""
        pass

    @abstractmethod
    def close(self) -> None:
        """Release all device resources; the device is unusable after."""
        pass
