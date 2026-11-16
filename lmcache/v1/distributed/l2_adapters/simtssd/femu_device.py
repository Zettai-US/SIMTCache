# SPDX-License-Identifier: Apache-2.0
"""FEMU SLM storage and CP attention over Linux NVMe passthrough.

One device instance exclusively owns the configured SLM namespace and CP
program slots 2..15. Commands complete synchronously under a lock; the
IspDevice completion API consumes each successful task exactly once.
"""

# Standard
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import cast
import ctypes
import fcntl
import math
import os
import struct
import threading

# Third Party
from typing_extensions import Buffer
import torch

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.device import IspDevice, PageAllocator
from lmcache.v1.distributed.l2_adapters.simtssd.nvme_device import (
    NVME_IOCTL_ADMIN_CMD,
    NVME_IOCTL_IO_CMD,
    NvmePassthruCmd,
)
from lmcache.v1.distributed.l2_adapters.simtssd.program import OpFlags, decode_program
from lmcache.v1.distributed.l2_adapters.simtssd.programs.fused_attn import (
    build_fused_attn_prefill,
)
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import (
    DeviceCaps,
    IspError,
    MemoryRange,
    RangeFlags,
    RangeKind,
    Status,
)

_PAGE_SIZE = 4096
_TRANSFER_BYTES = 4096  # Below FEMU's default MDTS; SLM requires dword alignment.
_PROGRAM = b"libsimtssd_fused.so\0simtssd_fused_main\0"


def _host_view(r: MemoryRange) -> memoryview:
    """Validate and expose a CPU operand's raw bytes.

    Args:
        r: HOST_DMA descriptor with a contiguous tensor or buffer handle.

    Returns:
        A byte view of exactly the descriptor's length.

    Raises:
        IspError: INVALID_RANGE for incompatible or missing storage.
    """
    handle = r.handle
    if isinstance(handle, torch.Tensor):
        if handle.device.type != "cpu" or not handle.is_contiguous():
            raise IspError(
                Status.INVALID_RANGE, "FEMU requires contiguous CPU operands"
            )
        handle = handle.detach().numpy()
    if not isinstance(handle, Buffer):
        raise IspError(Status.INVALID_RANGE, "operand must expose a byte buffer")
    try:
        view = memoryview(handle).cast("B")
    except (TypeError, ValueError) as exc:
        raise IspError(
            Status.INVALID_RANGE, "operand needs a contiguous buffer"
        ) from exc
    if len(view) != r.length or (r.dir_.value & 2 and view.readonly):
        raise IspError(Status.INVALID_RANGE, "operand length or writeability mismatch")
    return view


@dataclass(frozen=True)
class FemuDeviceConfig:
    """Guest namespace paths and exclusive storage budget.

    Args:
        dev_path: SLM generic character node, resolved by its namespace ID.
        compute_path: CP generic character node on the same FEMU controller.
        capacity_bytes: Storage plus temporary execution staging budget; must
            not exceed the SLM Identify capacity or the 32-bit CP range length.
    """

    dev_path: str
    compute_path: str
    capacity_bytes: int


class FemuIspDevice(IspDevice):
    """SIMTCache device backed by FEMU's SLM/CP command sets.

    Supports the standard FP32 fused prefill/decode program only. Host operands
    use CPU buffers, while KV offsets and indirect page tables address SLM.
    The host GPU server chooses hetGPU independently of guest configuration.
    """

    def __init__(self, config: FemuDeviceConfig) -> None:
        """Open and identify SLM/CP; register execution memory on first use.

        Args:
            config: Paths and storage budget for one FEMU controller.

        Raises:
            IspError: INVALID_RANGE for invalid capacity; DEVICE_ERROR for
                namespace, ioctl or registration failures.
            OSError: If a namespace cannot be opened.
        """
        if not _PAGE_SIZE <= config.capacity_bytes <= 0xFFFFFFFF:
            raise IspError(Status.INVALID_RANGE, "FEMU capacity must fit a CP range")
        self._lock = threading.RLock()
        self._closed = False
        self._programs: dict[int, bytes] = {}
        self._active: set[int] = set()
        self._tasks: dict[int, Status] = {}
        self._next_task = 0
        self._capacity = config.capacity_bytes // _PAGE_SIZE * _PAGE_SIZE
        self._rsid = 0
        self._registered_bytes = 0
        self._allocator = PageAllocator(_PAGE_SIZE, self._capacity // _PAGE_SIZE)
        self._traffic = {
            "slm_read_bytes": 0,
            "slm_write_bytes": 0,
            "executes": 0,
            "cp_range_bytes": 0,
            "cp_mrs_registrations": 0,
        }
        with ExitStack() as resources:
            self._slm_fd = os.open(config.dev_path, os.O_RDWR)
            resources.callback(os.close, self._slm_fd)
            self._cp_fd = os.open(config.compute_path, os.O_RDWR)
            resources.callback(os.close, self._cp_fd)
            self._slm_nsid = fcntl.ioctl(self._slm_fd, 0x4E40)
            self._cp_nsid = fcntl.ioctl(self._cp_fd, 0x4E40)
            capacity = struct.unpack_from(
                "<Q", self._identify(self._slm_fd, self._slm_nsid, 3)
            )[0]
            self._identify(self._cp_fd, self._cp_nsid, 4)
            if self._capacity > capacity:
                raise IspError(
                    Status.INVALID_RANGE, "configured capacity exceeds FEMU SLM"
                )
            self._resources = resources.pop_all()

    def caps(self) -> DeviceCaps:
        """Return the supported functional geometry; NAND timing is not modeled."""
        return DeviceCaps(1, 1, _PAGE_SIZE, 0, self._capacity, 0, 13, 6, 206)

    def load_program(self, blob: bytes) -> int:
        """Load the shared FEMU attention plugin into a free CP slot.

        Args:
            blob: Standard fused-prefill/decode descriptor.

        Returns:
            CP program index, from 2 through 15.

        Raises:
            IspError: INVALID_PROGRAM for unsupported operations,
                RESOURCE_EXHAUSTED when all slots are owned, DEVICE_ERROR
                on a controller failure.
        """
        try:
            count, ops = decode_program(blob)
        except ValueError as exc:
            raise IspError(Status.INVALID_PROGRAM, str(exc)) from exc
        if count != 13 or len(ops) != 6:
            raise IspError(Status.INVALID_PROGRAM, "FEMU supports fused attention only")
        multi = bool(ops[3].flags & OpFlags.MULTI_CHANNEL)
        _, expected = decode_program(
            build_fused_attn_prefill(1, 1, 1, 0, 1, multi).blob
        )
        normalized = list(ops)
        normalized[2] = replace(normalized[2], param=1.0)
        if normalized != expected:
            raise IspError(Status.INVALID_PROGRAM, "unsupported FEMU program wiring")
        with self._lock:
            self._require_open()
            pid = next((p for p in range(2, 16) if p not in self._programs), None)
            if pid is None:
                raise IspError(Status.RESOURCE_EXHAUSTED, "no free FEMU CP slots")
            data = bytearray(_PROGRAM + bytes(-len(_PROGRAM) % 4))
            self._command(
                self._cp_fd,
                NVME_IOCTL_ADMIN_CMD,
                NvmePassthruCmd(
                    opcode=0x85,
                    nsid=self._cp_nsid,
                    cdw10=pid | (0xC3 << 16),
                    cdw11=len(_PROGRAM),
                    cdw14=len(data),
                ),
                data,
            )
            self._programs[pid] = blob
            return pid

    def activate_program(self, program_id: int) -> None:
        """Activate a loaded program; unknown IDs raise INVALID_PROGRAM."""
        with self._lock:
            self._require_program(program_id)
            self._command(
                self._cp_fd,
                NVME_IOCTL_ADMIN_CMD,
                NvmePassthruCmd(
                    opcode=0x88,
                    nsid=self._cp_nsid,
                    cdw10=program_id | (1 << 16),
                ),
            )
            self._active.add(program_id)

    def delete_program(self, program_id: int) -> None:
        """Unload a loaded program; unknown IDs raise INVALID_PROGRAM."""
        with self._lock:
            self._require_program(program_id)
            self._command(
                self._cp_fd,
                NVME_IOCTL_ADMIN_CMD,
                NvmePassthruCmd(
                    opcode=0x85,
                    nsid=self._cp_nsid,
                    cdw10=program_id | (1 << 24),
                ),
            )
            del self._programs[program_id]
            self._active.discard(program_id)

    def alloc_pages(self, count: int) -> int:
        """Allocate exclusive SLM pages, also used for temporary operand staging."""
        with self._lock:
            self._require_open()
            return self._allocator.alloc_pages(count)

    def free_pages(self, lba: int, count: int) -> None:
        """Free a previously allocated SLM window; invalid frees are rejected."""
        with self._lock:
            self._require_open()
            self._allocator.free_pages(lba, count)

    def submit_write(self, lba: int, data: bytes) -> int:
        """Write a blob at an allocated page, padding its final SLM dword.

        Args:
            lba: Base page returned by alloc_pages.
            data: Payload; the final page belongs exclusively to the caller.

        Returns:
            An already-completed, consumable task ID.

        Raises:
            IspError: INVALID_RANGE outside capacity, DEVICE_ERROR on I/O.
        """
        with self._lock:
            self._write(lba * _PAGE_SIZE, data)
            return self._complete()

    def submit_read(self, lba: int, length: int, out: memoryview) -> int:
        """Read a blob into a writable contiguous buffer.

        Args:
            lba: Base SLM page.
            length: Requested byte count, including non-dword-aligned tails.
            out: Writable destination of at least length bytes.

        Returns:
            An already-completed, consumable task ID.

        Raises:
            IspError: INVALID_RANGE for an invalid buffer/range or DEVICE_ERROR.
        """
        try:
            view = out.cast("B")
        except (TypeError, ValueError) as exc:
            raise IspError(
                Status.INVALID_RANGE, "read buffer must be contiguous"
            ) from exc
        if view.readonly or len(view) < length:
            raise IspError(Status.INVALID_RANGE, "invalid read destination")
        with self._lock:
            view[:length] = self._read(lba * _PAGE_SIZE, length)
            return self._complete()

    def submit_execute(self, program_id: int, ranges: list[MemoryRange]) -> int:
        """Stage CPU operands and execute attention over the existing SLM KV.

        Args:
            program_id: Activated fused program ID.
            ranges: Standard 13 operands; indirect KV handles are lists of
                absolute SLM byte offsets, or addr points to an existing table.

        Returns:
            An already-completed, consumable task ID after output is copied.

        Note:
            CP snapshots only the page-rounded SLM prefix through the highest
            referenced KV, page-table or staging byte. Identical prefix lengths
            reuse the registration; resident page tables are read to bound it.

        Raises:
            IspError: INVALID_PROGRAM, INVALID_RANGE, RESOURCE_EXHAUSTED or
                DEVICE_ERROR. Temporary staging pages are freed on failure.
        """
        with self._lock:
            self._require_program(program_id)
            if program_id not in self._active:
                raise IspError(Status.INVALID_PROGRAM, "program is not activated")
            if (
                len(ranges) != 13
                or len(ranges[0].dims) != 3
                or len(ranges[2].dims) != 3
                or len(ranges[5].dims) != 1
            ):
                raise IspError(Status.INVALID_RANGE, "expected 13 fused operands")
            h, ctx, d = ranges[0].dims
            hkvd, nq = ranges[5].dims[0], ranges[2].dims[1] - ranges[5].dims[0]
            if min(h, ctx, d) <= 0 or min(hkvd, nq) < 0 or hkvd > ctx or hkvd + nq == 0:
                raise IspError(Status.INVALID_RANGE, "invalid attention geometry")
            _, ops = decode_program(self._programs[program_id])
            multi = bool(ops[3].flags & OpFlags.MULTI_CHANNEL)
            spec = build_fused_attn_prefill(h, d, ctx, hkvd, nq, multi)
            if spec.blob != self._programs[program_id]:
                raise IspError(
                    Status.INVALID_PROGRAM,
                    "program scale does not match head dimension",
                )
            for r, rs in zip(ranges, spec.range_specs, strict=True):
                if r.kind != rs.kind or r.dtype != rs.dtype or r.dims != rs.shape:
                    raise IspError(
                        Status.INVALID_RANGE, f"invalid {rs.name} descriptor"
                    )
                if (
                    r.kind != RangeKind.DEV_DRAM
                    and r.length != math.prod(rs.shape) * rs.dtype.itemsize
                ):
                    raise IspError(Status.INVALID_RANGE, f"invalid {rs.name} length")
            wire = [replace(r, handle=None) for r in ranges]
            staging = bytearray(13 * 64)
            staged: list[int] = []
            views: dict[int, memoryview] = {}
            for i, r in enumerate(ranges):
                payload: bytes | memoryview
                if r.kind == RangeKind.HOST_DMA:
                    views[i] = _host_view(r)
                    payload = views[i] if i != 12 else bytes(r.length)
                elif r.flags == RangeFlags.PAGE_INDIRECT and r.handle is not None:
                    if not isinstance(r.handle, list) or r.page_bytes <= 0:
                        raise IspError(
                            Status.INVALID_RANGE, "page table must be a list of offsets"
                        )
                    pages = (r.length + r.page_bytes - 1) // r.page_bytes
                    if len(r.handle) != pages or any(
                        not isinstance(x, int) or x < 0 or x >= self._capacity
                        for x in r.handle
                    ):
                        raise IspError(Status.INVALID_RANGE, "invalid page table")
                    payload = struct.pack(f"<{pages}Q", *r.handle)
                else:
                    continue
                staging.extend(bytes(-len(staging) % 8))
                wire[i].addr = len(staging)
                staging.extend(payload)
                staged.append(i)
            if 12 not in views:
                raise IspError(Status.INVALID_RANGE, "output must be HOST_DMA")
            pages = (len(staging) + _PAGE_SIZE - 1) // _PAGE_SIZE
            lba = self._allocator.alloc_pages(pages)
            base = lba * _PAGE_SIZE
            try:
                end = max(base + len(staging), self._kv_end(ranges[:2]))
                self._register_mrs((end + _PAGE_SIZE - 1) // _PAGE_SIZE * _PAGE_SIZE)
                for i in staged:
                    wire[i].addr += base
                staging[: 13 * 64] = b"".join(r.pack() for r in wire)
                self._write(base, staging)
                result = self._command(
                    self._cp_fd,
                    NVME_IOCTL_IO_CMD,
                    NvmePassthruCmd(
                        opcode=0x01,
                        nsid=self._cp_nsid,
                        cdw2=program_id | (self._rsid << 16),
                        cdw12=base,
                    ),
                )
                if result:
                    raise IspError(
                        Status.DEVICE_ERROR, f"FEMU program returned {result:#x}"
                    )
                views[12][:] = self._read(wire[12].addr, wire[12].length)
                self._traffic["executes"] += 1
                self._traffic["cp_range_bytes"] += self._registered_bytes
                return self._complete()
            finally:
                self._allocator.free_pages(lba, pages)

    def query_execute(self, task_id: int) -> Status | None:
        """Consume one completion; unknown or consumed IDs return None."""
        with self._lock:
            return self._tasks.pop(task_id, None)

    def query_write(self, task_id: int) -> Status | None:
        """Consume one write completion, or return None if already consumed."""
        return self.query_execute(task_id)

    def query_read(self, task_id: int) -> Status | None:
        """Consume one read completion, or return None if already consumed."""
        return self.query_execute(task_id)

    def wait_task(self, task_id: int, timeout_s: float = 30.0) -> Status:
        """Consume a synchronous completion; unknown IDs raise ValueError.

        Args:
            task_id: ID returned by a successful submit call.
            timeout_s: Unused because submit completes synchronously; ioctl
                timeouts are fixed at 30 seconds.

        Returns:
            Status.OK on successful consumption.
        """
        status = self.query_execute(task_id)
        if status is None:
            raise ValueError(f"unknown or consumed task {task_id}")
        return status

    def counters(self) -> dict[str, int]:
        """Return SLM bytes, successful executions and CP registration traffic.

        cp_range_bytes sums registered bytes over successful executions. FEMU
        snapshots this span twice and scans it for changes; this is not physical
        CXL traffic. cp_mrs_registrations counts successful MRS creations.
        """
        with self._lock:
            return dict(self._traffic)

    def close(self) -> None:
        """Unload owned programs, unregister the MRS and close both descriptors."""
        with self._lock:
            if self._closed:
                return
            try:
                with ExitStack() as cleanup:
                    cleanup.callback(self._resources.close)
                    cleanup.callback(self._unregister_mrs)
                    for pid in list(self._programs):
                        cleanup.callback(self.delete_program, pid)
            finally:
                self._closed = True
                self._tasks.clear()

    def _kv_end(self, ranges: list[MemoryRange]) -> int:
        """Find the exclusive SLM end of KV, including any resident page table."""
        end = 0
        for r in ranges:
            if not r.flags:
                spans = [(r.addr, r.length)]
            elif r.flags == RangeFlags.PAGE_INDIRECT and r.page_bytes > 0:
                pages = (r.length + r.page_bytes - 1) // r.page_bytes
                offsets: tuple[int, ...] | list[int]
                if r.handle is None:
                    raw = self._read(r.addr, pages * 8)
                    offsets = struct.unpack(f"<{pages}Q", raw)
                    spans = [(r.addr, pages * 8)]
                else:
                    offsets = cast(list[int], r.handle)
                    spans = []
                spans.extend(
                    (offset, min(r.page_bytes, r.length - i * r.page_bytes))
                    for i, offset in enumerate(offsets)
                )
            else:
                raise IspError(Status.INVALID_RANGE, "invalid KV page descriptor")
            for offset, length in spans:
                if offset < 0 or offset > self._capacity - length:
                    raise IspError(Status.INVALID_RANGE, "KV window outside SLM")
                end = max(end, offset + length)
        return end

    def _unregister_mrs(self) -> None:
        if self._rsid:
            self._command(
                self._cp_fd,
                NVME_IOCTL_ADMIN_CMD,
                NvmePassthruCmd(
                    opcode=0x89, nsid=self._cp_nsid, cdw10=1 | (self._rsid << 16)
                ),
            )
            self._rsid = 0
            self._registered_bytes = 0

    def _register_mrs(self, length: int) -> None:
        # CP copies and scans the entire MRS. Excluding unused capacity matters
        # more than page-table size for small resident 16-token-page workloads.
        if length == self._registered_bytes:
            return
        self._unregister_mrs()
        mr = bytearray(struct.pack("<IIQ16x", self._slm_nsid, length, 0))
        self._rsid = self._command(
            self._cp_fd,
            NVME_IOCTL_ADMIN_CMD,
            NvmePassthruCmd(opcode=0x89, nsid=self._cp_nsid, cdw11=1),
            mr,
        )
        self._registered_bytes = length
        self._traffic["cp_mrs_registrations"] += 1

    def _require_open(self) -> None:
        if self._closed:
            raise IspError(Status.DEVICE_ERROR, "FEMU device is closed")

    def _require_program(self, pid: int) -> None:
        self._require_open()
        if pid not in self._programs:
            raise IspError(Status.INVALID_PROGRAM, f"unknown program {pid}")

    def _complete(self) -> int:
        tid = self._next_task
        self._next_task += 1
        self._tasks[tid] = Status.OK
        return tid

    def _identify(self, fd: int, nsid: int, csi: int) -> bytearray:
        data = bytearray(4096)
        self._command(
            fd,
            NVME_IOCTL_ADMIN_CMD,
            NvmePassthruCmd(opcode=0x06, nsid=nsid, cdw10=5, cdw11=csi << 24),
            data,
        )
        return data

    def _command(
        self, fd: int, request: int, cmd: NvmePassthruCmd, data: bytearray | None = None
    ) -> int:
        self._require_open()
        if data is not None:
            buf = (ctypes.c_char * len(data)).from_buffer(data)
            cmd.addr, cmd.data_len = ctypes.addressof(buf), len(data)
        cmd.timeout_ms = 30000
        try:
            rc = fcntl.ioctl(fd, request, cmd, True)
        except OSError as exc:
            raise IspError(
                Status.DEVICE_ERROR, f"FEMU opcode {cmd.opcode:#x}: {exc}"
            ) from exc
        if rc:
            raise IspError(
                Status.DEVICE_ERROR, f"FEMU opcode {cmd.opcode:#x}: NVMe status {rc:#x}"
            )
        return cmd.result

    def _transfer(self, offset: int, data: bytearray, opcode: int) -> None:
        self._require_open()
        if (
            offset < 0
            or offset % 4
            or offset > self._capacity
            or len(data) > self._capacity - offset
        ):
            raise IspError(
                Status.INVALID_RANGE, "SLM window outside capacity or unaligned"
            )
        for start in range(0, len(data), _TRANSFER_BYTES):
            chunk = data[start : start + _TRANSFER_BYTES]
            self._command(
                self._slm_fd,
                NVME_IOCTL_IO_CMD,
                NvmePassthruCmd(
                    opcode=opcode,
                    nsid=self._slm_nsid,
                    cdw10=offset + start,
                    cdw12=len(chunk),
                ),
                chunk,
            )
            if opcode == 0x02:
                data[start : start + len(chunk)] = chunk
        self._traffic["slm_read_bytes" if opcode == 0x02 else "slm_write_bytes"] += len(
            data
        )

    def _write(self, offset: int, data: bytes | bytearray) -> None:
        buf = bytearray(data)
        buf.extend(bytes(-len(buf) % 4))
        self._transfer(offset, buf, 0x05)

    def _read(self, offset: int, length: int) -> bytes:
        if length < 0 or length > self._capacity:
            raise IspError(Status.INVALID_RANGE, "invalid SLM read length")
        buf = bytearray((length + 3) // 4 * 4)
        self._transfer(offset, buf, 0x02)
        return bytes(buf[:length])
