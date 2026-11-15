# SPDX-License-Identifier: Apache-2.0
"""
NVMe passthrough backend for protocol-capable SIMT SSD devices.

Maps the SIMT SSD protocol onto NVMe: program lifecycle and Execute go
through a vendor-specific admin opcode, blob storage uses standard NVMe
read/write opcodes. Commands are issued synchronously via the
``NVME_IOCTL_ADMIN_CMD`` / ``NVME_IOCTL_IO_CMD`` ioctls on the caller's
(or adapter worker's) thread; io_uring passthrough is the documented
follow-up optimization behind the same ``IspDevice`` interface.
"""

# Standard
from dataclasses import dataclass
import ctypes
import os

# First Party
from lmcache.logging import init_logger
from lmcache.v1.distributed.l2_adapters.simtssd.device import IspDevice, PageAllocator
from lmcache.v1.distributed.l2_adapters.simtssd.program import decode_program
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import (
    CommandId,
    DeviceCaps,
    IspError,
    MemoryRange,
    Status,
)

logger = init_logger(__name__)

VENDOR_ADMIN_OPCODE = 0xC6
"""Admin vendor-specific opcode carrying the protocol commands."""
NVME_READ_OPCODE = 0x01
NVME_WRITE_OPCODE = 0x02

_IOCTL_TYPE = 0x4E  # 'N'
"""NVMe ioctl type byte."""


def _ioctl_iowr(nr: int, size: int) -> int:
    """Encode a Linux ``_IOWR('N', nr, size)`` ioctl number.

    Args:
        nr: The ioctl nr byte.
        size: The struct size encoded into the ioctl.

    Returns:
        The encoded ioctl request number.
    """
    return 0xC0000000 | (size << 16) | (_IOCTL_TYPE << 8) | nr


class NvmePassthruCmd(ctypes.Structure):
    """ctypes mirror of ``struct nvme_passthru_cmd`` (72 bytes).

    Field order transcribed from ``/usr/include/linux/nvme_ioctl.h``:
    the metadata/addr pointers precede the length fields.
    """

    _fields_ = [
        ("opcode", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("rsvd1", ctypes.c_uint16),
        ("nsid", ctypes.c_uint32),
        ("cdw2", ctypes.c_uint32),
        ("cdw3", ctypes.c_uint32),
        ("metadata", ctypes.c_uint64),
        ("addr", ctypes.c_uint64),
        ("metadata_len", ctypes.c_uint32),
        ("data_len", ctypes.c_uint32),
        ("cdw10", ctypes.c_uint32),
        ("cdw11", ctypes.c_uint32),
        ("cdw12", ctypes.c_uint32),
        ("cdw13", ctypes.c_uint32),
        ("cdw14", ctypes.c_uint32),
        ("cdw15", ctypes.c_uint32),
        ("timeout_ms", ctypes.c_uint32),
        ("result", ctypes.c_uint32),
    ]


assert ctypes.sizeof(NvmePassthruCmd) == 72, (
    "nvme_passthru_cmd transcription no longer matches the kernel ABI"
)

NVME_IOCTL_ADMIN_CMD = _ioctl_iowr(0x41, 72)
NVME_IOCTL_IO_CMD = _ioctl_iowr(0x43, 72)


def build_vendor_cmd(
    opcode: int,
    nsid: int,
    cdw10: int,
    cdw11: int,
    cdw12: int,
    data_len: int,
    data_addr: int = 0,
) -> NvmePassthruCmd:
    """Build a vendor-specific passthrough command.

    cdw10 carries the protocol ``CommandId``, cdw11 the sub-argument
    (program id / reserved), cdw12 the payload length in bytes.

    Args:
        opcode: NVMe vendor opcode.
        nsid: Namespace id.
        cdw10: Protocol command id.
        cdw11: Protocol argument.
        cdw12: Payload length hint.
        data_len: DMA payload length.
        data_addr: DMA payload address.

    Returns:
        The passthrough command.
    """
    cmd = NvmePassthruCmd()
    cmd.opcode = opcode
    cmd.nsid = nsid
    cmd.cdw10 = cdw10
    cmd.cdw11 = cdw11
    cmd.cdw12 = cdw12
    cmd.data_len = data_len
    cmd.addr = data_addr
    cmd.timeout_ms = 10_000
    return cmd


def build_io_write_cmd(
    nsid: int,
    slba: int,
    num_blocks: int,
    data_len: int,
    data_addr: int = 0,
) -> NvmePassthruCmd:
    """Build a standard NVMe write command.

    Args:
        nsid: Namespace id.
        slba: Starting LBA.
        num_blocks: Block count (the NLB field is count - 1).
        data_len: DMA payload length.
        data_addr: DMA payload address.

    Returns:
        The passthrough command.
    """
    cmd = NvmePassthruCmd()
    cmd.opcode = NVME_WRITE_OPCODE
    cmd.nsid = nsid
    cmd.cdw10 = slba & 0xFFFFFFFF
    cmd.cdw11 = slba >> 32
    cmd.cdw12 = num_blocks - 1
    cmd.data_len = data_len
    cmd.addr = data_addr
    cmd.timeout_ms = 10_000
    return cmd


@dataclass
class NvmeDeviceConfig:
    """Real-device configuration."""

    dev_path: str
    """NVMe char device (e.g. ``/dev/ng0n1``) or block device path."""
    nsid: int = 1
    timeout_ms: int = 10_000
    page_size: int = 4096
    """Host-side blob-granularity page size for the allocator."""


class NvmeIspDevice(IspDevice):
    """Real-device backend over NVMe passthrough ioctls.

    All commands complete synchronously (storage, program lifecycle,
    and execute); the async task API of ``IspDevice`` is honored by
    completing each submitted task immediately. io_uring passthrough is
    the follow-up optimization behind the same interface.
    """

    def __init__(self, config: NvmeDeviceConfig, open_fd: bool = True) -> None:
        """
        Args:
            config: Device path and geometry.
            open_fd: Open ``dev_path`` and probe immediately (tests
                pass False and inject the ioctl boundary instead).

        Raises:
            IspError: DEVICE_ERROR when the fd cannot be opened or the
                device fails the protocol probe.
        """
        self._config = config
        self._fd: int | None = None
        self._caps: DeviceCaps | None = None
        self._allocator = PageAllocator(config.page_size, 1 << 40)
        self._programs: dict[int, tuple[int, list]] = {}
        self._next_program_id = 0
        if open_fd:
            try:
                self._fd = os.open(config.dev_path, os.O_RDWR)
            except OSError as e:
                raise IspError(
                    Status.DEVICE_ERROR,
                    f"cannot open {config.dev_path}: {e}",
                ) from e
            self._probe()

    # ---- ioctl boundary (tests override these) ----

    def _admin_passthru(self, cmd: NvmePassthruCmd) -> int:
        """Issue an admin passthrough ioctl.

        Args:
            cmd: The command.

        Returns:
            The ioctl return code (0 on success).

        Raises:
            OSError: Propagated from the ioctl.
        """
        assert self._fd is not None
        return ctypes.ioctl(self._fd, NVME_IOCTL_ADMIN_CMD, cmd, True)

    def _io_passthru(self, cmd: NvmePassthruCmd) -> int:
        """Issue an I/O passthrough ioctl.

        Args:
            cmd: The command.

        Returns:
            The ioctl return code (0 on success).

        Raises:
            OSError: Propagated from the ioctl.
        """
        assert self._fd is not None
        return ctypes.ioctl(self._fd, NVME_IOCTL_IO_CMD, cmd, True)

    # ---- protocol probe ----

    def _probe(self) -> None:
        """Send QUERY_CAPS and validate the magic.

        Raises:
            IspError: DEVICE_ERROR when the response is not a valid
                SIMT SSD capability report.
        """
        blob = bytearray(72)
        buf = (ctypes.c_char * 72).from_buffer(blob)
        cmd = build_vendor_cmd(
            opcode=VENDOR_ADMIN_OPCODE,
            nsid=self._config.nsid,
            cdw10=int(CommandId.QUERY_CAPS),
            cdw11=0,
            cdw12=72,
            data_len=72,
            data_addr=ctypes.addressof(buf),
        )
        self._admin_passthru(cmd)
        try:
            self._caps = DeviceCaps.unpack(bytes(blob))
        except IspError as e:
            raise IspError(
                Status.DEVICE_ERROR,
                f"{self._config.dev_path} does not implement the SIMT SSD "
                f"protocol ({e})",
            ) from e

    def caps(self) -> DeviceCaps:
        """Return the probed capability report.

        Returns:
            The capability report.

        Raises:
            IspError: DEVICE_ERROR when the device was never probed.
        """
        if self._caps is None:
            raise IspError(Status.DEVICE_ERROR, "device not probed")
        return self._caps

    # ---- program lifecycle ----

    def load_program(self, blob: bytes) -> int:
        """Load a program via the vendor command.

        Args:
            blob: Program descriptor.

        Returns:
            A host-assigned program id.

        Raises:
            IspError: INVALID_PROGRAM when the blob does not parse,
                DEVICE_ERROR when the ioctl fails.
        """
        try:
            num_ranges, ops = decode_program(blob)
        except ValueError as e:
            raise IspError(Status.INVALID_PROGRAM, str(e)) from e
        buf = (ctypes.c_char * len(blob)).from_buffer_copy(blob)
        cmd = build_vendor_cmd(
            opcode=VENDOR_ADMIN_OPCODE,
            nsid=self._config.nsid,
            cdw10=int(CommandId.LOAD_PROGRAM),
            cdw11=0,
            cdw12=len(blob),
            data_len=len(blob),
            data_addr=ctypes.addressof(buf),
        )
        self._check_rc(self._admin_passthru(cmd), cmd, "nvme load_program")
        pid = self._next_program_id
        self._next_program_id += 1
        self._programs[pid] = (num_ranges, ops)
        return pid

    def activate_program(self, program_id: int) -> None:
        """Activate a loaded program via the vendor command.

        Args:
            program_id: Id from ``load_program``.

        Raises:
            IspError: INVALID_PROGRAM when unknown, DEVICE_ERROR on
                ioctl failure.
        """
        self._require_program(program_id)
        cmd = build_vendor_cmd(
            opcode=VENDOR_ADMIN_OPCODE,
            nsid=self._config.nsid,
            cdw10=int(CommandId.ACTIVATE_PROGRAM),
            cdw11=program_id,
            cdw12=0,
            data_len=0,
        )
        self._check_rc(self._admin_passthru(cmd), cmd, "nvme activate_program")

    def delete_program(self, program_id: int) -> None:
        """Delete a program via the vendor command.

        Args:
            program_id: Id from ``load_program``.

        Raises:
            IspError: INVALID_PROGRAM when unknown, DEVICE_ERROR on
                ioctl failure.
        """
        self._require_program(program_id)
        cmd = build_vendor_cmd(
            opcode=VENDOR_ADMIN_OPCODE,
            nsid=self._config.nsid,
            cdw10=int(CommandId.DELETE_PROGRAM),
            cdw11=program_id,
            cdw12=0,
            data_len=0,
        )
        self._check_rc(self._admin_passthru(cmd), cmd, "nvme delete_program")
        self._programs.pop(program_id, None)

    # ---- execute ----

    def submit_execute(self, program_id: int, ranges: list[MemoryRange]) -> int:
        """Execute a program via the vendor command.

        The range descriptor array is DMA'd by cdw11/cdw12 (program id
        / range count); operand payloads must already be DMA-mappable
        (HOST_DMA addresses become IOVAs once GPUDirect support lands).

        Args:
            program_id: Activated program id.
            ranges: Operand descriptors.

        Returns:
            A task id that is already complete (query returns OK once).

        Raises:
            IspError: INVALID_PROGRAM when unknown, DEVICE_ERROR on
                ioctl failure.
        """
        self._require_program(program_id)
        raw = b"".join(r.pack() for r in ranges)
        buf = (ctypes.c_char * len(raw)).from_buffer_copy(raw)
        cmd = build_vendor_cmd(
            opcode=VENDOR_ADMIN_OPCODE,
            nsid=self._config.nsid,
            cdw10=int(CommandId.EXECUTE_PROGRAM),
            cdw11=program_id,
            cdw12=len(ranges),
            data_len=len(raw),
            data_addr=ctypes.addressof(buf),
        )
        self._check_rc(self._admin_passthru(cmd), cmd, "nvme execute")
        return 0

    def query_execute(self, task_id: int) -> Status | None:
        """Executes complete synchronously; return the status once."""
        return Status.OK if task_id == 0 else None

    # ---- storage ----

    def alloc_pages(self, count: int) -> int:
        """Allocate host-tracked NAND pages.

        The device-side FTL owns placement; the host allocator only
        guarantees non-overlapping windows.
        """
        return self._allocator.alloc_pages(count)

    def free_pages(self, lba: int, count: int) -> None:
        """Free a host-tracked page window."""
        self._allocator.free_pages(lba, count)

    def submit_write(self, lba: int, data: bytes) -> int:
        """Write a blob synchronously via a standard NVMe write.

        Args:
            lba: Base page; byte offset is ``lba * page_size``.
            data: Payload.

        Returns:
            A task id that is already complete.

        Raises:
            IspError: DEVICE_ERROR when the ioctl or device status
                fails.
        """
        offset = lba * self._config.page_size
        num_blocks = max(-(-len(data) // 512), 1)
        buf = (ctypes.c_char * max(len(data), 1)).from_buffer_copy(
            data if data else b"\x00"
        )
        cmd = build_io_write_cmd(
            nsid=self._config.nsid,
            slba=offset // 512,
            num_blocks=num_blocks,
            data_len=len(data),
            data_addr=ctypes.addressof(buf),
        )
        self._check_rc(self._io_passthru(cmd), cmd, "nvme write")
        return 0

    def query_write(self, task_id: int) -> Status | None:
        """Writes complete synchronously; return the status once."""
        return Status.OK if task_id == 0 else None

    def submit_read(self, lba: int, length: int, out: memoryview) -> int:
        """Read a blob into a host buffer synchronously.

        Args:
            lba: Base page; byte offset is ``lba * page_size``.
            length: Byte count.
            out: Writable destination buffer.

        Returns:
            A task id that is already complete.

        Raises:
            IspError: DEVICE_ERROR when the ioctl or device status
                fails.
        """
        buf = (ctypes.c_char * max(length, 1)).from_buffer(out)
        offset = lba * self._config.page_size
        cmd = NvmePassthruCmd()
        cmd.opcode = NVME_READ_OPCODE
        cmd.nsid = self._config.nsid
        cmd.cdw10 = offset & 0xFFFFFFFF
        cmd.cdw11 = offset >> 32
        cmd.cdw12 = max(-(-length // 512), 1) - 1
        cmd.data_len = length
        cmd.addr = ctypes.addressof(buf)
        cmd.timeout_ms = self._config.timeout_ms
        self._check_rc(self._io_passthru(cmd), cmd, "nvme read")
        return 0

    def query_read(self, task_id: int) -> Status | None:
        """Reads complete synchronously; return the status once."""
        return Status.OK if task_id == 0 else None

    def wait_task(self, task_id: int, timeout_s: float = 30.0) -> Status:
        """Return the (already-final) task status.

        Args:
            task_id: Id from any submit call.
            timeout_s: Ignored (tasks complete synchronously).

        Returns:
            ``Status.OK``.
        """
        return Status.OK

    def counters(self) -> dict[str, int]:
        """Return an empty counter dict (device metrics via log page
        later)."""
        return {}

    def close(self) -> None:
        """Close the device fd."""
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    # ---- internals ----

    def _require_program(self, program_id: int) -> None:
        """Validate a program id is loaded.

        Args:
            program_id: The id to check.

        Raises:
            IspError: INVALID_PROGRAM when unknown.
        """
        if program_id not in self._programs:
            raise IspError(Status.INVALID_PROGRAM, f"id {program_id}")

    def _check_rc(self, rc: int, cmd: NvmePassthruCmd, what: str) -> None:
        """Validate an ioctl return code and the device status field.

        The ioctl updates ``cmd`` in place; its ``result`` carries the
        NVMe completion status.

        Args:
            rc: The ioctl return code.
            cmd: The command whose completion status to check.
            what: Operation description for error messages.

        Raises:
            IspError: DEVICE_ERROR when the ioctl or device status
                failed.
        """
        if rc != 0:
            raise IspError(Status.DEVICE_ERROR, f"{what} ioctl rc={rc}")
        if cmd.result & 0x7FFF:
            raise IspError(
                Status.DEVICE_ERROR, f"{what} device status {cmd.result:#x}"
            )
