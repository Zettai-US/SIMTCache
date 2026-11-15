# SPDX-License-Identifier: Apache-2.0
"""
Wire contract for the SIMT SSD in-storage-processing protocol.

Semantics mirror the NVMe Computational Storage command set
(Load/Activate/Execute/Delete Program plus memory ranges), carried over
vendor-specific opcodes on real devices. This module is dependency-free
so the device firmware team can lift it directly as the wire-contract
reference.
"""

# Standard
from dataclasses import dataclass, field
import enum
import struct

SIMTSSD_MAGIC = b"SSD1"
"""Device capability blob magic; a device that reports anything else
does not implement this protocol."""

MAX_DIMS = 8
"""Maximum tensor dims per memory range (fixed 64-byte descriptor)."""


class IspError(Exception):
    """Protocol-level error carrying a device status code.

    Args:
        status: The machine-readable status code.
        message: Human-readable detail.
    """

    def __init__(self, status: "Status", message: str) -> None:
        super().__init__(f"{status.name}: {message}")
        self.status = status


class RangeKind(enum.IntEnum):
    """Where an operand's bytes live."""

    NAND_LBA = 0
    DEV_DRAM = 1
    HOST_DMA = 2


class RangeDir(enum.IntFlag):
    """Transfer direction of an operand."""

    READ = 1
    WRITE = 2


class DtypeId(enum.IntEnum):
    """Protocol-level dtype ids (torch mapping lives in the emulator)."""

    FP16 = 1
    FP32 = 2
    BF16 = 3
    INT8 = 4
    BOOL = 5
    INT32 = 6

    @property
    def itemsize(self) -> int:
        """Size of one element in bytes."""
        return _ITEMSIZE[self]


_ITEMSIZE: dict[DtypeId, int] = {
    DtypeId.FP16: 2,
    DtypeId.FP32: 4,
    DtypeId.BF16: 2,
    DtypeId.INT8: 1,
    DtypeId.BOOL: 1,
    DtypeId.INT32: 4,
}


class CommandId(enum.IntEnum):
    """Protocol command ids (firmware maps these to NVMe opcodes)."""

    LOAD_PROGRAM = 1
    ACTIVATE_PROGRAM = 2
    EXECUTE_PROGRAM = 3
    DELETE_PROGRAM = 4
    QUERY_CAPS = 5


class Status(enum.IntEnum):
    """Task / command completion status."""

    OK = 0
    INVALID_PROGRAM = 1
    INVALID_RANGE = 2
    RESOURCE_EXHAUSTED = 3
    PROGRAM_TOO_LARGE = 4
    DEVICE_ERROR = 5


class RangeFlags:
    """Bit flags for MemoryRange (carried in the descriptor tail)."""

    PAGE_INDIRECT = 1 << 0
    """``addr``/``handle`` point at a u64 table of per-page byte
    offsets; the device gathers ``page_bytes`` per entry (MemLLM's
    KV-cache layout handle in the SQE)."""


# kind/dir/ndim/dtype, pad, addr, length, dims, page_bytes, flags, pad
# (page_bytes precedes flags so a plain C struct needs no packing)
_RANGE_STRUCT = struct.Struct("<BBBB4xQQ8IIH2x")  # 64 bytes total


@dataclass
class MemoryRange:
    """One operand descriptor for ExecuteProgram.

    ``handle`` carries the host-side python object backing a HOST_DMA
    range (e.g. a torch tensor), or the u64 page-offset table for
    ``PAGE_INDIRECT`` NAND ranges. It is deliberately excluded from
    ``pack()``: on the wire only the address/length travel; the
    emulator uses the handle for zero-copy access.
    """

    kind: RangeKind
    dir_: RangeDir
    addr: int
    length: int
    dtype: DtypeId
    dims: tuple[int, ...] = ()
    flags: int = 0
    page_bytes: int = 0
    """Bytes gathered per page-table entry when ``PAGE_INDIRECT``."""
    handle: object | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, RangeKind) or not isinstance(self.dir_, RangeDir):
            raise IspError(Status.INVALID_RANGE, "bad range kind/dir")
        if not isinstance(self.dtype, DtypeId):
            raise IspError(Status.INVALID_RANGE, "bad range dtype")
        if self.addr < 0 or self.length < 0:
            raise IspError(Status.INVALID_RANGE, "negative addr/length")
        if len(self.dims) > MAX_DIMS:
            raise IspError(Status.INVALID_RANGE, f"more than {MAX_DIMS} dims")
        if any(d < 0 for d in self.dims):
            raise IspError(Status.INVALID_RANGE, "negative dim")

    def shape(self) -> tuple[int, ...]:
        """Tensor shape carried by the descriptor."""
        return tuple(self.dims)

    def pack(self) -> bytes:
        """Serialize to the fixed 64-byte wire layout."""
        dims = list(self.dims[:MAX_DIMS]) + [0] * (MAX_DIMS - len(self.dims))
        return _RANGE_STRUCT.pack(
            int(self.kind),
            int(self.dir_),
            len(self.dims),
            int(self.dtype),
            self.addr,
            self.length,
            *dims,
            self.page_bytes,
            self.flags,
        )

    @classmethod
    def unpack(cls, raw: bytes) -> "MemoryRange":
        """Parse a 64-byte descriptor.

        Args:
            raw: Exactly 64 bytes produced by ``pack()``.

        Returns:
            The parsed descriptor.

        Raises:
            IspError: If the blob size or any field is invalid.
        """
        if len(raw) != _RANGE_STRUCT.size:
            raise IspError(Status.INVALID_RANGE, "range blob must be 64 bytes")
        fields = _RANGE_STRUCT.unpack(raw)
        addr, length = fields[4:6]
        dims = fields[6:14]
        page_bytes, flags = fields[14], fields[15]
        try:
            return cls(
                kind=RangeKind(fields[0]),
                dir_=RangeDir(fields[1]),
                addr=addr,
                length=length,
                dtype=DtypeId(fields[3]),
                dims=tuple(dims[: fields[2]]),
                flags=flags,
                page_bytes=page_bytes,
            )
        except ValueError as e:
            raise IspError(Status.INVALID_RANGE, f"invalid range field: {e}") from e


_CAPS_STRUCT = struct.Struct("<4s6Q4I4x")  # 72 bytes total


@dataclass
class DeviceCaps:
    """Static device capability report (QUERY_CAPS log page)."""

    channels: int
    dies_per_channel: int
    page_size: int
    sram_bytes: int
    dram_bytes: int
    nand_read_bw_bps: int
    """Per-channel NAND read bandwidth in bytes/second."""
    max_ranges_per_execute: int
    max_program_ops: int
    max_program_bytes: int
    magic: bytes = SIMTSSD_MAGIC

    def pack(self) -> bytes:
        """Serialize to the fixed 72-byte wire layout."""
        return _CAPS_STRUCT.pack(
            self.magic,
            self.channels,
            self.dies_per_channel,
            self.page_size,
            self.sram_bytes,
            self.dram_bytes,
            self.nand_read_bw_bps,
            self.max_ranges_per_execute,
            self.max_program_ops,
            self.max_program_bytes,
            0,
        )

    @classmethod
    def unpack(cls, raw: bytes) -> "DeviceCaps":
        """Parse a capability blob.

        Args:
            raw: Exactly 72 bytes produced by ``pack()``.

        Returns:
            The parsed capability report.

        Raises:
            IspError: If the magic or the blob size is wrong.
        """
        if len(raw) != _CAPS_STRUCT.size:
            raise IspError(Status.DEVICE_ERROR, "caps blob must be 72 bytes")
        fields = _CAPS_STRUCT.unpack(raw)
        if fields[0] != SIMTSSD_MAGIC:
            raise IspError(
                Status.DEVICE_ERROR,
                f"caps magic {fields[0]!r} is not {SIMTSSD_MAGIC!r}",
            )
        return cls(
            channels=fields[1],
            dies_per_channel=fields[2],
            page_size=fields[3],
            sram_bytes=fields[4],
            dram_bytes=fields[5],
            nand_read_bw_bps=fields[6],
            max_ranges_per_execute=fields[7],
            max_program_ops=fields[8],
            max_program_bytes=fields[9],
            magic=fields[0],
        )
