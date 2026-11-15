# SPDX-License-Identifier: Apache-2.0
"""Tests for SIMT SSD protocol descriptors and enums."""

# Standard
import struct

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import (
    CommandId,
    DeviceCaps,
    DtypeId,
    IspError,
    MemoryRange,
    RangeDir,
    RangeKind,
    SIMTSSD_MAGIC,
    Status,
)


class TestMemoryRange:
    def test_pack_unpack_roundtrip(self) -> None:
        r = MemoryRange(
            kind=RangeKind.NAND_LBA,
            dir_=RangeDir.READ,
            addr=8 * 16384,
            length=2048,
            dtype=DtypeId.FP16,
            dims=(2, 64, 16),
        )
        raw = r.pack()
        assert len(raw) == 64
        r2 = MemoryRange.unpack(raw)
        assert r2.kind == RangeKind.NAND_LBA
        assert r2.dir_ == RangeDir.READ
        assert r2.addr == 8 * 16384
        assert r2.length == 2048
        assert r2.dtype == DtypeId.FP16
        assert r2.dims == (2, 64, 16)

    def test_unpack_rejects_invalid_kind(self) -> None:
        bad = bytearray(64)
        struct.pack_into("<BBBB", bad, 0, 9, 0, 2, 1)  # kind 9 is invalid
        with pytest.raises(IspError):
            MemoryRange.unpack(bytes(bad))

    def test_validate_rejects_oversize_dims(self) -> None:
        with pytest.raises(IspError):
            MemoryRange(
                kind=RangeKind.HOST_DMA,
                dir_=RangeDir.WRITE,
                addr=0,
                length=16,
                dtype=DtypeId.FP32,
                dims=tuple(range(9)),
            )


class TestDeviceCaps:
    def test_pack_unpack_roundtrip(self) -> None:
        caps = DeviceCaps(
            channels=8,
            dies_per_channel=4,
            page_size=16384,
            sram_bytes=1 << 20,
            dram_bytes=1 << 30,
            nand_read_bw_bps=500_000_000,
            max_ranges_per_execute=64,
            max_program_ops=256,
            max_program_bytes=65536,
        )
        raw = caps.pack()
        assert len(raw) == 72
        caps2 = DeviceCaps.unpack(raw)
        assert caps2 == caps
        assert caps2.magic == SIMTSSD_MAGIC


class TestEnums:
    def test_command_ids_cover_lifecycle(self) -> None:
        assert {CommandId.LOAD_PROGRAM, CommandId.ACTIVATE_PROGRAM} <= set(CommandId)

    def test_status_codes(self) -> None:
        assert Status.OK == 0
        assert Status.DEVICE_ERROR != Status.OK

    def test_dtype_itemsize(self) -> None:
        assert DtypeId.FP16.itemsize == 2
        assert DtypeId.FP32.itemsize == 4
        assert DtypeId.BOOL.itemsize == 1
