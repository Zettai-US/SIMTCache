# SPDX-License-Identifier: Apache-2.0
"""NVMe backend tests against a fake passthrough interface."""

# Standard
import ctypes
import struct

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.nvme_device import (
    NvmeDeviceConfig,
    NvmeIspDevice,
    NvmePassthruCmd,
    NVME_IOCTL_ADMIN_CMD,
    NVME_IOCTL_IO_CMD,
    build_io_write_cmd,
    build_vendor_cmd,
)
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import (
    CommandId,
    DeviceCaps,
    IspError,
    SIMTSSD_MAGIC,
    Status,
)


def _caps_blob() -> bytes:
    """A valid caps blob for the fake device."""
    return DeviceCaps(
        channels=4,
        dies_per_channel=2,
        page_size=4096,
        sram_bytes=1 << 20,
        dram_bytes=1 << 30,
        nand_read_bw_bps=500_000_000,
        max_ranges_per_execute=64,
        max_program_ops=256,
        max_program_bytes=65536,
    ).pack()


class _FakeNvme(NvmeIspDevice):
    """Overrides only the ioctl boundary; everything else is real."""

    def __init__(self) -> None:
        super().__init__(NvmeDeviceConfig(dev_path="/dev/fake"), open_fd=False)
        self.caps_response = _caps_blob()
        self.last_admin: NvmePassthruCmd | None = None
        self.last_io: NvmePassthruCmd | None = None

    def _admin_passthru(self, cmd: NvmePassthruCmd) -> int:
        """Fake admin queue: answers QUERY_CAPS into the DMA buffer."""
        self.last_admin = cmd
        if cmd.cdw10 == int(CommandId.QUERY_CAPS) and cmd.data_len > 0:
            dst = (ctypes.c_char * cmd.data_len).from_address(cmd.addr)
            payload = self.caps_response[: cmd.data_len]
            dst[: len(payload)] = payload
        return 0

    def _io_passthru(self, cmd: NvmePassthruCmd) -> int:
        """Fake I/O queue: records the command."""
        self.last_io = cmd
        return 0


def test_vendor_cmd_cdw_layout() -> None:
    cmd = build_vendor_cmd(
        opcode=0xC6, nsid=1, cdw10=1, cdw11=2, cdw12=64, data_len=72
    )
    raw = bytes(cmd)
    assert len(raw) == 72
    assert raw[0] == 0xC6
    assert struct.unpack_from("<I", raw, 4)[0] == 1  # nsid at offset 4
    cdws = struct.unpack_from("<8I", raw, 40)  # cdw10..cdw15, timeout, result
    assert cdws[0] == 1 and cdws[1] == 2 and cdws[2] == 64


def test_io_write_cmd_sets_opcode_and_lba() -> None:
    cmd = build_io_write_cmd(nsid=1, slba=128, num_blocks=2, data_len=1024)
    raw = bytes(cmd)
    assert raw[0] == 0x02  # NVMe write opcode
    cdws = struct.unpack_from("<8I", raw, 40)
    assert cdws[0] == 128 and cdws[1] == 0  # SLBA low/high
    assert cdws[2] == 1  # NLB-1


def test_ioctl_numbers_match_kernel_header() -> None:
    """_IOWR('N', 0x41/0x43, 72) per nvme_ioctl.h."""
    assert NVME_IOCTL_ADMIN_CMD == 0xC048_4E41
    assert NVME_IOCTL_IO_CMD == 0xC048_4E43


def test_probe_parses_caps() -> None:
    dev = _FakeNvme()
    try:
        dev._probe()
        caps = dev.caps()
        assert caps.magic == SIMTSSD_MAGIC
        assert caps.channels == 4
    finally:
        dev.close()


def test_probe_rejects_bad_magic() -> None:
    dev = _FakeNvme()
    try:
        dev.caps_response = b"\x00" * 72
        with pytest.raises(IspError) as exc:
            dev._probe()
        assert exc.value.status == Status.DEVICE_ERROR
    finally:
        dev.close()


def test_storage_roundtrip_through_fake() -> None:
    dev = _FakeNvme()
    try:
        dev._probe()
        lba = dev.alloc_pages(1)
        tid = dev.submit_write(lba, b"\xab" * 128)
        assert dev.query_write(tid) == Status.OK
        assert dev.last_io is not None
        assert dev.last_io.opcode == 0x02  # standard NVMe write
        assert dev.last_io.cdw10 == (lba * 4096) // 512  # SLBA low
    finally:
        dev.close()


def test_program_lifecycle_through_fake() -> None:
    dev = _FakeNvme()
    try:
        dev._probe()
        # First Party
        from lmcache.v1.distributed.l2_adapters.simtssd.program import (
            ProgramBuilder,
        )

        blob = ProgramBuilder(num_ranges=1).copy(dst=0, src_a=0).build()
        pid = dev.load_program(blob)
        dev.activate_program(pid)
        assert dev.last_admin is not None
        assert dev.last_admin.cdw10 == int(CommandId.ACTIVATE_PROGRAM)
        assert dev.last_admin.cdw11 == pid
        dev.delete_program(pid)
        assert dev.last_admin.cdw10 == int(CommandId.DELETE_PROGRAM)
    finally:
        dev.close()
