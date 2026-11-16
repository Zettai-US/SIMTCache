# SPDX-License-Identifier: Apache-2.0
"""Exercise the compiled FEMU plugin and compute server through their wire APIs."""

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import ctypes
import fcntl
import os
import shutil
import socket
import struct
import subprocess
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.distributed.l2_adapters.factory import create_l2_adapter_from_registry
from lmcache.v1.distributed.l2_adapters.simtssd.femu_device import (
    FemuDeviceConfig,
    FemuIspDevice,
)
from lmcache.v1.distributed.l2_adapters.simtssd.nvme_device import (
    NVME_IOCTL_ADMIN_CMD,
    NVME_IOCTL_IO_CMD,
    NvmePassthruCmd,
)
from lmcache.v1.distributed.l2_adapters.simtssd.programs.fused_attn import (
    build_fused_attn_prefill,
)
from lmcache.v1.distributed.l2_adapters.simtssd.programs.reference import (
    build_jagged_mask,
    merge_kv,
    reference_fused_attention,
)
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import (
    DtypeId,
    IspError,
    MemoryRange,
    RangeDir,
    RangeFlags,
    RangeKind,
    Status,
)
from lmcache.v1.distributed.l2_adapters.simtssd_l2_adapter import SimtssdL2AdapterConfig
from tests.import_utils import repo_path

_ENGINE_DIR = repo_path("femu-simtssd")
pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="needs C compiler")


class FemuCsdArgs(ctypes.Structure):
    """FEMU's packed public plugin ABI."""

    _pack_ = 1
    _fields_ = [
        ("numr", ctypes.c_int),
        ("mr_addr", ctypes.POINTER(ctypes.c_void_p)),
        ("mr_len", ctypes.POINTER(ctypes.c_longlong)),
        ("cparam1", ctypes.c_longlong),
        ("cparam2", ctypes.c_longlong),
        ("data_buffer", ctypes.c_void_p),
        ("buffer_len", ctypes.c_longlong),
    ]


@dataclass
class Request:
    """One resolved SLM/AFDM range and its independently computed result."""

    memory: bytearray
    ranges: list[MemoryRange]
    desc_offset: int
    expected: torch.Tensor

    def invoke(self, plugin: ctypes.CDLL) -> int:
        """Invoke the public entry point with the current descriptors."""
        desc = b"".join(r.pack() for r in self.ranges)
        self.memory[self.desc_offset : self.desc_offset + len(desc)] = desc
        buf = (ctypes.c_char * len(self.memory)).from_buffer(self.memory)
        addresses = (ctypes.c_void_p * 1)(ctypes.addressof(buf))
        lengths = (ctypes.c_longlong * 1)(len(self.memory))
        args = FemuCsdArgs(1, addresses, lengths, 0, self.desc_offset, None, 0)
        return plugin.simtssd_fused_main(ctypes.byref(args))

    def output(self) -> torch.Tensor:
        """Read the public output window after execution."""
        r = self.ranges[12]
        return torch.frombuffer(
            self.memory[r.addr : r.addr + r.length], dtype=torch.float32
        ).reshape(self.expected.shape)


def make_request(paged: bool = True, hkvd: int = 4, ctx: int = 36) -> Request:
    """Build a multihead request with a partial final KV page.

    Args:
        paged: Use PAGE_INDIRECT KV descriptors instead of contiguous windows.
        hkvd: Number of recomputed rows, either four or zero for decode.
        ctx: Context length, at least thirteen for the fixed recomputed positions.

    Returns:
        A request with int32 positions and a CPU reference output.
    """
    heads, d, nq = 2, 16, 1 if hkvd == 0 else 2
    rows = hkvd + nq
    g = torch.Generator().manual_seed(31)
    pre_k, pre_v = [torch.randn(heads, ctx, d, generator=g) for _ in range(2)]
    app_k, app_v, q = [torch.randn(heads, rows, d, generator=g) for _ in range(3)]
    positions = torch.tensor([1, 5, 9, 12][:hkvd], dtype=torch.int32)
    mask = build_jagged_mask(positions.long(), ctx, nq)
    expected = reference_fused_attention(
        q,
        merge_kv(pre_k, app_k, positions.long(), ctx, nq),
        merge_kv(pre_v, app_v, positions.long(), ctx, nq),
        mask,
        d**-0.5,
    )
    memory = bytearray()
    ranges = []
    for i, t in enumerate((pre_k, pre_v, app_k, app_v, q, positions, mask)):
        raw = t.numpy().tobytes()
        addr = len(memory)
        memory.extend(raw)
        page_bytes, flags = 0, 0
        if i < 2 and paged:
            page_bytes = 16 * heads * d * 4
            table = list(range(addr, addr + len(raw), page_bytes))
            addr = len(memory)
            memory.extend(struct.pack(f"<{len(table)}Q", *table))
            flags = RangeFlags.PAGE_INDIRECT
        ranges.append(
            MemoryRange(
                kind=RangeKind.NAND_LBA if i < 2 else RangeKind.HOST_DMA,
                dir_=RangeDir.READ,
                addr=addr,
                length=len(raw),
                dtype=DtypeId.INT32
                if i == 5
                else DtypeId.BOOL
                if i == 6
                else DtypeId.FP32,
                dims=tuple(t.shape),
                page_bytes=page_bytes,
                flags=flags,
            )
        )
    for _ in range(5):
        ranges.append(
            MemoryRange(
                kind=RangeKind.DEV_DRAM,
                dir_=RangeDir.READ | RangeDir.WRITE,
                addr=0,
                length=0,
                dtype=DtypeId.FP32,
                dims=(heads, rows, d),
            )
        )
    out_offset = len(memory)
    memory.extend(b"\xa5" * (expected.numel() * 4))
    ranges.append(
        MemoryRange(
            kind=RangeKind.HOST_DMA,
            dir_=RangeDir.WRITE,
            addr=out_offset,
            length=expected.numel() * 4,
            dtype=DtypeId.FP32,
            dims=tuple(expected.shape),
        )
    )
    desc_offset = len(memory)
    memory.extend(bytes(13 * 64))
    return Request(memory, ranges, desc_offset, expected)


@pytest.fixture(scope="module")
def binaries(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build fresh artifacts, never use the checked-in legacy executables."""
    build = tmp_path_factory.mktemp("femu-build")
    subprocess.run(
        ["make", "-C", str(_ENGINE_DIR), f"BUILD={build}", "all"],
        check=True,
        capture_output=True,
    )
    return build


@pytest.fixture(scope="module")
def plugin(binaries: Path) -> ctypes.CDLL:
    """Load the shared program without initializing a compute driver."""
    lib = ctypes.CDLL(str(binaries / "libsimtssd_fused.so"))
    lib.simtssd_fused_main.restype = ctypes.c_int64
    lib.simtssd_fused_main.argtypes = [ctypes.POINTER(FemuCsdArgs)]
    return lib


@pytest.fixture(scope="module")
def gpu_server_sock(
    binaries: Path, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[str]:
    """Start the selected driver; an explicitly configured backend must work."""
    if not os.environ.get("SIMTSSD_CUDA_LIBRARY") and (
        torch_device_type != "cuda" or not torch_dev.is_available()
    ):
        pytest.skip("needs CUDA or explicit SIMTSSD_CUDA_LIBRARY for hetGPU")
    tmp = tmp_path_factory.mktemp("gpu")
    sock = str(tmp / "gpu.sock")
    env = dict(os.environ, SIMTSSD_GPU_SOCK=sock)
    with (tmp / "server.log").open("w+") as log:
        proc = subprocess.Popen([str(binaries / "gpu_server")], env=env, stderr=log)
        try:
            deadline = time.monotonic() + 120
            while (
                not Path(sock).exists()
                and proc.poll() is None
                and time.monotonic() < deadline
            ):
                time.sleep(0.05)
            if not Path(sock).exists():
                log.seek(0)
                pytest.fail(f"compute server did not start: {log.read()}")
            yield sock
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


@pytest.mark.parametrize("paged,hkvd", [(True, 4), (False, 4), (True, 0)])
def test_csd_plugin_matches_python_reference(
    plugin: ctypes.CDLL,
    gpu_server_sock: str,
    monkeypatch: pytest.MonkeyPatch,
    paged: bool,
    hkvd: int,
) -> None:
    monkeypatch.setenv("SIMTSSD_GPU_SOCK", gpu_server_sock)
    req = make_request(paged, hkvd)
    assert req.invoke(plugin) == 0
    torch.testing.assert_close(req.output(), req.expected, atol=1e-4, rtol=1e-4)


def test_server_reuses_workspace_across_growing_and_shrinking_requests(
    plugin: ctypes.CDLL,
    gpu_server_sock: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing context and recomputation rows must never expose stale scratch."""
    monkeypatch.setenv("SIMTSSD_GPU_SOCK", gpu_server_sock)
    for ctx, hkvd in [(16, 0), (256, 4), (17, 0), (4096, 0), (36, 4), (16, 0)]:
        req = make_request(ctx=ctx, hkvd=hkvd)
        assert req.invoke(plugin) == 0
        torch.testing.assert_close(req.output(), req.expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("fault", ["output", "table", "page_size", "shape", "dtype"])
def test_plugin_rejects_invalid_ranges(plugin: ctypes.CDLL, fault: str) -> None:
    req = make_request()
    if fault == "output":
        req.ranges[12].addr = len(req.memory)
    elif fault == "table":
        struct.pack_into("<Q", req.memory, req.ranges[0].addr, len(req.memory))
    elif fault == "page_size":
        req.ranges[0].page_bytes = 0
    elif fault == "shape":
        req.ranges[3].dims = (2, 7, 16)
    else:
        req.ranges[5].dtype = DtypeId.FP32
    assert req.invoke(plugin) == -1


@pytest.mark.parametrize("truncate", [False, True])
def test_plugin_handles_fragmented_reply(
    plugin: ctypes.CDLL,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    truncate: bool,
) -> None:
    req = make_request()
    before = req.output().clone()
    path = str(tmp_path / "peer.sock")
    monkeypatch.setenv("SIMTSSD_GPU_SOCK", path)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(path)
        server.listen(1)

        def reply() -> None:
            """Consume one frame and fragment its status and output bytes."""
            with server.accept()[0] as conn:
                conn.settimeout(5)
                length = struct.unpack("<I", conn.recv(4, socket.MSG_WAITALL))[0]
                body = conn.recv(length, socket.MSG_WAITALL)
                assert len(body) == length
                expected = req.expected.numpy().tobytes()
                payload = bytes(4) + expected[:11] if truncate else bytes(4) + expected
                for i in range(0, len(payload), 3):
                    conn.sendall(payload[i : i + 3])

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(reply)
            assert req.invoke(plugin) == (-1 if truncate else 0)
            future.result(timeout=5)
    torch.testing.assert_close(req.output(), before if truncate else req.expected)


def test_server_rejects_bad_frames_and_recovers(
    gpu_server_sock: str,
    plugin: ctypes.CDLL,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = [b"", bytes(20), struct.pack("<6If", 0xFFFFFFFF, 36, 4, 2, 16, 0, 0.25)]
    for body in frames:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(5)
            conn.connect(gpu_server_sock)
            conn.sendall(struct.pack("<I", len(body)) + body)
            assert struct.unpack("<I", conn.recv(4, socket.MSG_WAITALL))[0] != 0
    monkeypatch.setenv("SIMTSSD_GPU_SOCK", gpu_server_sock)
    req = make_request()
    assert req.invoke(plugin) == 0
    torch.testing.assert_close(req.output(), req.expected, atol=1e-4, rtol=1e-4)


def test_explicit_driver_failure_does_not_fall_back(binaries: Path) -> None:
    result = subprocess.run(
        [str(binaries / "gpu_server")],
        env=dict(os.environ, SIMTSSD_CUDA_LIBRARY="/missing/hetgpu/libnvcuda.so"),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert "/missing/hetgpu/libnvcuda.so" in result.stderr


class SlmController:
    """FEMU wire boundary backed by memory and the compiled CSD plugin."""

    def __init__(self, plugin: ctypes.CDLL, slm_path: Path, cp_path: Path) -> None:
        self.plugin = plugin
        self.slm_inode = slm_path.stat().st_ino
        self.cp_inode = cp_path.stat().st_ino
        self.memory = bytearray(1 << 20)
        self.registered: dict[int, int] = {}
        self.next_rsid = 7
        self.programs: set[int] = set()
        self.active: set[int] = set()
        self.fail_execute = False
        self.fail_registration = False

    def ioctl(
        self,
        fd: int,
        request: int,
        cmd: NvmePassthruCmd | None = None,
        mutate: bool = True,
    ) -> int:
        """Decode Linux passthrough commands and run the public plugin ABI."""
        nsid = 2 if os.fstat(fd).st_ino == self.slm_inode else 3
        if request == 0x4E40:
            return nsid
        assert cmd is not None and cmd.nsid == nsid
        if request == NVME_IOCTL_ADMIN_CMD:
            if cmd.opcode == 0x06:
                assert cmd.cdw10 == 5 and cmd.cdw11 >> 24 == nsid + 1
                raw = struct.pack("<Q", len(self.memory)) if nsid == 2 else bytes(8)
                ctypes.memmove(cmd.addr, raw, len(raw))
            elif cmd.opcode == 0x89:
                if cmd.cdw10 & 1:
                    del self.registered[cmd.cdw10 >> 16]
                else:
                    if self.fail_registration:
                        raise OSError("injected registration failure")
                    mr_nsid, length, start = struct.unpack(
                        "<IIQ16x", ctypes.string_at(cmd.addr, 32)
                    )
                    assert mr_nsid == 2 and start == 0
                    assert 0 < length <= len(self.memory) and length % 4 == 0
                    self.registered[self.next_rsid] = length
                    cmd.result = self.next_rsid
                    self.next_rsid += 1
            elif cmd.opcode == 0x85:
                pid = cmd.cdw10 & 0xFFFF
                if cmd.cdw10 & (1 << 24):
                    self.programs.remove(pid)
                    self.active.discard(pid)
                else:
                    assert cmd.cdw10 >> 16 == 0xC3
                    assert cmd.data_len % 4 == 0
                    assert (
                        ctypes.string_at(cmd.addr, cmd.cdw11)
                        == b"libsimtssd_fused.so\0simtssd_fused_main\0"
                    )
                    self.programs.add(pid)
            elif cmd.opcode == 0x88:
                pid = cmd.cdw10 & 0xFFFF
                assert pid in self.programs
                self.active.add(pid)
            else:
                raise AssertionError(f"unknown admin opcode {cmd.opcode:#x}")
        else:
            assert request == NVME_IOCTL_IO_CMD
            if nsid == 2:
                assert cmd.data_len == cmd.cdw12 and cmd.data_len % 4 == 0
                assert cmd.data_len <= 4096
                start, end = cmd.cdw10, cmd.cdw10 + cmd.data_len
                if cmd.opcode == 0x05:
                    self.memory[start:end] = ctypes.string_at(cmd.addr, cmd.data_len)
                else:
                    assert cmd.opcode == 0x02
                    ctypes.memmove(
                        cmd.addr, bytes(self.memory[start:end]), cmd.data_len
                    )
            else:
                assert cmd.opcode == 1 and cmd.cdw2 >> 16 in self.registered
                assert cmd.cdw2 & 0xFFFF in self.active and self.registered
                assert cmd.cdw3 == 0 and cmd.data_len == 0
                if self.fail_execute:
                    cmd.result = 0xFFFFFFFF
                else:
                    buf = (ctypes.c_char * len(self.memory)).from_buffer(self.memory)
                    addresses = (ctypes.c_void_p * 1)(ctypes.addressof(buf))
                    lengths = (ctypes.c_longlong * 1)(self.registered[cmd.cdw2 >> 16])
                    args = FemuCsdArgs(1, addresses, lengths, 0, cmd.cdw12, None, 0)
                    cmd.result = self.plugin.simtssd_fused_main(ctypes.byref(args))
        return 0


@pytest.fixture
def slm_controller(
    plugin: ctypes.CDLL,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[SlmController, FemuDeviceConfig]:
    """Intercept only the syscall boundary; namespace handles are real files."""
    slm, cp = tmp_path / "slm", tmp_path / "cp"
    slm.touch()
    cp.touch()
    controller = SlmController(plugin, slm, cp)
    monkeypatch.setattr(fcntl, "ioctl", controller.ioctl)
    return controller, FemuDeviceConfig(str(slm), str(cp), 1 << 20)


def test_femu_device_storage_and_lifecycle(
    slm_controller: tuple[SlmController, FemuDeviceConfig],
) -> None:
    controller, config = slm_controller
    dev = FemuIspDevice(config)
    try:
        lba = dev.alloc_pages(3)
        data = bytes(range(251)) * 35  # Multi-command transfer and a partial dword.
        tid = dev.submit_write(lba, data)
        assert dev.wait_task(tid) == Status.OK
        assert dev.query_write(tid) is None
        out = bytearray(len(data))
        tid = dev.submit_read(lba, len(data), memoryview(out))
        assert dev.query_read(tid) == Status.OK
        assert dev.query_read(tid) is None
        assert out == data
        with pytest.raises(IspError):
            dev.submit_read(256, 4, memoryview(bytearray(4)))
        dev.free_pages(lba, 3)
    finally:
        dev.close()
    assert not controller.registered
    assert not controller.programs
    dev.close()


@pytest.mark.parametrize("fail", [False, True])
def test_femu_device_executes_compiled_plugin(
    slm_controller: tuple[SlmController, FemuDeviceConfig],
    gpu_server_sock: str,
    monkeypatch: pytest.MonkeyPatch,
    fail: bool,
) -> None:
    controller, config = slm_controller
    monkeypatch.setenv("SIMTSSD_GPU_SOCK", gpu_server_sock)
    dev = FemuIspDevice(config)
    req = make_request()
    try:
        # Fill every page except the staging window; repeated execution must
        # release that window on both success and a controller failure.
        kv_lba = dev.alloc_pages(4)
        dev.wait_task(dev.submit_write(kv_lba, bytes(req.memory[: 4 * 4096])))
        held = dev.alloc_pages(250)
        output = bytearray(req.ranges[12].length)
        for i in (0, 1):
            r = req.ranges[i]
            n = (r.length + r.page_bytes - 1) // r.page_bytes
            r.handle = list(struct.unpack_from(f"<{n}Q", req.memory, r.addr))
        for i in range(2, 7):
            r = req.ranges[i]
            r.handle = memoryview(req.memory)[r.addr : r.addr + r.length]
        req.ranges[12].handle = output
        spec = build_fused_attn_prefill(2, 16, 36, 4, 2)
        for r, rs in zip(req.ranges, spec.range_specs, strict=True):
            if r.kind == RangeKind.DEV_DRAM:
                r.dims = rs.shape
        pid = dev.load_program(spec.blob)
        dev.activate_program(pid)
        controller.fail_execute = fail
        for _ in range(2):
            if fail:
                with pytest.raises(IspError, match="program returned"):
                    dev.submit_execute(pid, req.ranges)
                assert output == bytes(len(output))
            else:
                tid = dev.submit_execute(pid, req.ranges)
                assert dev.wait_task(tid) == Status.OK
                got = torch.frombuffer(output, dtype=torch.float32).reshape(
                    req.expected.shape
                )
                torch.testing.assert_close(got, req.expected, atol=1e-4, rtol=1e-4)
        dev.delete_program(pid)
        dev.free_pages(held, 250)
        dev.free_pages(kv_lba, 4)
        assert dev.alloc_pages(256) == 0
    finally:
        dev.close()
    assert not controller.registered and not controller.programs


@pytest.mark.parametrize("layout", ["contiguous", "host_table", "slm_table"])
def test_femu_bounds_execution_span_and_recovers_registration(
    slm_controller: tuple[SlmController, FemuDeviceConfig],
    gpu_server_sock: str,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
) -> None:
    """Sparse placement and registration failure preserve KV and output parity."""
    controller, config = slm_controller
    monkeypatch.setenv("SIMTSSD_GPU_SOCK", gpu_server_sock)
    req = make_request(paged=layout != "contiguous")
    dev = FemuIspDevice(config)
    try:
        kv_pages = (len(req.memory) + 4095) // 4096
        prefix = dev.alloc_pages(8)
        lba = dev.alloc_pages(kv_pages)
        dev.free_pages(prefix, 8)
        # Keep KV above staging to detect a truncated MRS that only includes
        # descriptors and host operands but omits the highest KV page.
        for r in req.ranges[:2]:
            if r.flags:
                pages = (r.length + r.page_bytes - 1) // r.page_bytes
                offsets = struct.unpack_from(f"<{pages}Q", req.memory, r.addr)
                struct.pack_into(
                    f"<{pages}Q",
                    req.memory,
                    r.addr,
                    *[offset + lba * 4096 for offset in offsets],
                )
            r.addr += lba * 4096
        dev.wait_task(dev.submit_write(lba, bytes(req.memory)))
        if layout == "host_table":
            for r in req.ranges[:2]:
                pages = (r.length + r.page_bytes - 1) // r.page_bytes
                r.handle = list(
                    struct.unpack_from(f"<{pages}Q", req.memory, r.addr - lba * 4096)
                )
        for r in req.ranges[2:7]:
            r.handle = memoryview(req.memory)[r.addr : r.addr + r.length]
        output = bytearray(req.ranges[12].length)
        req.ranges[12].handle = output
        spec = build_fused_attn_prefill(2, 16, 36, 4, 2)
        for r, rs in zip(req.ranges, spec.range_specs, strict=True):
            if r.kind == RangeKind.DEV_DRAM:
                r.dims = rs.shape
        pid = dev.load_program(spec.blob)
        dev.activate_program(pid)

        def execute() -> None:
            """Check public completion and numerical result after each relocation."""
            assert dev.wait_task(dev.submit_execute(pid, req.ranges)) == Status.OK
            got = torch.frombuffer(output, dtype=torch.float32).reshape(
                req.expected.shape
            )
            torch.testing.assert_close(got, req.expected, atol=1e-4, rtol=1e-4)

        if layout == "host_table":
            table = req.ranges[0].handle
            assert isinstance(table, list)
            saved = table[-1]
            table[-1] = config.capacity_bytes - 4
            with pytest.raises(IspError, match="KV window outside SLM"):
                execute()
            assert output == bytes(len(output))
            table[-1] = saved
        execute()
        execute()
        counters = dev.counters()
        assert counters["cp_range_bytes"] < config.capacity_bytes // 4
        assert counters["cp_mrs_registrations"] == 1
        # Occupied unrelated pages move staging upward, then freeing them must
        # allow the registration to shrink again without reading stale output.
        held = dev.alloc_pages(8)
        controller.fail_registration = True
        before = bytes(output)
        with pytest.raises(IspError, match="registration failure"):
            execute()
        assert bytes(output) == before
        controller.fail_registration = False
        execute()
        dev.free_pages(held, 8)
        execute()
        assert dev.counters()["cp_mrs_registrations"] == 3
        dev.free_pages(lba, kv_pages)
        assert dev.alloc_pages(config.capacity_bytes // 4096) == 0
    finally:
        dev.close()
    assert not controller.registered and not controller.programs


def test_femu_factory_selects_slm_device(
    slm_controller: tuple[SlmController, FemuDeviceConfig],
) -> None:
    _, device_config = slm_controller
    config = SimtssdL2AdapterConfig.from_dict(
        {
            "device_type": "femu",
            "dev_path": device_config.dev_path,
            "compute_path": device_config.compute_path,
            "capacity_mb": 1,
        }
    )
    adapter = create_l2_adapter_from_registry(config)
    try:
        assert isinstance(adapter.debug_get_device(), FemuIspDevice)
        assert adapter.caps().dram_bytes == 1 << 20
    finally:
        adapter.close()


@pytest.mark.parametrize("missing", ["dev_path", "compute_path"])
def test_femu_config_requires_both_namespaces(missing: str) -> None:
    config = {"device_type": "femu", "dev_path": "/dev/slm", "compute_path": "/dev/cp"}
    del config[missing]
    with pytest.raises(ValueError, match=missing):
        SimtssdL2AdapterConfig.from_dict(config)


def test_femu_rejects_capacity_larger_than_namespace(
    slm_controller: tuple[SlmController, FemuDeviceConfig],
) -> None:
    controller, config = slm_controller
    with pytest.raises(IspError, match="exceeds FEMU SLM"):
        FemuIspDevice(FemuDeviceConfig(config.dev_path, config.compute_path, 2 << 20))
    assert not controller.registered
