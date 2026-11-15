# SPDX-License-Identifier: Apache-2.0
"""Cross-validation of the FEMU CSD shared-library plugin (the hetgpu
engine as FEMU's CSD loads it) against the Python reference.

The test compiles femu-simtssd/simtssd_csd_plugin.c with plain gcc and
drives `simtssd_fused_main` with the FemuCsdArgs the CSD layer would
pass: one AFDM MRS holding the KV blob (16-token pages + page tables),
the host operand staging regions, and the 13 packed MemoryRange
descriptors (cparam2 = descriptor offset). Skipped when gcc or a CUDA
device is unavailable.
"""

# Standard
import ctypes
import os
import pathlib
import shutil
import struct
import subprocess
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import DtypeId
from lmcache.v1.distributed.l2_adapters.simtssd.programs.reference import (
    build_jagged_mask,
    merge_kv,
    reference_fused_attention,
)

_REPO = pathlib.Path(__file__).resolve().parents[4]
_ENGINE_DIR = _REPO / "femu-simtssd"

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or shutil.which("gcc") is None,
    reason="needs a CUDA device and gcc",
)

HEADS, D = 2, 16
N_CTX, N_HKVD, N_Q = 36, 4, 2


@pytest.fixture(scope="module")
def gpu_server_sock(tmp_path_factory):
    """Build and run the out-of-process GPU compute server."""
    tmp = tmp_path_factory.mktemp("simtssd_gpu_server")
    binp = tmp / "gpu_server"
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-O1",
            "-I",
            str(_ENGINE_DIR),
            str(_ENGINE_DIR / "gpu_server.c"),
            "-ldl",
            "-lm",
            "-lpthread",
            "-o",
            str(binp),
        ],
        check=True,
        capture_output=True,
    )
    sock = tmp / "simtssd-gpu.sock"
    proc = subprocess.Popen(
        [str(binp)],
        env={"SIMTSSD_GPU_SOCK": str(sock), "PATH": "/usr/bin:/bin",
             "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:"
                                "/usr/local/cuda/targets/x86_64-linux/lib"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # the plugin reads the socket path from the environment too
    os.environ["SIMTSSD_GPU_SOCK"] = str(sock)
    for _ in range(100):
        if sock.exists():
            break
        time.sleep(0.05)
    try:
        yield str(sock)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.fixture(scope="module")
def plugin_so(tmp_path_factory):
    """Compile the CSD plugin to a shared object."""
    tmp = tmp_path_factory.mktemp("simtssd_csd_plugin")
    so = tmp / "libsimtssd_csd_plugin.so"
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-O1",
            "-fPIC",
            "-shared",
            "-I",
            str(_ENGINE_DIR),
            str(_ENGINE_DIR / "simtssd_csd_plugin.c"),
            "-ldl",
            "-lm",
            "-o",
            str(so),
        ],
        check=True,
        capture_output=True,
    )
    return ctypes.CDLL(str(so))


def test_csd_plugin_matches_python_reference(plugin_so, gpu_server_sock) -> None:
    """The CSD plugin's fused output equals the host reference."""
    scale = D**-0.5

    g = torch.Generator().manual_seed(31)
    q_rows = N_HKVD + N_Q
    pre_k = torch.randn(HEADS, N_CTX, D, generator=g)
    pre_v = torch.randn(HEADS, N_CTX, D, generator=g)
    app_k = torch.randn(HEADS, q_rows, D, generator=g)
    app_v = torch.randn(HEADS, q_rows, D, generator=g)
    q = torch.randn(HEADS, q_rows, D, generator=g)
    positions = torch.tensor([1, 5, 9, 12], dtype=torch.int32)
    mask = build_jagged_mask(positions.to(torch.long), N_CTX, N_Q)
    ofinal_bytes = q_rows * HEADS * D * 4

    # Single AFDM layout: [KV blob][tables][app K/V][Q][POS][MASK]
    # [13 descriptors][O_final], matching the guest embed layout.
    page_bytes = 16 * HEADS * D * 4
    kv_len = N_CTX * HEADS * D * 4
    blob = torch.cat([pre_k, pre_v]).contiguous()
    n_pages = (N_CTX + 15) // 16
    table_k = struct.pack(f"<{n_pages}Q", *[i * page_bytes
                                            for i in range(n_pages)])
    table_v = struct.pack(
        f"<{n_pages}Q", *[kv_len + i * page_bytes for i in range(n_pages)]
    )  # V pages start at kv_len
    appk = app_k.numpy().tobytes()
    appv = app_v.numpy().tobytes()
    qb = q.numpy().tobytes()
    posb = positions.numpy().tobytes()
    maskb = mask.view(torch.uint8).numpy().tobytes()

    off = 0
    OFF_KV = off
    off += kv_len  # K tensor
    off += kv_len  # V tensor
    OFF_TK = off
    off += len(table_k)
    OFF_TV = off
    off += len(table_v)
    OFF_APPK = off
    off += len(appk)
    OFF_APPV = off
    off += len(appv)
    OFF_Q = off
    off += len(qb)
    OFF_POS = off
    off += len(posb)
    OFF_MASK = off
    off += len(maskb)
    OFF_DESC = (off + 7) // 8 * 8
    off += 13 * 64
    OFF_OFINAL = (off + 4095) // 4096 * 4096
    afdm_size = (OFF_OFINAL + ofinal_bytes + 4095) // 4096 * 4096

    def pack_range(
        kind, dir_, addr, length, dims, dtype=DtypeId.FP32,
        page_bytes_=0, flags=0,
    ):
        """Pack one MemoryRange descriptor."""
        dims = list(dims) + [0] * (8 - len(dims))
        return struct.pack(
            "<BBBB4xQQ8IIH2x",
            kind,
            dir_,
            len(dims),
            int(dtype),
            addr,
            length,
            *dims,
            page_bytes_,
            flags,
        )

    descs = b"".join(
        [
            pack_range(0, 1, OFF_TK, kv_len, (HEADS, N_CTX, D),
                       page_bytes_=page_bytes, flags=1),
            pack_range(0, 1, OFF_TV, kv_len, (HEADS, N_CTX, D),
                       page_bytes_=page_bytes, flags=1),
            pack_range(2, 1, OFF_APPK, len(appk), (HEADS, q_rows, D)),
            pack_range(2, 1, OFF_APPV, len(appv), (HEADS, q_rows, D)),
            pack_range(2, 1, OFF_Q, len(qb), (HEADS, q_rows, D)),
            pack_range(2, 1, OFF_POS, len(posb), (N_HKVD,),
                       dtype=DtypeId.INT32),
            pack_range(2, 1, OFF_MASK, len(maskb), (q_rows, N_CTX + N_Q),
                       dtype=DtypeId.BOOL),
            pack_range(1, 3, OFF_KV, kv_len, (HEADS, N_CTX + N_Q, D)),
            pack_range(1, 3, OFF_KV, kv_len, (HEADS, N_CTX + N_Q, D)),
            pack_range(1, 3, OFF_KV, q_rows * (N_CTX + N_Q) * 4,
                       (HEADS, q_rows, N_CTX + N_Q)),
            pack_range(1, 3, OFF_KV, q_rows * (N_CTX + N_Q) * 4,
                       (HEADS, q_rows, N_CTX + N_Q)),
            pack_range(1, 3, OFF_KV, ofinal_bytes, (HEADS, q_rows, D)),
            pack_range(2, 2, OFF_OFINAL, ofinal_bytes, (HEADS, q_rows, D)),
        ]
    )

    afdm = bytearray(afdm_size)

    def put(off_, data):
        afdm[off_:off_ + len(data)] = data

    put(OFF_KV, blob.numpy().tobytes())
    put(OFF_TK, table_k)
    put(OFF_TV, table_v)
    put(OFF_APPK, appk)
    put(OFF_APPV, appv)
    put(OFF_Q, qb)
    put(OFF_POS, posb)
    put(OFF_MASK, maskb)
    put(OFF_DESC, descs)

    afdm_view = (ctypes.c_char * len(afdm)).from_buffer(afdm)

    class _FemuCsdArgs(ctypes.Structure):
        _pack_ = 1  # matches FEMU's QEMU_PACKED FemuCsdArgs
        _fields_ = [
            ("numr", ctypes.c_int),
            ("mr_addr", ctypes.POINTER(ctypes.c_void_p)),
            ("mr_len", ctypes.POINTER(ctypes.c_longlong)),
            ("cparam1", ctypes.c_longlong),
            ("cparam2", ctypes.c_longlong),
            ("data_buffer", ctypes.c_void_p),
            ("buffer_len", ctypes.c_longlong),
        ]

    mr_addr = ctypes.cast(
        ctypes.pointer(ctypes.c_void_p(ctypes.addressof(afdm_view))),
        ctypes.POINTER(ctypes.c_void_p),
    )
    mr_len = ctypes.cast(
        ctypes.pointer(ctypes.c_longlong(len(afdm))),
        ctypes.POINTER(ctypes.c_longlong),
    )
    args = _FemuCsdArgs(
        numr=1,
        mr_addr=mr_addr,
        mr_len=mr_len,
        cparam1=0,
        cparam2=OFF_DESC,
        data_buffer=ctypes.cast(
            ctypes.create_string_buffer(gpu_server_sock.encode()),
            ctypes.c_void_p,
        ),
        buffer_len=len(gpu_server_sock),
    )

    lib = plugin_so
    lib.simtssd_fused_main.restype = ctypes.c_int64
    lib.simtssd_fused_main.argtypes = [ctypes.c_void_p]
    rc = lib.simtssd_fused_main(ctypes.byref(args))
    assert rc == 0, f"simtssd_fused_main failed: {rc}"
    torch.cuda.synchronize()

    k_merged = merge_kv(pre_k, app_k, positions.to(torch.long), N_CTX, N_Q)
    v_merged = merge_kv(pre_v, app_v, positions.to(torch.long), N_CTX, N_Q)
    expected = reference_fused_attention(q, k_merged, v_merged, mask, scale)
    got = torch.frombuffer(
        bytearray(afdm[OFF_OFINAL:OFF_OFINAL + ofinal_bytes]),
        dtype=torch.float32,
    ).reshape(HEADS, q_rows, D)
    assert torch.allclose(got, expected, atol=1e-4), (
        (got - expected).abs().max().item()
    )
