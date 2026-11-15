# SPDX-License-Identifier: Apache-2.0
"""Cross-validation of the FEMU CSD shared-library plugin (the hetgpu
engine as FEMU's CSD loads it) against the Python reference.

The test compiles femu-simtssd/simtssd_csd_plugin.c with plain gcc,
builds the FemuCsdArgs the CSD layer would pass (MRS-resolved buffers +
packed SIMT SSD descriptors), and compares the fused attention output
against reference_fused_attention. Skipped when gcc or a CUDA device
is unavailable.
"""

# Standard
import ctypes
import pathlib
import shutil
import struct
import subprocess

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


def test_csd_plugin_matches_python_reference(plugin_so) -> None:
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
    o_final = torch.zeros(HEADS, q_rows, D)
    merged = torch.zeros(HEADS, N_CTX + N_Q, D)
    scores = torch.zeros(HEADS, q_rows, N_CTX + N_Q)
    probs = torch.zeros(HEADS, q_rows, N_CTX + N_Q)

    # The KV MRS: pre K + pre V + the two page tables, contiguous.
    kv_len = N_CTX * HEADS * D * 4
    page_bytes = 16 * HEADS * D * 4
    blob = torch.cat([pre_k, pre_v]).contiguous()
    table_k = [i * page_bytes for i in range((N_CTX + 15) // 16)]
    table_v = [kv_len + off for off in table_k]
    table_buf = struct.pack(f"<{len(table_k)}Q", *table_k) + struct.pack(
        f"<{len(table_v)}Q", *table_v
    )
    table_off_k = kv_len * 2  # tables live right after K and V
    nand = bytearray(blob.numpy().tobytes() + table_buf)
    nand_view = (ctypes.c_char * len(nand)).from_buffer(nand)
    nand_addr = ctypes.addressof(nand_view)

    def pack_range(
        kind, dir_, addr, length, dims, dtype=DtypeId.FP32, page_bytes_=0, flags=0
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

    def host_ptr(t: torch.Tensor) -> int:
        """Host address of a tensor's storage."""
        return int(t.data_ptr())

    # 13 operand descriptors in the fused_attn_prefill role order.
    ranges = b"".join(
        [
            pack_range(
                0,
                1,
                table_off_k,
                kv_len,
                (HEADS, N_CTX, D),
                page_bytes_=page_bytes,
                flags=1,
            ),
            pack_range(
                0,
                1,
                table_off_k + len(table_buf) // 2,
                kv_len,
                (HEADS, N_CTX, D),
                page_bytes_=page_bytes,
                flags=1,
            ),
            pack_range(2, 1, host_ptr(app_k), app_k.numel() * 4, (HEADS, q_rows, D)),
            pack_range(2, 1, host_ptr(app_v), app_v.numel() * 4, (HEADS, q_rows, D)),
            pack_range(2, 1, host_ptr(q), q.numel() * 4, (HEADS, q_rows, D)),
            pack_range(
                2,
                1,
                host_ptr(positions),
                positions.numel() * 4,
                (N_HKVD,),
                dtype=DtypeId.INT32,
            ),
            pack_range(
                2,
                1,
                host_ptr(mask),
                mask.numel(),
                tuple(mask.shape),
                dtype=DtypeId.BOOL,
            ),
            pack_range(1, 3, host_ptr(merged), merged.numel() * 4, tuple(merged.shape)),
            pack_range(1, 3, host_ptr(merged), merged.numel() * 4, tuple(merged.shape)),
            pack_range(1, 3, host_ptr(scores), scores.numel() * 4, tuple(scores.shape)),
            pack_range(1, 3, host_ptr(probs), probs.numel() * 4, tuple(probs.shape)),
            pack_range(
                1, 3, host_ptr(merged), o_final.numel() * 4, tuple(o_final.shape)
            ),
            pack_range(
                2, 2, host_ptr(o_final), o_final.numel() * 4, (HEADS, q_rows, D)
            ),
        ]
    )

    # FemuCsdArgs: mr_addr[0] is the KV MRS; descriptors 1..12 resolve
    # to their host buffers through the same array (index = descriptor
    # index for HOST_DMA/DEV_DRAM kinds).
    mr_addrs = (ctypes.c_void_p * 13)(
        nand_addr,  # 0: KV MRS (cparam1)
        host_ptr(pre_k),  # 1: unused (pre K gathered via pages)
        host_ptr(app_k),
        host_ptr(app_v),
        host_ptr(q),
        host_ptr(positions),
        host_ptr(mask),
        host_ptr(merged),
        host_ptr(merged),
        host_ptr(scores),
        host_ptr(probs),
        host_ptr(merged),
        host_ptr(o_final),
    )
    mr_lens = (ctypes.c_longlong * 13)(len(nand), *([0] * 12))

    class _FemuCsdArgs(ctypes.Structure):
        _fields_ = [
            ("numr", ctypes.c_int),
            ("mr_addr", ctypes.POINTER(ctypes.c_void_p)),
            ("mr_len", ctypes.POINTER(ctypes.c_longlong)),
            ("cparam1", ctypes.c_longlong),
            ("cparam2", ctypes.c_longlong),
            ("data_buffer", ctypes.c_void_p),
            ("buffer_len", ctypes.c_longlong),
        ]

    # cparam2 carries the score scale as float bits.
    cparam2 = struct.unpack("<Q", struct.pack("<f4x", scale))[0]
    args = _FemuCsdArgs(
        numr=13,
        mr_addr=ctypes.cast(mr_addrs, ctypes.POINTER(ctypes.c_void_p)),
        mr_len=ctypes.cast(mr_lens, ctypes.POINTER(ctypes.c_longlong)),
        cparam1=0,
        cparam2=cparam2,
        data_buffer=ctypes.cast(
            (ctypes.c_char * len(ranges)).from_buffer_copy(ranges),
            ctypes.c_void_p,
        ),
        buffer_len=len(ranges),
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
    assert torch.allclose(o_final, expected, atol=1e-4), (
        (o_final - expected).abs().max().item()
    )
