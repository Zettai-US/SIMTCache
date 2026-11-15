# SPDX-License-Identifier: Apache-2.0
"""Cross-validation of the FEMU hetgpu engine (C) against the Python
reference: the repo's femu-simtssd/simtssd_engine.c is compiled to a
shared object at test time and executes the fused attention program
the FEMU vendor command would drive.

Skipped when gcc or a CUDA device is unavailable.
"""

# Standard
import ctypes
import pathlib
import shutil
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
def engine_so(tmp_path_factory):
    """Compile simtssd_engine.c to a shared object."""
    tmp = tmp_path_factory.mktemp("femu_engine")
    so = tmp / "libsimtssd_engine.so"
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-O1",
            "-fPIC",
            "-shared",
            "-I",
            str(_ENGINE_DIR),
            str(_ENGINE_DIR / "simtssd_engine.c"),
            "-ldl",
            "-lm",
            "-o",
            str(so),
        ],
        check=True,
        capture_output=True,
    )
    return ctypes.CDLL(str(so))


def _build_fused_blob() -> bytes:
    """Build the fused program blob via the Python builder."""
    # First Party
    from lmcache.v1.distributed.l2_adapters.simtssd.programs.fused_attn import (
        build_fused_attn_prefill,
    )

    spec = build_fused_attn_prefill(
        num_heads=HEADS, head_dim=D, n_ctx=N_CTX, n_hkvd=N_HKVD, n_q=N_Q
    )
    return spec.blob, spec.scale


def _run_c_engine(engine_so, blob, scale) -> torch.Tensor:
    """Drive the C engine exactly as the FEMU vendor command would."""
    g = torch.Generator().manual_seed(21)
    q_rows = N_HKVD + N_Q

    # Fake NAND (byte-addressed) + callbacks the FEMU glue provides.
    pre_k = torch.randn(HEADS, N_CTX, D, generator=g)
    pre_v = torch.randn(HEADS, N_CTX, D, generator=g)
    blob_kv = torch.cat([pre_k, pre_v]).unsqueeze(0)
    nand = bytearray(blob_kv.contiguous().numpy().tobytes())

    nand_view = (ctypes.c_char * len(nand)).from_buffer(nand)

    @ctypes.CFUNCTYPE(
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64
    )
    def host_resolve(_ctx, addr, length):  # noqa: ARG001
        """Resolve a HOST_DMA 'address': direct host pointers."""
        return addr

    @ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_char),
        ctypes.c_uint64,
    )
    def read_pages(_ctx, offsets, n, page_bytes, out, total_len):  # noqa: ARG001
        """Gather NAND pages (a FEMU glue would charge latency here)."""
        out_addr = int(ctypes.cast(out, ctypes.c_void_p).value)
        nand_addr = ctypes.addressof(nand_view)
        for i in range(n):
            off = int(offsets[i])
            chunk = min(int(page_bytes), int(total_len) - i * int(page_bytes))
            if chunk <= 0:
                break
            ctypes.memmove(out_addr + i * int(page_bytes), nand_addr + off, chunk)
        return 0

    app_k = torch.randn(HEADS, q_rows, D, generator=g)
    app_v = torch.randn(HEADS, q_rows, D, generator=g)
    q = torch.randn(HEADS, q_rows, D, generator=g)
    positions = torch.tensor([1, 5, 9, 12], dtype=torch.int32)
    mask = build_jagged_mask(positions.to(torch.long), N_CTX, N_Q)
    o_final = torch.zeros(HEADS, q_rows, D)
    merged_scratch = torch.zeros(HEADS, N_CTX + N_Q, D)
    scores = torch.zeros(HEADS, q_rows, N_CTX + N_Q)
    probs = torch.zeros(HEADS, q_rows, N_CTX + N_Q)

    # Range descriptors: 64 B each, mirroring protocol.py's wire layout.
    import struct

    def pack_range(
        kind, dir_, addr, length, dims, dtype=DtypeId.FP32, page_bytes=0, flags=0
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
            page_bytes,
            flags,
        )

    kv_len = N_CTX * HEADS * D * 4
    table_k = [i * (16 * HEADS * D * 4) for i in range((N_CTX + 15) // 16)]
    table_v = [kv_len + off for off in table_k]
    table_buf = struct.pack(f"<{len(table_k)}Q", *table_k) + struct.pack(
        f"<{len(table_v)}Q", *table_v
    )
    table_keep = (ctypes.c_char * len(table_buf)).from_buffer_copy(table_buf)
    table_addr = ctypes.addressof(table_keep)

    def host_ptr(t: torch.Tensor) -> int:
        """Host 'address' of a tensor's storage."""
        return int(t.data_ptr())

    ranges_raw = b"".join(
        [
            pack_range(
                0,
                1,
                table_addr,
                kv_len,
                (HEADS, N_CTX, D),
                page_bytes=16 * HEADS * D * 4,
                flags=1,
            ),
            pack_range(
                0,
                1,
                table_addr + len(table_buf) // 2,
                kv_len,
                (HEADS, N_CTX, D),
                page_bytes=16 * HEADS * D * 4,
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
            pack_range(
                1,
                3,
                host_ptr(merged_scratch),
                merged_scratch.numel() * 4,
                tuple(merged_scratch.shape),
            ),
            pack_range(
                1,
                3,
                host_ptr(merged_scratch),
                merged_scratch.numel() * 4,
                tuple(merged_scratch.shape),
            ),
            pack_range(1, 3, host_ptr(scores), scores.numel() * 4, tuple(scores.shape)),
            pack_range(1, 3, host_ptr(probs), probs.numel() * 4, tuple(probs.shape)),
            pack_range(
                1,
                3,
                host_ptr(merged_scratch),
                o_final.numel() * 4,
                tuple(o_final.shape),
            ),
            pack_range(
                2, 2, host_ptr(o_final), o_final.numel() * 4, (HEADS, q_rows, D)
            ),
        ]
    )

    lib = engine_so
    lib.simtssd_engine_create.restype = ctypes.c_void_p
    lib.simtssd_engine_create.argtypes = [ctypes.c_int]
    lib.simtssd_engine_load_program.restype = ctypes.c_int
    lib.simtssd_engine_load_program.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
    ]
    lib.simtssd_engine_activate_program.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.simtssd_engine_execute_fused.restype = ctypes.c_int
    lib.simtssd_engine_execute_fused.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_void_p,
    ]

    eng = lib.simtssd_engine_create(0)
    assert eng, "engine create failed (CUDA init or NVRTC compile)"
    try:
        blob_buf = (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob)
        pid = lib.simtssd_engine_load_program(ctypes.c_void_p(eng), blob_buf, len(blob))
        assert pid >= 0, f"load_program failed: {pid}"
        assert lib.simtssd_engine_activate_program(ctypes.c_void_p(eng), pid) == 0

        class _Callbacks(ctypes.Structure):
            _fields_ = [
                ("ctx", ctypes.c_void_p),
                ("host_resolve", ctypes.c_void_p),
                ("read_pages", ctypes.c_void_p),
            ]

        # Keep callback objects alive for the duration of the call.
        cbs = _Callbacks(
            None,
            ctypes.cast(host_resolve, ctypes.c_void_p),
            ctypes.cast(read_pages, ctypes.c_void_p),
        )
        ranges_buf = (ctypes.c_uint8 * len(ranges_raw)).from_buffer_copy(ranges_raw)
        rc = lib.simtssd_engine_execute_fused(
            ctypes.c_void_p(eng),
            pid,
            ctypes.cast(ranges_buf, ctypes.POINTER(ctypes.c_uint8)),
            13,
            ctypes.byref(cbs),
        )
        assert rc == 0, f"execute_fused failed: {rc}"
        torch.cuda.synchronize()
        return o_final
    finally:
        lib.simtssd_engine_free(ctypes.c_void_p(eng))


def test_c_engine_matches_python_reference(engine_so) -> None:
    """The C engine's fused output equals the host reference."""
    blob, scale = _build_fused_blob()
    o = _run_c_engine(engine_so, blob, scale)
    g = torch.Generator().manual_seed(21)
    q_rows = N_HKVD + N_Q
    pre_k = torch.randn(HEADS, N_CTX, D, generator=g)
    pre_v = torch.randn(HEADS, N_CTX, D, generator=g)
    app_k = torch.randn(HEADS, q_rows, D, generator=g)
    app_v = torch.randn(HEADS, q_rows, D, generator=g)
    q = torch.randn(HEADS, q_rows, D, generator=g)
    positions = torch.tensor([1, 5, 9, 12])
    mask = build_jagged_mask(positions, N_CTX, N_Q)
    k_merged = merge_kv(pre_k, app_k, positions, N_CTX, N_Q)
    v_merged = merge_kv(pre_v, app_v, positions, N_CTX, N_Q)
    expected = reference_fused_attention(q, k_merged, v_merged, mask, D**-0.5)
    assert torch.allclose(o, expected, atol=1e-4), (o - expected).abs().max().item()
