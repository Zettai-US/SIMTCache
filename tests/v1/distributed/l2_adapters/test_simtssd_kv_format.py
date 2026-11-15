# SPDX-License-Identifier: Apache-2.0
"""Tests for the SIMT KV device-native 16-token page format."""

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.emulator import (
    EmulatedDeviceConfig,
    EmulatedIspDevice,
)
from lmcache.v1.distributed.l2_adapters.simtssd.kv_format import (
    DEFAULT_PAGE_TOKENS,
    KVFormat,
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
    MemoryRange,
    RangeDir,
    RangeFlags,
    RangeKind,
    Status,
)

HEADS, D = 2, 16


class TestKVFormat:
    def test_default_page_tokens_is_16(self) -> None:
        fmt = KVFormat(layers=2, heads=2, head_dim=8)
        assert fmt.page_tokens == DEFAULT_PAGE_TOKENS == 16
        assert fmt.token_bytes == 2 * 8 * 4
        assert fmt.page_bytes == 16 * fmt.token_bytes

    def test_kv_span_layout(self) -> None:
        fmt = KVFormat(layers=2, heads=2, head_dim=8)
        n_tokens = 40
        k0 = fmt.kv_span(0, 0, n_tokens)
        v0 = fmt.kv_span(0, 1, n_tokens)
        k1 = fmt.kv_span(1, 0, n_tokens)
        tensor = n_tokens * fmt.token_bytes
        assert k0 == (0, tensor)
        assert v0 == (tensor, tensor)
        assert k1 == (2 * tensor, tensor)

    def test_page_table_offsets(self) -> None:
        fmt = KVFormat(layers=1, heads=1, head_dim=4)
        n_tokens = 35  # 3 pages: 16 + 16 + 3
        base = 4096
        table = fmt.page_table(n_tokens, base, fmt.kv_span(0, 0, n_tokens))
        assert len(table) == 3
        assert table[0] == base
        assert table[1] == base + fmt.page_bytes
        assert table[2] == base + 2 * fmt.page_bytes

    def test_rejects_non_positive_geometry(self) -> None:
        with pytest.raises(ValueError):
            KVFormat(layers=0, heads=1, head_dim=4)


class TestPageIndirect:
    def test_gathered_attention_parity(self) -> None:
        """Fused attention over 16-token gathered pages matches the
        contiguous-blob reference."""
        g = torch.Generator().manual_seed(5)
        n_ctx, n_hkvd, n_q = 36, 4, 2
        fmt = KVFormat(layers=1, heads=HEADS, head_dim=D)
        dev = EmulatedIspDevice(
            EmulatedDeviceConfig(capacity_mb=2, page_size=4096, channels=2)
        )
        try:
            pre_k = torch.randn(HEADS, n_ctx, D, generator=g)
            pre_v = torch.randn(HEADS, n_ctx, D, generator=g)
            blob = torch.cat([pre_k, pre_v]).unsqueeze(0)  # [1, 2, H, T, D]
            raw = blob.contiguous().numpy().tobytes()
            lba = dev.alloc_pages((len(raw) + 4095) // 4096)
            dev.wait_task(dev.submit_write(lba, raw), timeout_s=10.0)
            base = lba * 4096

            def table(kv: int) -> list[int]:
                """Page offsets of one stored tensor."""
                return fmt.page_table(
                    n_ctx, base, fmt.kv_span(0, kv, n_ctx)
                )

            spec = build_fused_attn_prefill(
                num_heads=HEADS, head_dim=D, n_ctx=n_ctx, n_hkvd=n_hkvd, n_q=n_q
            )
            pid = dev.load_program(spec.blob)
            dev.activate_program(pid)

            def host(t, dtype, write=False):
                """HOST_DMA range for a tensor."""
                return MemoryRange(
                    kind=RangeKind.HOST_DMA,
                    dir_=RangeDir.WRITE if write else RangeDir.READ,
                    addr=0,
                    length=t.numel() * dtype.itemsize,
                    dtype=dtype,
                    dims=tuple(t.shape),
                    handle=t,
                )

            def dram(shape):
                """DEV_DRAM scratch range."""
                return MemoryRange(
                    kind=RangeKind.DEV_DRAM,
                    dir_=RangeDir.READ | RangeDir.WRITE,
                    addr=0,
                    length=0,
                    dtype=DtypeId.FP32,
                    dims=shape,
                )

            def indirect(kv: int) -> MemoryRange:
                """A PAGE_INDIRECT NAND range over 16-token pages."""
                return MemoryRange(
                    kind=RangeKind.NAND_LBA,
                    dir_=RangeDir.READ,
                    addr=0,
                    length=n_ctx * fmt.token_bytes,
                    dtype=DtypeId.FP32,
                    dims=(HEADS, n_ctx, D),
                    flags=RangeFlags.PAGE_INDIRECT,
                    page_bytes=fmt.page_bytes,
                    handle=table(kv),
                )

            app_k = torch.randn(HEADS, n_hkvd + n_q, D, generator=g)
            app_v = torch.randn(HEADS, n_hkvd + n_q, D, generator=g)
            q = torch.randn(HEADS, n_hkvd + n_q, D, generator=g)
            positions = torch.tensor([1, 5, 9, 12], dtype=torch.int32)
            mask = build_jagged_mask(positions.to(torch.long), n_ctx, n_q)
            o_final = torch.zeros(HEADS, n_hkvd + n_q, D)
            tid = dev.submit_execute(
                pid,
                [
                    indirect(0),
                    indirect(1),
                    host(app_k, DtypeId.FP32),
                    host(app_v, DtypeId.FP32),
                    host(q, DtypeId.FP32),
                    host(positions, DtypeId.INT32),
                    host(mask, DtypeId.BOOL),
                    dram((HEADS, n_ctx + n_q, D)),
                    dram((HEADS, n_ctx + n_q, D)),
                    dram((HEADS, n_hkvd + n_q, n_ctx + n_q)),
                    dram((HEADS, n_hkvd + n_q, n_ctx + n_q)),
                    dram((HEADS, n_hkvd + n_q, D)),
                    host(o_final, DtypeId.FP32, write=True),
                ],
            )
            assert dev.wait_task(tid, timeout_s=10.0) == Status.OK

            k_merged = merge_kv(
                pre_k, app_k, positions.to(torch.long), n_ctx, n_q
            )
            v_merged = merge_kv(
                pre_v, app_v, positions.to(torch.long), n_ctx, n_q
            )
            expected = reference_fused_attention(
                q, k_merged, v_merged, mask, spec.scale
            )
            assert torch.allclose(o_final, expected, atol=1e-4)
            # 36 tokens / 16-token pages -> 3 pages per tensor gather.
            assert dev.counters()["nand_pages_read"] >= 3
        finally:
            dev.close()

    def test_rejects_missing_table(self) -> None:
        dev = EmulatedIspDevice(
            EmulatedDeviceConfig(capacity_mb=1, page_size=4096, channels=2)
        )
        try:
            spec = build_fused_attn_prefill(
                num_heads=HEADS, head_dim=D, n_ctx=16, n_hkvd=1, n_q=1
            )
            pid = dev.load_program(spec.blob)
            dev.activate_program(pid)
            bad = MemoryRange(
                kind=RangeKind.NAND_LBA,
                dir_=RangeDir.READ,
                addr=0,
                length=16 * HEADS * D * 4,
                dtype=DtypeId.FP32,
                dims=(HEADS, 16, D),
                flags=RangeFlags.PAGE_INDIRECT,
                page_bytes=0,
            )
            with pytest.raises(Exception) as exc:
                dev.submit_execute(pid, [bad] * 13)
            assert "page_bytes" in str(exc.value)
        finally:
            dev.close()


def test_adapter_kv_format_page_tables() -> None:
    """Adapter store with kv_format records 16-token page tables and
    round-trips the payload byte-identically."""
    # Standard
    import time
    from typing import cast

    # First Party
    from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
    from lmcache.v1.distributed.l2_adapters.simtssd.kv_format import KVFormat
    from lmcache.v1.distributed.l2_adapters.simtssd_l2_adapter import (
        SimtssdL2Adapter,
        SimtssdL2AdapterConfig,
    )
    from lmcache.v1.memory_management import MemoryObj

    class _Buf:
        """Minimal MemoryObj stand-in exposing ``byte_array``."""

        def __init__(self, data: bytes) -> None:
            self._data = bytearray(data)

        @property
        def byte_array(self) -> memoryview:
            """Raw payload bytes."""
            return memoryview(self._data)

        def get_size(self) -> int:
            """Payload size in bytes."""
            return len(self._data)

    fmt = KVFormat(layers=2, heads=2, head_dim=8)  # page_tokens defaults to 16
    n_tokens = 36  # 3 pages per (layer, kv) tensor
    blob = torch.arange(
        2 * 2 * 2 * n_tokens * 8, dtype=torch.float32
    ).reshape(2, 2, 2, n_tokens, 8)
    payload = blob.numpy().tobytes()

    adp = SimtssdL2Adapter(
        SimtssdL2AdapterConfig(
            device_type="emulator",
            capacity_mb=1,
            kv_format={
                "layers": 2,
                "heads": 2,
                "head_dim": 8,
            },
        )
    )
    try:
        key = ObjectKey(chunk_hash=b"\x11", model_name="llama", kv_rank=0)
        tid = adp.submit_store_task(
            [key], cast("list[MemoryObj]", [_Buf(payload)])
        )
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if tid in adp.pop_completed_store_tasks():
                break
            time.sleep(0.005)
        else:
            pytest.fail("store did not complete")

        loc = adp.debug_get_location(key)
        assert loc is not None
        lba, size = loc
        assert size == len(payload)
        base = lba * 4096
        table = adp.debug_get_kv_table(key, layer=1, kv=0)
        assert table is not None and len(table) == 3
        expected_span = fmt.kv_span(1, 0, n_tokens)
        assert table[0] == base + expected_span[0]
        assert table[1] == base + expected_span[0] + fmt.page_bytes

        out = _Buf(b"\x00" * len(payload))
        tid = adp.submit_load_task(
            [key], cast("list[MemoryObj]", [out])
        )
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if adp.query_load_result(tid) is not None:
                break
            time.sleep(0.005)
        else:
            pytest.fail("load did not complete")
        assert bytes(out.byte_array) == payload
        assert adp.debug_get_kv_table(key, layer=0, kv=1) is not None
    finally:
        adp.close()
