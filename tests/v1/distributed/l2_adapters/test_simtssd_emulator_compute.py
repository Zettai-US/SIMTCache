# SPDX-License-Identifier: Apache-2.0
"""Compute-path tests: interpreter ops and fused attention parity."""

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.emulator import (
    EmulatedDeviceConfig,
    EmulatedIspDevice,
)
from lmcache.v1.distributed.l2_adapters.simtssd.programs.fused_attn import (
    build_fused_attn_prefill,
)
from lmcache.v1.distributed.l2_adapters.simtssd.programs.kv_filter_merge import (
    build_kv_filter_merge,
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
    RangeKind,
    Status,
)

HEADS, D = 2, 16


def host_range(
    t: torch.Tensor, dtype: DtypeId | None = None, write: bool = False
) -> MemoryRange:
    """HOST_DMA range wrapping a tensor handle (zero-copy).

    Args:
        t: The backing tensor.
        dtype: Protocol dtype (defaults from the tensor dtype).
        write: Whether the device writes into the tensor.

    Returns:
        The operand descriptor.
    """
    if dtype is None:
        dtype = {
            torch.float32: DtypeId.FP32,
            torch.bool: DtypeId.BOOL,
            torch.int32: DtypeId.INT32,
        }[t.dtype]
    return MemoryRange(
        kind=RangeKind.HOST_DMA,
        dir_=RangeDir.WRITE if write else RangeDir.READ,
        addr=0,
        length=t.numel() * dtype.itemsize,
        dtype=dtype,
        dims=tuple(t.shape),
        handle=t,
    )


def store_tensor(dev: EmulatedIspDevice, t: torch.Tensor) -> MemoryRange:
    """Store a tensor on NAND and return its read range.

    Args:
        dev: The device.
        t: Tensor to persist (fp32).

    Returns:
        The NAND operand descriptor.
    """
    raw = t.contiguous().numpy().tobytes()
    lba = dev.alloc_pages((len(raw) + 4095) // 4096)
    tid = dev.submit_write(lba, raw)
    assert dev.wait_task(tid, timeout_s=10.0) == Status.OK
    return MemoryRange(
        kind=RangeKind.NAND_LBA,
        dir_=RangeDir.READ,
        addr=lba * 4096,
        length=len(raw),
        dtype=DtypeId.FP32,
        dims=tuple(t.shape),
    )


def dram_range(shape: tuple[int, ...]) -> MemoryRange:
    """A DEV_DRAM scratch range.

    Args:
        shape: Scratch tensor shape.

    Returns:
        The operand descriptor.
    """
    return MemoryRange(
        kind=RangeKind.DEV_DRAM,
        dir_=RangeDir.READ | RangeDir.WRITE,
        addr=0,
        length=0,
        dtype=DtypeId.FP32,
        dims=shape,
    )


@pytest.fixture
def dev() -> EmulatedIspDevice:
    """A small emulated device, closed on teardown."""
    dev = EmulatedIspDevice(
        EmulatedDeviceConfig(capacity_mb=4, page_size=4096, channels=2)
    )
    yield dev
    dev.close()


def test_filter_merge_program(dev: EmulatedIspDevice) -> None:
    g = torch.Generator().manual_seed(1)
    n_ctx, n_hkvd, n_q = 8, 2, 1
    pre = torch.randn(HEADS, n_ctx, D, generator=g)
    app = torch.randn(HEADS, n_hkvd + n_q, D, generator=g)
    positions = torch.tensor([2, 6], dtype=torch.int32)

    spec = build_kv_filter_merge(HEADS, D, n_ctx, n_hkvd, n_q)
    pid = dev.load_program(spec.blob)
    dev.activate_program(pid)
    k_out = torch.zeros(HEADS, n_ctx + n_q, D)
    v_out = torch.zeros(HEADS, n_ctx + n_q, D)
    ranges = [
        store_tensor(dev, pre),
        store_tensor(dev, pre),
        host_range(app),
        host_range(app),
        host_range(positions, DtypeId.INT32),
        host_range(k_out, write=True),
        host_range(v_out, write=True),
    ]
    tid = dev.submit_execute(pid, ranges)
    assert dev.wait_task(tid, timeout_s=10.0) == Status.OK

    expected = merge_kv(pre, app, positions.to(torch.long), n_ctx, n_q)
    assert torch.allclose(k_out, expected, atol=1e-6)
    assert torch.allclose(v_out, expected, atol=1e-6)


def test_fused_attn_parity(dev: EmulatedIspDevice) -> None:
    g = torch.Generator().manual_seed(2)
    n_ctx, n_hkvd, n_q = 16, 4, 2
    pre_k = torch.randn(HEADS, n_ctx, D, generator=g)
    pre_v = torch.randn(HEADS, n_ctx, D, generator=g)
    app_k = torch.randn(HEADS, n_hkvd + n_q, D, generator=g)
    app_v = torch.randn(HEADS, n_hkvd + n_q, D, generator=g)
    q = torch.randn(HEADS, n_hkvd + n_q, D, generator=g)
    positions = torch.tensor([1, 5, 9, 12], dtype=torch.int32)
    mask = build_jagged_mask(positions.to(torch.long), n_ctx, n_q)
    o_final = torch.zeros(HEADS, n_hkvd + n_q, D)

    spec = build_fused_attn_prefill(
        num_heads=HEADS, head_dim=D, n_ctx=n_ctx, n_hkvd=n_hkvd, n_q=n_q
    )
    pid = dev.load_program(spec.blob)
    dev.activate_program(pid)
    ranges = [
        store_tensor(dev, pre_k),
        store_tensor(dev, pre_v),
        host_range(app_k),
        host_range(app_v),
        host_range(q),
        host_range(positions, DtypeId.INT32),
        host_range(mask),
        dram_range((HEADS, n_ctx + n_q, D)),
        dram_range((HEADS, n_ctx + n_q, D)),
        dram_range((HEADS, n_hkvd + n_q, n_ctx + n_q)),
        dram_range((HEADS, n_hkvd + n_q, n_ctx + n_q)),
        dram_range((HEADS, n_hkvd + n_q, D)),
        host_range(o_final, write=True),
    ]
    tid = dev.submit_execute(pid, ranges)
    assert dev.wait_task(tid, timeout_s=10.0) == Status.OK

    k_merged = merge_kv(pre_k, app_k, positions.to(torch.long), n_ctx, n_q)
    v_merged = merge_kv(pre_v, app_v, positions.to(torch.long), n_ctx, n_q)
    expected = reference_fused_attention(q, k_merged, v_merged, mask, spec.scale)
    assert torch.allclose(o_final, expected, atol=1e-4)


def test_execute_rejects_unknown_program(dev: EmulatedIspDevice) -> None:
    with pytest.raises(IspError) as exc:
        dev.submit_execute(1234, [])
    assert exc.value.status == Status.INVALID_PROGRAM


def test_execute_requires_handle_for_host_writes(dev: EmulatedIspDevice) -> None:
    spec = build_kv_filter_merge(HEADS, D, 4, 1, 1)
    pid = dev.load_program(spec.blob)
    dev.activate_program(pid)
    no_handle_out = MemoryRange(
        kind=RangeKind.HOST_DMA,
        dir_=RangeDir.WRITE,
        addr=0,
        length=HEADS * 5 * D * 4,
        dtype=DtypeId.FP32,
        dims=(HEADS, 5, D),
        handle=None,
    )
    ranges = [host_range(torch.zeros(HEADS, 4, D))] * 6 + [no_handle_out]
    with pytest.raises(IspError) as exc:
        dev.submit_execute(pid, ranges)
    assert exc.value.status == Status.INVALID_RANGE


def test_pcie_counters_are_o1(dev: EmulatedIspDevice) -> None:
    """PCIe egress equals the output bytes, independent of context length."""
    n_ctx, n_hkvd, n_q = 64, 4, 2
    spec = build_fused_attn_prefill(
        num_heads=HEADS, head_dim=D, n_ctx=n_ctx, n_hkvd=n_hkvd, n_q=n_q
    )
    pid = dev.load_program(spec.blob)
    dev.activate_program(pid)
    q_rows = n_hkvd + n_q
    q = torch.randn(HEADS, q_rows, D)
    app = torch.randn(HEADS, q_rows, D)
    positions = torch.arange(n_hkvd, dtype=torch.int32)
    mask = build_jagged_mask(positions.to(torch.long), n_ctx, n_q)
    o_final = torch.zeros(HEADS, q_rows, D)
    zero_pre = MemoryRange(
        kind=RangeKind.NAND_LBA,
        dir_=RangeDir.READ,
        addr=0,
        length=HEADS * n_ctx * D * 4,
        dtype=DtypeId.FP32,
        dims=(HEADS, n_ctx, D),
    )
    ranges = [
        zero_pre,
        zero_pre,
        host_range(app),
        host_range(app),
        host_range(q),
        host_range(positions, DtypeId.INT32),
        host_range(mask),
        dram_range((HEADS, n_ctx + n_q, D)),
        dram_range((HEADS, n_ctx + n_q, D)),
        dram_range((HEADS, q_rows, n_ctx + n_q)),
        dram_range((HEADS, q_rows, n_ctx + n_q)),
        dram_range((HEADS, q_rows, D)),
        host_range(o_final, write=True),
    ]
    tid = dev.submit_execute(pid, ranges)
    dev.wait_task(tid, timeout_s=10.0)
    counters = dev.counters()
    assert counters["pcie_egress_bytes"] == o_final.numel() * 4
    assert counters["pcie_ingress_bytes"] == (
        q.numel() * 4 + app.numel() * 4 * 2 + positions.numel() * 4 + mask.numel()
    )
