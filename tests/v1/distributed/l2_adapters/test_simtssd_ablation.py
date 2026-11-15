# SPDX-License-Identifier: Apache-2.0
"""Ablation and timing-model tests mirroring MemLLM's waterfall counters."""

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
from lmcache.v1.distributed.l2_adapters.simtssd.programs.reference import (
    build_jagged_mask,
)
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import (
    DtypeId,
    MemoryRange,
    RangeDir,
    RangeKind,
    Status,
)

HEADS, D = 2, 16


def _host(t: torch.Tensor, dtype: DtypeId, write: bool = False) -> MemoryRange:
    """HOST_DMA range for a tensor with an explicit protocol dtype.

    Args:
        t: The backing tensor.
        dtype: Protocol dtype (controls the byte length).
        write: Whether the device writes into the tensor.

    Returns:
        The operand descriptor.
    """
    return MemoryRange(
        kind=RangeKind.HOST_DMA,
        dir_=RangeDir.WRITE if write else RangeDir.READ,
        addr=0,
        length=t.numel() * dtype.itemsize,
        dtype=dtype,
        dims=tuple(t.shape),
        handle=t,
    )


def _nand(dev: EmulatedIspDevice, t: torch.Tensor) -> MemoryRange:
    """Store a tensor on NAND and return its read range.

    Args:
        dev: The device.
        t: fp32 tensor.

    Returns:
        The operand descriptor.
    """
    raw = t.contiguous().numpy().tobytes()
    lba = dev.alloc_pages((len(raw) + 4095) // 4096)
    tid = dev.submit_write(lba, raw)
    dev.wait_task(tid, timeout_s=10.0)
    return MemoryRange(
        kind=RangeKind.NAND_LBA,
        dir_=RangeDir.READ,
        addr=lba * 4096,
        length=len(raw),
        dtype=DtypeId.FP32,
        dims=tuple(t.shape),
    )


def _dram(shape: tuple[int, ...]) -> MemoryRange:
    """A DEV_DRAM scratch range.

    Args:
        shape: Scratch shape.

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


def _run_once(**cfg) -> tuple[EmulatedIspDevice, dict[str, int], int]:
    """Run one fused execute and return (device, counters, kv_bytes).

    Args:
        **cfg: EmulatedDeviceConfig overrides (ablation switches).

    Returns:
        Device (unclosed, caller closes), counter snapshot, and the
        byte size of one precomputed K/V blob.
    """
    n_ctx, n_hkvd, n_q = 32, 2, 1
    dev = EmulatedIspDevice(
        EmulatedDeviceConfig(capacity_mb=4, page_size=4096, channels=2, **cfg)
    )
    spec = build_fused_attn_prefill(
        num_heads=HEADS, head_dim=D, n_ctx=n_ctx, n_hkvd=n_hkvd, n_q=n_q
    )
    pid = dev.load_program(spec.blob)
    dev.activate_program(pid)
    g = torch.Generator().manual_seed(3)
    q_rows = n_hkvd + n_q
    pre_k = torch.randn(HEADS, n_ctx, D, generator=g)
    pre_v = torch.randn(HEADS, n_ctx, D, generator=g)
    app = torch.randn(HEADS, q_rows, D, generator=g)
    q = torch.randn(HEADS, q_rows, D, generator=g)
    positions = torch.arange(n_hkvd, dtype=torch.int32)
    mask = build_jagged_mask(positions.to(torch.long), n_ctx, n_q)
    o_final = torch.zeros(HEADS, q_rows, D)
    tid = dev.submit_execute(
        pid,
        [
            _nand(dev, pre_k),
            _nand(dev, pre_v),
            _host(app, DtypeId.FP32),
            _host(app, DtypeId.FP32),
            _host(q, DtypeId.FP32),
            _host(positions, DtypeId.INT32),
            _host(mask, DtypeId.BOOL),
            _dram((HEADS, n_ctx + n_q, D)),
            _dram((HEADS, n_ctx + n_q, D)),
            _dram((HEADS, q_rows, n_ctx + n_q)),
            _dram((HEADS, q_rows, n_ctx + n_q)),
            _dram((HEADS, q_rows, D)),
            _host(o_final, DtypeId.FP32, write=True),
        ],
    )
    status = dev.wait_task(tid, timeout_s=10.0)
    assert status == Status.OK
    return dev, dev.counters(), pre_k.numel() * 4


@pytest.mark.parametrize("fused,expect_passes", [(True, 1), (False, 2)])
def test_fused_halves_nand_reads(fused: bool, expect_passes: int) -> None:
    """Unfused re-reads the precomputed KV (recompute + query passes)."""
    dev, counters, kv_bytes = _run_once(fused=fused)
    # Two FILTER_MERGE ops (K and V), each reading one pre blob.
    assert counters["nand_read_bytes"] == kv_bytes * 2 * expect_passes
    dev.close()


def test_per_channel_affects_stripe_traffic() -> None:
    dev_on, c_on, _ = _run_once(per_channel=True, dram_less=False)
    dev_off, c_off, _ = _run_once(per_channel=False, dram_less=False)
    # 2 stripes double the partial-output traffic vs 1 stripe.
    assert c_on["dram_traffic_bytes"] > c_off["dram_traffic_bytes"]
    dev_on.close()
    dev_off.close()


def test_dram_less_moves_traffic_to_sram() -> None:
    dev_dram, c_dram, _ = _run_once(dram_less=False)
    dev_sram, c_sram, _ = _run_once(dram_less=True)
    assert c_dram["dram_traffic_bytes"] > 0
    assert c_sram["dram_traffic_bytes"] == 0
    assert c_sram["sram_traffic_bytes"] > c_dram["sram_traffic_bytes"]
    dev_dram.close()
    dev_sram.close()


def test_timing_disabled_zero_simulated_time() -> None:
    dev, counters, _ = _run_once(timing_enabled=False)
    assert counters["simulated_time_us"] == 0
    dev.close()


def test_timing_enabled_positive_simulated_time() -> None:
    dev, counters, _ = _run_once(timing_enabled=True)
    assert counters["simulated_time_us"] > 0
    dev.close()
