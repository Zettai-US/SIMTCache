# SPDX-License-Identifier: Apache-2.0
"""hetgpu tests: SIMT SSD primitives as PTX on a real GPU.

Functional execution happens on hardware (the same PTX the FEMU
in-storage engine launches); the emulator's timing/traffic model is
backend-independent. Skipped when no CUDA device is present.
"""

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
    merge_kv,
    reference_fused_attention,
)
from lmcache.v1.distributed.l2_adapters.simtssd_l2_adapter import (
    SimtssdL2Adapter,
    SimtssdL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import (
    DtypeId,
    MemoryRange,
    RangeDir,
    RangeKind,
    Status,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")

HEADS, D = 2, 16


def _run_fused(dev: EmulatedIspDevice, seed: int) -> torch.Tensor:
    """Run one fused prefill execution and return O_final.

    Args:
        dev: The device (exec_backend decides CPU vs GPU path).
        seed: Data seed.

    Returns:
        The output tensor.
    """
    n_ctx, n_hkvd, n_q = 36, 4, 2
    spec = build_fused_attn_prefill(
        num_heads=HEADS, head_dim=D, n_ctx=n_ctx, n_hkvd=n_hkvd, n_q=n_q
    )
    pid = dev.load_program(spec.blob)
    dev.activate_program(pid)
    g = torch.Generator().manual_seed(seed)
    q_rows = n_hkvd + n_q
    pre_k = torch.randn(HEADS, n_ctx, D, generator=g)
    pre_v = torch.randn(HEADS, n_ctx, D, generator=g)
    app_k = torch.randn(HEADS, q_rows, D, generator=g)
    app_v = torch.randn(HEADS, q_rows, D, generator=g)
    q = torch.randn(HEADS, q_rows, D, generator=g)
    positions = torch.tensor([1, 5, 9, 12], dtype=torch.int32)
    mask = build_jagged_mask(positions.to(torch.long), n_ctx, n_q)
    o_final = torch.zeros(HEADS, q_rows, D)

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

    def nand(t):
        """Store a tensor on NAND."""
        raw = t.contiguous().numpy().tobytes()
        lba = dev.alloc_pages((len(raw) + 4095) // 4096)
        dev.wait_task(dev.submit_write(lba, raw), timeout_s=10.0)
        return MemoryRange(
            kind=RangeKind.NAND_LBA,
            dir_=RangeDir.READ,
            addr=lba * 4096,
            length=len(raw),
            dtype=DtypeId.FP32,
            dims=tuple(t.shape),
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

    tid = dev.submit_execute(
        pid,
        [
            nand(pre_k),
            nand(pre_v),
            host(app_k, DtypeId.FP32),
            host(app_v, DtypeId.FP32),
            host(q, DtypeId.FP32),
            host(positions, DtypeId.INT32),
            host(mask, DtypeId.BOOL),
            dram((HEADS, n_ctx + n_q, D)),
            dram((HEADS, n_ctx + n_q, D)),
            dram((HEADS, q_rows, n_ctx + n_q)),
            dram((HEADS, q_rows, n_ctx + n_q)),
            dram((HEADS, q_rows, D)),
            host(o_final, DtypeId.FP32, write=True),
        ],
    )
    assert dev.wait_task(tid, timeout_s=30.0) == Status.OK
    return o_final


def test_gpu_backend_matches_cpu_backend() -> None:
    """exec_backend='gpu' (PTX on the real GPU) matches the CPU
    interpreter within fp32 tolerance."""
    dev_cpu = EmulatedIspDevice(
        EmulatedDeviceConfig(capacity_mb=4, page_size=4096, channels=2)
    )
    dev_gpu = EmulatedIspDevice(
        EmulatedDeviceConfig(
            capacity_mb=4, page_size=4096, channels=2, exec_backend="gpu"
        )
    )
    try:
        o_cpu = _run_fused(dev_cpu, seed=11)
        o_gpu = _run_fused(dev_gpu, seed=11)
        assert torch.allclose(o_gpu, o_cpu, atol=1e-4)
    finally:
        dev_cpu.close()
        dev_gpu.close()


def test_gpu_backend_matches_reference() -> None:
    """The GPU path matches the host reference attention."""
    dev_gpu = EmulatedIspDevice(
        EmulatedDeviceConfig(
            capacity_mb=4, page_size=4096, channels=2, exec_backend="gpu"
        )
    )
    try:
        o_gpu = _run_fused(dev_gpu, seed=12)
        n_ctx, n_hkvd, n_q = 36, 4, 2
        g = torch.Generator().manual_seed(12)
        q_rows = n_hkvd + n_q
        pre_k = torch.randn(HEADS, n_ctx, D, generator=g)
        pre_v = torch.randn(HEADS, n_ctx, D, generator=g)
        app_k = torch.randn(HEADS, q_rows, D, generator=g)
        app_v = torch.randn(HEADS, q_rows, D, generator=g)
        q = torch.randn(HEADS, q_rows, D, generator=g)
        positions = torch.tensor([1, 5, 9, 12])
        mask = build_jagged_mask(positions, n_ctx, n_q)
        k_merged = merge_kv(pre_k, app_k, positions, n_ctx, n_q)
        v_merged = merge_kv(pre_v, app_v, positions, n_ctx, n_q)
        expected = reference_fused_attention(q, k_merged, v_merged, mask, D**-0.5)
        assert torch.allclose(o_gpu, expected, atol=1e-4)
    finally:
        dev_gpu.close()


def test_exec_backend_validation() -> None:
    """Unknown exec_backend is rejected at config time."""
    with pytest.raises(ValueError):
        EmulatedDeviceConfig(exec_backend="tpu")


def test_adapter_config_plumbs_gpu_backend() -> None:
    """SimtssdL2AdapterConfig.exec_backend reaches the device, and the
    GPU-backed adapter executes the fused program on the real GPU."""
    cfg = SimtssdL2AdapterConfig.from_dict(
        {
            "device_type": "emulator",
            "capacity_mb": 2,
            "exec_backend": "gpu",
            "kv_format": {"layers": 1, "heads": HEADS, "head_dim": D},
        }
    )
    assert cfg.exec_backend == "gpu"
    adp = SimtssdL2Adapter(cfg)
    try:
        assert adp._device._config.exec_backend == "gpu"
        o = _run_fused(adp._device, seed=13)
        assert o.shape == (HEADS, 6, D)
    finally:
        adp.close()


def test_adapter_config_rejects_bad_backend() -> None:
    """exec_backend validation happens at config time."""
    with pytest.raises(ValueError):
        SimtssdL2AdapterConfig.from_dict(
            {"device_type": "emulator", "exec_backend": "tpu"}
        )
