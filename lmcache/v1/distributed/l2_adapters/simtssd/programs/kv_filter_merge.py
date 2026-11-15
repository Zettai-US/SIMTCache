# SPDX-License-Identifier: Apache-2.0
"""
Standalone KV stream-filter merge program (validation/debug aid).

Range roles: 0 K_PRE, 1 V_PRE, 2 K_APP, 3 V_APP, 4 POS,
5 K_OUT (HOST write), 6 V_OUT (HOST write).
"""

# Standard
from dataclasses import dataclass

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.program import ProgramBuilder
from lmcache.v1.distributed.l2_adapters.simtssd.programs.fused_attn import (
    RangeSpec,
)
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import DtypeId, RangeKind


@dataclass(frozen=True)
class FilterMergeProgramSpec:
    """A built filter-merge program plus its operand layout."""

    name: str
    blob: bytes
    num_ranges: int
    range_specs: tuple[RangeSpec, ...]


def build_kv_filter_merge(
    num_heads: int,
    head_dim: int,
    n_ctx: int,
    n_hkvd: int,
    n_q: int,
) -> FilterMergeProgramSpec:
    """Build the standalone KV merge program.

    Args:
        num_heads: Attention head count.
        head_dim: Per-head dimension.
        n_ctx: Precomputed context tokens.
        n_hkvd: HKVD tokens.
        n_q: Query tokens appended after the HKVD rows.

    Returns:
        The program spec; outputs land in HOST_DMA write ranges 5/6.
    """
    specs = (
        RangeSpec(
            "K_PRE", RangeKind.NAND_LBA, DtypeId.FP32, (num_heads, n_ctx, head_dim)
        ),
        RangeSpec(
            "V_PRE", RangeKind.NAND_LBA, DtypeId.FP32, (num_heads, n_ctx, head_dim)
        ),
        RangeSpec(
            "K_APP",
            RangeKind.HOST_DMA,
            DtypeId.FP32,
            (num_heads, n_hkvd + n_q, head_dim),
        ),
        RangeSpec(
            "V_APP",
            RangeKind.HOST_DMA,
            DtypeId.FP32,
            (num_heads, n_hkvd + n_q, head_dim),
        ),
        RangeSpec("POS", RangeKind.HOST_DMA, DtypeId.INT32, (n_hkvd,)),
        RangeSpec(
            "K_OUT",
            RangeKind.HOST_DMA,
            DtypeId.FP32,
            (num_heads, n_ctx + n_q, head_dim),
            write=True,
        ),
        RangeSpec(
            "V_OUT",
            RangeKind.HOST_DMA,
            DtypeId.FP32,
            (num_heads, n_ctx + n_q, head_dim),
            write=True,
        ),
    )
    b = ProgramBuilder(num_ranges=len(specs))
    b.filter_merge(
        dst=5, src_pre=0, src_app=2, positions=4, merge_k=True, merge_v=False
    )
    b.filter_merge(
        dst=6, src_pre=1, src_app=3, positions=4, merge_k=False, merge_v=True
    )
    return FilterMergeProgramSpec(
        name="kv_filter_merge",
        blob=b.build(),
        num_ranges=len(specs),
        range_specs=specs,
    )
