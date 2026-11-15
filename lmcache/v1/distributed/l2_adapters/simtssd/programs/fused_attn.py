# SPDX-License-Identifier: Apache-2.0
"""
Builders for the MemLLM standard programs.

``build_fused_attn_prefill`` emits the fused recomputation-query kernel:
one NAND pass over the stored KV serves both the HKVD recomputation
targets and the new query rows; recomputed/query KV are appended
out-of-place. ``build_attn_decode`` is the same skeleton with a single
query row (GEMV regime).

Range roles are fixed so hosts can wire operands positionally:

===  =========  ======  ====
idx  role       kind    dir
===  =========  ======  ====
0    K_PRE      NAND    R
1    V_PRE      NAND    R
2    K_APP      HOST    R
3    V_APP      HOST    R
4    Q          HOST    R
5    POS        HOST    R
6    MASK       HOST    R
7    K_MERGED   DRAM    RW
8    V_MERGED   DRAM    RW
9    SCORES     DRAM    RW
10   PROBS      DRAM    RW
11   O_PART     DRAM    RW
12   O_FINAL    HOST    W
===  =========  ======  ====
"""

# Standard
from dataclasses import dataclass

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.program import ProgramBuilder
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import DtypeId, RangeKind

FUSED_ROLE_K_PRE = "K_PRE"
FUSED_ROLE_V_PRE = "V_PRE"
FUSED_ROLE_K_APP = "K_APP"
FUSED_ROLE_V_APP = "V_APP"
FUSED_ROLE_Q = "Q"
FUSED_ROLE_POS = "POS"
FUSED_ROLE_MASK = "MASK"
FUSED_ROLE_O_FINAL = "O_FINAL"


@dataclass(frozen=True)
class RangeSpec:
    """Host-side description of one program operand."""

    name: str
    kind: RangeKind
    dtype: DtypeId
    shape: tuple[int, ...]
    write: bool = False


@dataclass(frozen=True)
class FusedAttnProgramSpec:
    """A built fused-attention program plus its operand layout."""

    name: str
    blob: bytes
    num_ranges: int
    range_specs: tuple[RangeSpec, ...]
    role_indices: dict[str, int]
    scale: float
    num_heads: int
    head_dim: int
    n_ctx: int
    n_hkvd: int
    n_q: int
    multi_channel: bool


def _kv_spec(name: str, rows: int, num_heads: int, head_dim: int) -> RangeSpec:
    """A HOST_DMA fp32 [heads, rows, head_dim] operand spec.

    Args:
        name: Role name.
        rows: Token rows.
        num_heads: Attention head count.
        head_dim: Per-head dimension.

    Returns:
        The operand spec.
    """
    return RangeSpec(
        name=name,
        kind=RangeKind.HOST_DMA,
        dtype=DtypeId.FP32,
        shape=(num_heads, rows, head_dim),
    )


def _build_fused(
    name: str,
    num_heads: int,
    head_dim: int,
    n_ctx: int,
    n_hkvd: int,
    n_q: int,
    multi_channel: bool,
) -> FusedAttnProgramSpec:
    """Shared builder for the prefill and decode programs.

    Args:
        name: Program name recorded in the spec.
        num_heads: Attention head count.
        head_dim: Per-head dimension ``d``.
        n_ctx: Precomputed context tokens.
        n_hkvd: HKVD recomputation tokens.
        n_q: New query tokens (1 for decode).
        multi_channel: Whether per-channel stripes are enabled.

    Returns:
        The program spec with blob and operand layout.
    """
    q_rows = n_hkvd + n_q
    n_total = n_ctx + n_q

    specs: tuple[RangeSpec, ...] = (
        RangeSpec(
            FUSED_ROLE_K_PRE,
            RangeKind.NAND_LBA,
            DtypeId.FP32,
            (num_heads, n_ctx, head_dim),
        ),
        RangeSpec(
            FUSED_ROLE_V_PRE,
            RangeKind.NAND_LBA,
            DtypeId.FP32,
            (num_heads, n_ctx, head_dim),
        ),
        _kv_spec(FUSED_ROLE_K_APP, n_hkvd + n_q, num_heads, head_dim),
        _kv_spec(FUSED_ROLE_V_APP, n_hkvd + n_q, num_heads, head_dim),
        _kv_spec(FUSED_ROLE_Q, q_rows, num_heads, head_dim),
        RangeSpec(FUSED_ROLE_POS, RangeKind.HOST_DMA, DtypeId.INT32, (n_hkvd,)),
        RangeSpec(FUSED_ROLE_MASK, RangeKind.HOST_DMA, DtypeId.BOOL, (q_rows, n_total)),
        RangeSpec(
            "K_MERGED", RangeKind.DEV_DRAM, DtypeId.FP32, (num_heads, n_total, head_dim)
        ),
        RangeSpec(
            "V_MERGED", RangeKind.DEV_DRAM, DtypeId.FP32, (num_heads, n_total, head_dim)
        ),
        RangeSpec(
            "SCORES", RangeKind.DEV_DRAM, DtypeId.FP32, (num_heads, q_rows, n_total)
        ),
        RangeSpec(
            "PROBS", RangeKind.DEV_DRAM, DtypeId.FP32, (num_heads, q_rows, n_total)
        ),
        RangeSpec(
            "O_PART", RangeKind.DEV_DRAM, DtypeId.FP32, (num_heads, q_rows, head_dim)
        ),
        RangeSpec(
            FUSED_ROLE_O_FINAL,
            RangeKind.HOST_DMA,
            DtypeId.FP32,
            (num_heads, q_rows, head_dim),
            write=True,
        ),
    )

    b = ProgramBuilder(num_ranges=len(specs))
    b.filter_merge(
        dst=7, src_pre=0, src_app=2, positions=5, merge_k=True, merge_v=False
    )
    b.filter_merge(
        dst=8, src_pre=1, src_app=3, positions=5, merge_k=False, merge_v=True
    )
    scale = head_dim**-0.5
    b.matmul(dst=9, src_a=4, src_b=7, trans_b=True, scale=scale)
    b.softmax_tile(dst=10, src=9, mask=6, multi_channel=multi_channel)
    b.matmul(dst=11, src_a=10, src_b=8, multi_channel=multi_channel)
    b.lse_reduce(dst=12, src=11)

    return FusedAttnProgramSpec(
        name=name,
        blob=b.build(),
        num_ranges=len(specs),
        range_specs=specs,
        role_indices={rs.name: i for i, rs in enumerate(specs)},
        scale=scale,
        num_heads=num_heads,
        head_dim=head_dim,
        n_ctx=n_ctx,
        n_hkvd=n_hkvd,
        n_q=n_q,
        multi_channel=multi_channel,
    )


def build_fused_attn_prefill(
    num_heads: int,
    head_dim: int,
    n_ctx: int,
    n_hkvd: int,
    n_q: int,
    multi_channel: bool = True,
) -> FusedAttnProgramSpec:
    """Build the fused recomputation-query prefill program.

    Args:
        num_heads: Attention head count.
        head_dim: Per-head dimension.
        n_ctx: Precomputed context tokens.
        n_hkvd: HKVD recomputation tokens.
        n_q: New query tokens.
        multi_channel: Channel-parallel stripes (MemLLM PerCh).

    Returns:
        The program spec.
    """
    return _build_fused(
        "fused_attn_prefill", num_heads, head_dim, n_ctx, n_hkvd, n_q, multi_channel
    )


def build_attn_decode(
    num_heads: int,
    head_dim: int,
    n_ctx: int,
    n_hkvd: int,
    multi_channel: bool = True,
) -> FusedAttnProgramSpec:
    """Build the decode program (single-row GEMV regime).

    Args:
        num_heads: Attention head count.
        head_dim: Per-head dimension.
        n_ctx: Precomputed context tokens.
        n_hkvd: Previously appended (HKVD + decode) token count.
        multi_channel: Channel-parallel stripes.

    Returns:
        The program spec with ``n_q = 1``.
    """
    return _build_fused(
        "attn_decode", num_heads, head_dim, n_ctx, n_hkvd, 1, multi_channel
    )
