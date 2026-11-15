# SPDX-License-Identifier: Apache-2.0
"""Tests for the fused attention program builders."""

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.program import (
    OpFlags,
    OpKind,
    decode_program,
)
from lmcache.v1.distributed.l2_adapters.simtssd.programs.fused_attn import (
    FUSED_ROLE_MASK,
    FUSED_ROLE_O_FINAL,
    FUSED_ROLE_POS,
    FUSED_ROLE_Q,
    build_attn_decode,
    build_fused_attn_prefill,
)
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import (
    DtypeId,
    RangeKind,
)


def test_prefill_program_layout() -> None:
    spec = build_fused_attn_prefill(num_heads=2, head_dim=16, n_ctx=64, n_hkvd=4, n_q=2)
    num_ranges, ops = decode_program(spec.blob)
    assert num_ranges == spec.num_ranges == 13
    kinds = [op.kind for op in ops]
    assert kinds == [
        OpKind.FILTER_MERGE,
        OpKind.FILTER_MERGE,
        OpKind.MATMUL,
        OpKind.SOFTMAX_TILE,
        OpKind.MATMUL,
        OpKind.LSE_REDUCE,
    ]
    assert ops[0].flags & OpFlags.MERGE_K
    assert ops[1].flags & OpFlags.MERGE_V
    assert ops[2].flags & OpFlags.TRANS_B
    assert ops[3].flags & OpFlags.MULTI_CHANNEL
    assert ops[4].flags & OpFlags.MULTI_CHANNEL
    # Scale propagated as 1/sqrt(head_dim).
    assert ops[2].param == (16**-0.5)


def test_prefill_range_roles_and_shapes() -> None:
    spec = build_fused_attn_prefill(num_heads=2, head_dim=16, n_ctx=64, n_hkvd=4, n_q=2)
    q_rows = 6
    by_name = {rs.name: rs for rs in spec.range_specs}
    assert by_name["Q"].kind == RangeKind.HOST_DMA
    assert by_name["Q"].shape == (2, q_rows, 16)
    assert by_name["K_PRE"].kind == RangeKind.NAND_LBA
    assert by_name["K_PRE"].shape == (2, 64, 16)
    assert by_name["MASK"].dtype == DtypeId.BOOL
    assert by_name["O_FINAL"].shape == (2, q_rows, 16)
    assert FUSED_ROLE_Q in spec.role_indices
    assert spec.role_indices[FUSED_ROLE_O_FINAL] == 12
    assert spec.role_indices[FUSED_ROLE_MASK] == 6
    assert spec.role_indices[FUSED_ROLE_POS] == 5


def test_decode_program_is_single_row() -> None:
    spec = build_attn_decode(num_heads=2, head_dim=16, n_ctx=64, n_hkvd=0)
    assert spec.name == "attn_decode"
    q_rows = 1
    by_name = {rs.name: rs for rs in spec.range_specs}
    assert by_name["Q"].shape == (2, q_rows, 16)
    assert by_name["K_APP"].shape == (2, 1, 16)
