# SPDX-License-Identifier: Apache-2.0
"""Tests for the SIMT SSD program format and builders."""

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.program import (
    Op,
    OpFlags,
    OpKind,
    ProgramBuilder,
    decode_program,
    encode_program,
)


def _sample_ops() -> list[Op]:
    return [
        Op(
            kind=OpKind.FILTER_MERGE,
            dst=7,
            src_a=0,
            src_b=2,
            mask_range=5,
            flags=OpFlags.MERGE_K,
        ),
        Op(
            kind=OpKind.MATMUL,
            dst=9,
            src_a=4,
            src_b=7,
            flags=OpFlags.TRANS_B,
            param=0.25,
        ),
        Op(kind=OpKind.LSE_REDUCE, dst=11, src_a=12),
    ]


class TestEncodeDecode:
    def test_roundtrip(self) -> None:
        ops = _sample_ops()
        blob = encode_program(num_ranges=13, ops=ops)
        num_ranges, decoded = decode_program(blob)
        assert num_ranges == 13
        assert decoded == ops

    def test_rejects_too_many_ops(self) -> None:
        ops = [Op(kind=OpKind.COPY, dst=0, src_a=1)] * 300
        with pytest.raises(ValueError):
            encode_program(num_ranges=2, ops=ops)


class TestBuilder:
    def test_builder_records_ops_in_order(self) -> None:
        b = ProgramBuilder(num_ranges=13)
        b.filter_merge(
            dst=7, src_pre=0, src_app=2, positions=5, merge_k=True, merge_v=False
        )
        b.matmul(dst=9, src_a=4, src_b=7, trans_b=True, scale=0.25)
        blob = b.build()
        num_ranges, ops = decode_program(blob)
        assert num_ranges == 13
        assert ops[0].kind == OpKind.FILTER_MERGE
        assert ops[0].flags & OpFlags.MERGE_K
        assert not ops[0].flags & OpFlags.MERGE_V
        assert ops[1].kind == OpKind.MATMUL
        assert ops[1].flags & OpFlags.TRANS_B
        assert ops[1].param == pytest.approx(0.25)
