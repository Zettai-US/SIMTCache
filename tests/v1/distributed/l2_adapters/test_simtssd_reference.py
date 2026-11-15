# SPDX-License-Identifier: Apache-2.0
"""Tests for the host-side reference semantics of SIMT SSD programs."""

# Third Party
import torch

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.programs.reference import (
    build_jagged_mask,
    merge_kv,
    reference_fused_attention,
)


def test_jagged_mask_shape_and_causality() -> None:
    positions = torch.tensor([3, 7])
    mask = build_jagged_mask(positions, n_ctx=8, n_q=2)
    assert mask.shape == (4, 10)
    assert mask.dtype == torch.bool
    # HKVD row 0 sits at absolute position 3: sees cols 0..3.
    assert mask[0, :4].all() and not mask[0, 4:].any()
    # HKVD row 1 sits at absolute position 7: sees cols 0..7.
    assert mask[1, :8].all() and not mask[1, 8:].any()
    # Query rows are causal over context + self: row 2 (abs pos 8) sees
    # cols 0..8, row 3 (abs pos 9) sees everything.
    assert mask[2, :9].all() and not mask[2, 9:].any()
    assert mask[3].all()


def test_merge_kv_substitutes_and_appends() -> None:
    pre = torch.arange(2 * 8 * 4, dtype=torch.float32).reshape(2, 8, 4)
    app = torch.full((2, 3, 4), 99.0)
    merged = merge_kv(pre, app, torch.tensor([2, 6]), n_ctx=8, n_q=1)
    assert merged.shape == (2, 9, 4)
    # HKVD positions replaced by the first two appended rows.
    assert torch.equal(merged[:, 2, :], app[:, 0, :])
    assert torch.equal(merged[:, 6, :], app[:, 1, :])
    # Query row appended at the end.
    assert torch.equal(merged[:, 8, :], app[:, 2, :])
    # Untouched positions keep their precomputed values.
    assert torch.equal(merged[:, 0, :], pre[:, 0, :])


def test_reference_matches_sdpa() -> None:
    g = torch.Generator().manual_seed(0)
    heads, q, k, d = 2, 4, 9, 8
    qf = torch.randn(heads, q, d, generator=g)
    km = torch.randn(heads, k, d, generator=g)
    vm = torch.randn(heads, k, d, generator=g)
    mask = build_jagged_mask(torch.tensor([1, 4]), n_ctx=7, n_q=2)
    out = reference_fused_attention(qf, km, vm, mask, scale=d**-0.5)
    # SDPA with the same additive mask must match (4D batch form).
    bias = torch.zeros(1, 1, q, k).masked_fill(
        ~mask.unsqueeze(0).unsqueeze(0), float("-inf")
    )
    ref = torch.nn.functional.scaled_dot_product_attention(
        qf.unsqueeze(0), km.unsqueeze(0), vm.unsqueeze(0), attn_mask=bias
    )
    assert torch.allclose(out, ref.squeeze(0), atol=1e-5)
