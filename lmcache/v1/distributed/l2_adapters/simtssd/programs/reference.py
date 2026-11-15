# SPDX-License-Identifier: Apache-2.0
"""
Host-side reference semantics for SIMT SSD attention programs.

These functions define the mathematical contract the device (emulator
and firmware alike) must reproduce: jagged-mask construction, HKVD
substitution merge, and fused masked attention. Parity tests compare
device outputs against them.
"""

# Third Party
import torch


def build_jagged_mask(
    ctx_positions: torch.Tensor,
    n_ctx: int,
    n_q: int,
) -> torch.Tensor:
    """Build the jagged causal mask for Q_fused over merged KV.

    Row ``r < n_hkvd`` is an HKVD token at absolute position
    ``ctx_positions[r]`` and sees columns ``<=`` that position (the
    jagged staircase). Rows ``>= n_hkvd`` are new query tokens at the
    tail positions and see the full context plus themselves.

    Args:
        ctx_positions: int64 tensor [n_hkvd] of HKVD absolute positions.
        n_ctx: Number of precomputed context tokens.
        n_q: Number of new query tokens.

    Returns:
        bool tensor [n_hkvd + n_q, n_ctx + n_q].
    """
    abs_pos = torch.cat([ctx_positions, torch.arange(n_ctx, n_ctx + n_q)])
    cols = torch.arange(n_ctx + n_q)
    return cols.view(1, -1) <= abs_pos.view(-1, 1)


def merge_kv(
    pre: torch.Tensor,
    app: torch.Tensor,
    ctx_positions: torch.Tensor,
    n_ctx: int,
    n_q: int,
) -> torch.Tensor:
    """Merge precomputed KV with appended rows (HKVD + query).

    Mirrors the device Stream Filter: appended rows replace the
    precomputed entries at HKVD positions in place, and the remaining
    appended (query) rows extend the sequence.

    Args:
        pre: [heads, n_ctx, d] precomputed KV.
        app: [heads, n_hkvd + n_q, d] appended KV (HKVD rows first).
        ctx_positions: int64 tensor [n_hkvd] of HKVD absolute positions.
        n_ctx: Number of precomputed context tokens.
        n_q: Number of new query tokens.

    Returns:
        [heads, n_ctx + n_q, d] merged KV.
    """
    merged = torch.cat(
        [pre, pre.new_zeros(pre.shape[0], n_q, pre.shape[2])], dim=1
    )
    n_hkvd = ctx_positions.numel()
    merged[:, ctx_positions, :] = app[:, :n_hkvd, :]
    merged[:, n_ctx:, :] = app[:, n_hkvd : n_hkvd + n_q, :]
    return merged


def reference_fused_attention(
    q_fused: torch.Tensor,
    k_merged: torch.Tensor,
    v_merged: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Masked scaled dot-product attention over merged KV.

    Args:
        q_fused: [heads, q_rows, d] query (HKVD targets + new query).
        k_merged: [heads, n_ctx + n_q, d] merged keys.
        v_merged: [heads, n_ctx + n_q, d] merged values.
        mask: bool [q_rows, n_ctx + n_q]; False entries are masked out.
        scale: Score scale (typically ``1/sqrt(d)``).

    Returns:
        [heads, q_rows, d] attention output.
    """
    scores = torch.einsum("hqd,hkd->hqk", q_fused, k_merged) * scale
    scores = scores.masked_fill(
        ~mask.view(1, mask.shape[-2], mask.shape[-1]), float("-inf")
    )
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hqk,hkd->hqd", probs, v_merged)
