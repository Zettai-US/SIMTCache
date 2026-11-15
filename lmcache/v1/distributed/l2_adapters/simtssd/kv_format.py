# SPDX-License-Identifier: Apache-2.0
"""
SIMT KV format: the device-native 16-token page layout.

A KV blob stored on the SIMT SSD is token-major
``[layers][2 (K, V)][heads][tokens][head_dim]`` and is cut into
``page_tokens``-token pages along the token axis, interleaved across
NAND channels at page granularity (page ``p`` lives on channel
``p % channels``) — MemLLM's NAND-stationary tiling. The attention
programs address a stored blob through a u64 page-offset table
(protocol ``RangeFlags.PAGE_INDIRECT``), so the device streams exactly
the pages a fused-attention pass needs, per channel.

This module computes the byte spans and page tables from the geometry;
the adapter records a table per stored key and hands it to compute
callers.
"""

# Standard
from dataclasses import dataclass

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import DtypeId

DEFAULT_PAGE_TOKENS = 16
"""Device-native KV page granularity in tokens."""


@dataclass(frozen=True)
class KVFormat:
    """Geometry of a token-major KV blob in the SIMT KV format."""

    layers: int
    heads: int
    head_dim: int
    dtype: DtypeId = DtypeId.FP32
    page_tokens: int = DEFAULT_PAGE_TOKENS

    def __post_init__(self) -> None:
        """Validate the geometry.

        Raises:
            ValueError: On non-positive geometry or page size.
        """
        if min(self.layers, self.heads, self.head_dim, self.page_tokens) < 1:
            raise ValueError(
                f"KVFormat geometry must be positive, got {self!r}"
            )

    @property
    def token_bytes(self) -> int:
        """Bytes of one token within one K (or V) tensor."""
        return self.heads * self.head_dim * self.dtype.itemsize

    @property
    def page_bytes(self) -> int:
        """Bytes of one token-page within one K (or V) tensor."""
        return self.page_tokens * self.token_bytes

    def kv_span(self, layer: int, kv: int, n_tokens: int) -> tuple[int, int]:
        """Byte span of one layer's K (or V) tensor in the blob.

        Args:
            layer: Layer index.
            kv: 0 for K, 1 for V.
            n_tokens: Total token count of the blob.

        Returns:
            ``(offset, length)`` in bytes.
        """
        tensor_bytes = n_tokens * self.token_bytes
        offset = (layer * 2 + kv) * tensor_bytes
        return offset, tensor_bytes

    def num_pages(self, n_tokens: int) -> int:
        """Token pages in one K (or V) tensor.

        Args:
            n_tokens: Total token count.

        Returns:
            Page count (the last page may be partial).
        """
        return -(-n_tokens // self.page_tokens)

    def page_table(
        self,
        n_tokens: int,
        base_offset: int,
        tensor_span: tuple[int, int] | None = None,
    ) -> list[int]:
        """Page-offset table for one K (or V) tensor of a stored blob.

        Entries are byte offsets of consecutive ``page_tokens``-token
        pages inside the device blob; the table travels with a
        ``PAGE_INDIRECT`` range and the device gathers one
        ``page_bytes`` chunk per entry (the last chunk is truncated by
        the range length).

        Args:
            n_tokens: Total token count of the blob.
            base_offset: Device byte offset of the blob (its stored
                LBA ``* page_size``).
            tensor_span: ``(offset, length)`` of the tensor within the
                blob (from ``kv_span``); ``None`` means the whole blob.

        Returns:
            u64 byte offsets, one per page.
        """
        if tensor_span is None:
            tensor_span = (0, n_tokens * self.token_bytes)
        span_offset, span_len = tensor_span
        pages = -(-span_len // self.page_bytes)
        return [
            base_offset + span_offset + i * self.page_bytes for i in range(pages)
        ]

    def channel_of(self, page_index: int, channels: int) -> int:
        """Channel a token-page interleaves onto.

        Args:
            page_index: Page index within its tensor.
            channels: NAND channel count.

        Returns:
            The channel id (``page_index % channels``).
        """
        return page_index % channels
