# SPDX-License-Identifier: Apache-2.0
"""
SIMT SSD program format: a dataflow of primitive ops over memory ranges.

A program is the unit of generic compute offload. Fixed-size op records
keep firmware parsing trivial; the primitive set (matmul, softmax_tile,
lse_reduce, filter_merge, copy) is small enough to be hard-wired as FPGA
datapaths while any composition of them remains a valid program.
"""

# Standard
from dataclasses import dataclass, field
import enum
import struct

PROGRAM_MAGIC = b"SSDP"
PROGRAM_VERSION = 1
MAX_OPS = 256
HEADER_STRUCT = struct.Struct("<4sHHHI")  # magic, version, num_ops, num_ranges, rsvd
OP_STRUCT = struct.Struct("<8BHHf16x")  # 32-byte op record


class OpKind(enum.IntEnum):
    """Primitive ops of the SIMT SSD ISA."""

    MATMUL = 1
    SOFTMAX_TILE = 2
    LSE_REDUCE = 3
    FILTER_MERGE = 4
    COPY = 5


class IterAxis(enum.IntEnum):
    """Axis a primitive iterates over (tile scheduling hint)."""

    TOKENS = 0
    HEADS = 1


class OpFlags:
    """Bit flags shared by op kinds (semantics depend on ``kind``)."""

    TRANS_B = 1 << 0
    """MATMUL: multiply by ``src_b`` transposed on its last two axes."""
    MERGE_K = 1 << 0
    """FILTER_MERGE: merge the K operand."""
    MERGE_V = 1 << 1
    """FILTER_MERGE: merge the V operand."""
    MULTI_CHANNEL = 1 << 2
    """Split the KV axis into per-channel stripes (partial outputs +
    on-device reduction), mirroring MemLLM's channel-parallel tiling."""


@dataclass(frozen=True)
class Op:
    """One fixed-size primitive op record."""

    kind: OpKind
    dst: int = 0
    src_a: int = 0
    src_b: int = 0
    mask_range: int = 0
    iter_axis: IterAxis = IterAxis.TOKENS
    flags: int = 0
    tile_size: int = 0
    param: float = 0.0
    reserved: int = 0

    def encode(self) -> bytes:
        """Serialize to the 32-byte op record."""
        return OP_STRUCT.pack(
            int(self.kind),
            self.dst,
            self.src_a,
            self.src_b,
            self.mask_range,
            int(self.iter_axis),
            self.flags,
            self.reserved,
            self.tile_size,
            0,
            self.param,
        )

    @classmethod
    def decode(cls, raw: bytes) -> "Op":
        """Parse one 32-byte op record.

        Args:
            raw: Exactly 32 bytes produced by ``encode()``.

        Returns:
            The parsed op.

        Raises:
            ValueError: If the record size or kind is invalid.
        """
        if len(raw) != OP_STRUCT.size:
            raise ValueError(f"op record must be {OP_STRUCT.size} bytes")
        fields = OP_STRUCT.unpack(raw)
        return cls(
            kind=OpKind(fields[0]),
            dst=fields[1],
            src_a=fields[2],
            src_b=fields[3],
            mask_range=fields[4],
            iter_axis=IterAxis(fields[5]),
            flags=fields[6],
            reserved=fields[7],
            tile_size=fields[8],
            param=fields[10],
        )


def encode_program(num_ranges: int, ops: list[Op]) -> bytes:
    """Serialize a program to its binary descriptor.

    Args:
        num_ranges: Number of memory ranges the program expects
            (validated against the execute command at submit time).
        ops: The op sequence, in execution order.

    Returns:
        The binary program blob.

    Raises:
        ValueError: If the op count exceeds ``MAX_OPS`` or ranges
            exceed 255 (single-byte range indices).
    """
    if len(ops) > MAX_OPS:
        raise ValueError(f"program has {len(ops)} ops, max {MAX_OPS}")
    if not 0 < num_ranges < 256:
        raise ValueError(f"num_ranges must be in [1, 255], got {num_ranges}")
    parts = [
        HEADER_STRUCT.pack(PROGRAM_MAGIC, PROGRAM_VERSION, len(ops), num_ranges, 0)
    ]
    parts.extend(op.encode() for op in ops)
    return b"".join(parts)


def decode_program(blob: bytes) -> tuple[int, list[Op]]:
    """Parse a program blob.

    Args:
        blob: Bytes produced by ``encode_program``.

    Returns:
        ``(num_ranges, ops)``.

    Raises:
        ValueError: If the magic, version, or op count is invalid.
    """
    magic, version, num_ops, num_ranges, _ = HEADER_STRUCT.unpack(
        blob[: HEADER_STRUCT.size]
    )
    if magic != PROGRAM_MAGIC:
        raise ValueError(f"bad program magic {magic!r}")
    if version != PROGRAM_VERSION:
        raise ValueError(f"unsupported program version {version}")
    if num_ops > MAX_OPS:
        raise ValueError(f"program declares {num_ops} ops, max {MAX_OPS}")
    off = HEADER_STRUCT.size
    ops = [
        Op.decode(blob[off + i * OP_STRUCT.size : off + (i + 1) * OP_STRUCT.size])
        for i in range(num_ops)
    ]
    return num_ranges, ops


@dataclass
class ProgramBuilder:
    """Convenience builder producing an ``encode_program`` blob."""

    num_ranges: int
    _ops: list[Op] = field(default_factory=list)

    def add(self, op: Op) -> "ProgramBuilder":
        """Append a raw op.

        Args:
            op: The op to append.

        Returns:
            Self, for chaining.
        """
        self._ops.append(op)
        return self

    def copy(self, dst: int, src_a: int) -> "ProgramBuilder":
        """Append ``dst = src_a``.

        Args:
            dst: Destination range index.
            src_a: Source range index.

        Returns:
            Self, for chaining.
        """
        return self.add(Op(kind=OpKind.COPY, dst=dst, src_a=src_a))

    def matmul(
        self,
        dst: int,
        src_a: int,
        src_b: int,
        trans_b: bool = False,
        scale: float = 1.0,
        multi_channel: bool = False,
    ) -> "ProgramBuilder":
        """Append ``dst = (src_a @ src_b^T?) * scale``.

        ``src_b`` is treated as ``[.., n, k]`` when ``trans_b`` is set,
        otherwise as ``[.., k, n]``. With ``multi_channel`` the KV axis
        is processed in per-channel stripes (see
        ``OpFlags.MULTI_CHANNEL``).

        Args:
            dst: Destination range index.
            src_a: Left operand range index.
            src_b: Right operand range index.
            trans_b: Transpose ``src_b`` on its last two axes.
            scale: Output scale (typically ``1/sqrt(d)``).
            multi_channel: Enable per-channel stripe processing.

        Returns:
            Self, for chaining.
        """
        flags = (OpFlags.TRANS_B if trans_b else 0) | (
            OpFlags.MULTI_CHANNEL if multi_channel else 0
        )
        return self.add(
            Op(
                kind=OpKind.MATMUL,
                dst=dst,
                src_a=src_a,
                src_b=src_b,
                flags=flags,
                param=scale,
            )
        )

    def softmax_tile(
        self, dst: int, src: int, mask: int, multi_channel: bool = False
    ) -> "ProgramBuilder":
        """Append masked row softmax along the last axis.

        Records per-channel stripe stats when ``multi_channel`` is set
        so a later ``lse_reduce`` can merge partial outputs.

        Args:
            dst: Destination range index.
            src: Scores range index.
            mask: Mask (bool) range index.
            multi_channel: Enable per-channel stripe processing.

        Returns:
            Self, for chaining.
        """
        flags = OpFlags.MULTI_CHANNEL if multi_channel else 0
        return self.add(
            Op(
                kind=OpKind.SOFTMAX_TILE,
                dst=dst,
                src_a=src,
                mask_range=mask,
                flags=flags,
            )
        )

    def lse_reduce(self, dst: int, src: int) -> "ProgramBuilder":
        """Append the on-device partial-output reduction into ``dst``.

        Args:
            dst: Final-output range index.
            src: Partial-output range index.

        Returns:
            Self, for chaining.
        """
        return self.add(Op(kind=OpKind.LSE_REDUCE, dst=dst, src_a=src))

    def filter_merge(
        self,
        dst: int,
        src_pre: int,
        src_app: int,
        positions: int,
        merge_k: bool,
        merge_v: bool,
    ) -> "ProgramBuilder":
        """Append a stream-filter merge of precomputed and appended KV.

        Substitutes appended rows at the HKVD positions listed in the
        ``positions`` range and appends the remaining (query) rows.

        Args:
            dst: Merged-output range index.
            src_pre: Precomputed KV range index.
            src_app: Appended KV range index.
            positions: HKVD position list range index.
            merge_k: Merge the K operand.
            merge_v: Merge the V operand.

        Returns:
            Self, for chaining.
        """
        flags = (OpFlags.MERGE_K if merge_k else 0) | (
            OpFlags.MERGE_V if merge_v else 0
        )
        return self.add(
            Op(
                kind=OpKind.FILTER_MERGE,
                dst=dst,
                src_a=src_pre,
                src_b=src_app,
                mask_range=positions,
                flags=flags,
            )
        )

    def build(self) -> bytes:
        """Serialize the accumulated ops.

        Returns:
            The binary program blob.
        """
        return encode_program(num_ranges=self.num_ranges, ops=self._ops)
