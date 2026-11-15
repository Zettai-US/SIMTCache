# SPDX-License-Identifier: Apache-2.0
"""
End-to-end MemLLM-style RAG pipeline over the emulated SIMT SSD device.

Flow (MemLLM Section IV-B):
1. Precompute per-context KV caches offline; store them on the device.
2. At query time the host picks HKVD tokens and ships Q_fused + jagged
   mask + recomputed KV to the device.
3. Per layer the device runs the fused attention program over the
   stored KV (single NAND pass) and returns O_final for the HKVD and
   query rows; the host applies output projections.
4. Decode would repeat step 3 with one query row per step.

Note: HKVD selection uses a deterministic magnitude proxy over the
precomputed layer-0 keys. The real CacheBlend deviation signal needs a
joint-prefill reference that an attention-only tiny model does not
exercise; the proxy exercises the identical pipeline.

Run:
    python3 examples/simtssd_rag_demo.py [--timing]
"""

# Standard
import argparse

# Third Party
import torch

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.emulator import (
    EmulatedDeviceConfig,
    EmulatedIspDevice,
)
from lmcache.v1.distributed.l2_adapters.simtssd.kv_format import KVFormat
from lmcache.v1.distributed.l2_adapters.simtssd.programs.fused_attn import (
    build_fused_attn_prefill,
)
from lmcache.v1.distributed.l2_adapters.simtssd.programs.reference import (
    build_jagged_mask,
    merge_kv,
    reference_fused_attention,
)
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import (
    DtypeId,
    MemoryRange,
    RangeDir,
    RangeFlags,
    RangeKind,
    Status,
)

HEADS = 2
D_MODEL = 16
D_HEAD = D_MODEL // HEADS
LAYERS = 2
N_CTX_PER_DOC = 12
N_DOCS = 3
N_Q = 2
RECOMPUTE_RATIO = 0.15


class TinyRagModel:
    """A tiny attention-only transformer for pipeline validation."""

    def __init__(self, seed: int = 0) -> None:
        """
        Args:
            seed: Weight seed (deterministic parity).
        """
        g = torch.Generator().manual_seed(seed)

        def w(*shape):
            """A scaled random weight."""
            return torch.randn(*shape, generator=g) * 0.2

        self.wq = [w(D_MODEL, D_MODEL) for _ in range(LAYERS)]
        self.wk = [w(D_MODEL, D_MODEL) for _ in range(LAYERS)]
        self.wv = [w(D_MODEL, D_MODEL) for _ in range(LAYERS)]
        self.wo = [w(D_MODEL, D_MODEL) for _ in range(LAYERS)]
        self.wout = w(D_MODEL, D_MODEL)

    def split(self, x: torch.Tensor) -> torch.Tensor:
        """``[T, D] -> [heads, T, D_head]``.

        Args:
            x: Hidden states.

        Returns:
            Per-head view.
        """
        return x.view(x.shape[0], HEADS, D_HEAD).permute(1, 0, 2)

    def merge(self, o: torch.Tensor) -> torch.Tensor:
        """``[heads, T, D_head] -> [T, D]``.

        Args:
            o: Per-head outputs.

        Returns:
            Concatenated heads.
        """
        return o.permute(1, 0, 2).reshape(o.shape[1], D_MODEL)


def precompute_kv(model: TinyRagModel, ctx_emb: torch.Tensor) -> torch.Tensor:
    """Precompute per-layer K/V for a context.

    Args:
        model: The model.
        ctx_emb: ``[n_ctx, D]`` context token embeddings.

    Returns:
        ``[LAYERS, 2, HEADS, n_ctx, D_head]`` blob (K, V per layer).
    """
    n_ctx = ctx_emb.shape[0]
    blob = torch.zeros(LAYERS, 2, HEADS, n_ctx, D_HEAD)
    for layer in range(LAYERS):
        blob[layer, 0] = model.split(ctx_emb @ model.wk[layer])
        blob[layer, 1] = model.split(ctx_emb @ model.wv[layer])
    return blob


def select_hkvd(blob: torch.Tensor, n_ctx: int) -> torch.Tensor:
    """Pick HKVD positions by layer-0 key magnitude (deterministic proxy).

    Args:
        blob: The stored KV blob (concatenated contexts).
        n_ctx: Total context tokens.

    Returns:
        Sorted int64 tensor of HKVD absolute positions.
    """
    key_scores = blob[0, 0].abs().sum(dim=(0, 2))
    n_hkvd = max(1, int(RECOMPUTE_RATIO * n_ctx))
    return torch.topk(key_scores, n_hkvd).indices.sort().values


def run_pipeline(timing: bool = False) -> dict:
    """Run the full RAG pipeline on the emulated device.

    Args:
        timing: Enable the emulator timing model.

    Returns:
        Dict with parity flag, max error, HKVD count, and device
        counters.
    """
    model = TinyRagModel()
    g = torch.Generator().manual_seed(42)
    docs = [torch.randn(N_CTX_PER_DOC, D_MODEL, generator=g) for _ in range(N_DOCS)]
    ctx_emb = torch.cat(docs)
    n_ctx = ctx_emb.shape[0]

    dev = EmulatedIspDevice(
        EmulatedDeviceConfig(
            capacity_mb=4, page_size=4096, channels=2, timing_enabled=timing
        )
    )
    blob = precompute_kv(model, ctx_emb)
    raw = blob.numpy().tobytes()
    lba = dev.alloc_pages(-(-len(raw) // 4096))
    dev.wait_task(dev.submit_write(lba, raw), timeout_s=30.0)

    # Device-native layout: 16-token pages per (layer, K/V) tensor.
    fmt = KVFormat(layers=LAYERS, heads=HEADS, head_dim=D_HEAD)
    tables = {
        (layer, kv): fmt.page_table(
            n_ctx,
            base_offset=lba * 4096,
            tensor_span=fmt.kv_span(layer, kv, n_ctx),
        )
        for layer in range(LAYERS)
        for kv in range(2)
    }

    positions = select_hkvd(blob, n_ctx)
    n_hkvd = positions.numel()
    q_rows = n_hkvd + N_Q
    query_emb = torch.randn(N_Q, D_MODEL, generator=g)
    mask = build_jagged_mask(positions, n_ctx, N_Q)
    hq_emb = torch.cat([ctx_emb[positions], query_emb])

    spec = build_fused_attn_prefill(
        num_heads=HEADS, head_dim=D_HEAD, n_ctx=n_ctx, n_hkvd=n_hkvd, n_q=N_Q
    )
    pid = dev.load_program(spec.blob)
    dev.activate_program(pid)

    # Byte size of ONE per-layer K (or V) tensor, fp32.
    kv_bytes = HEADS * n_ctx * D_HEAD * DtypeId.FP32.itemsize

    def host(t: torch.Tensor, dtype: DtypeId, write: bool = False) -> MemoryRange:
        """HOST_DMA range wrapping a tensor.

        Args:
            t: The backing tensor.
            dtype: Protocol dtype.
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

    def dram(shape: tuple[int, ...]) -> MemoryRange:
        """DEV_DRAM scratch range.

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

    def device_layer_attention(q, k_app, v_app, layer: int):
        """Run the fused program for one layer on the device.

        The stored K/V are addressed through their device-native
        16-token page tables (``PAGE_INDIRECT``), so the NAND pass
        streams exactly the scattered pages of the layer's tensors.

        Args:
            q: ``[heads, q_rows, D_head]`` query.
            k_app: Appended K (HKVD recomputed + query rows).
            v_app: Appended V.
            layer: Layer index.

        Returns:
            ``[heads, q_rows, D_head]`` attention output.
        """
        o_final = torch.zeros(HEADS, q_rows, D_HEAD)

        def kv_pre_range(kv: int) -> MemoryRange:
            """A page-indirect NAND range for one layer's K (or V)."""
            return MemoryRange(
                kind=RangeKind.NAND_LBA,
                dir_=RangeDir.READ,
                addr=0,
                length=kv_bytes,
                dtype=DtypeId.FP32,
                dims=(HEADS, n_ctx, D_HEAD),
                flags=RangeFlags.PAGE_INDIRECT,
                page_bytes=fmt.page_bytes,
                handle=tables[(layer, kv)],
            )

        tid = dev.submit_execute(
            pid,
            [
                kv_pre_range(0),
                kv_pre_range(1),
                host(k_app, DtypeId.FP32),
                host(v_app, DtypeId.FP32),
                host(q, DtypeId.FP32),
                host(positions.to(torch.int32), DtypeId.INT32),
                host(mask, DtypeId.BOOL),
                dram((HEADS, n_ctx + N_Q, D_HEAD)),
                dram((HEADS, n_ctx + N_Q, D_HEAD)),
                dram((HEADS, q_rows, n_ctx + N_Q)),
                dram((HEADS, q_rows, n_ctx + N_Q)),
                dram((HEADS, q_rows, D_HEAD)),
                host(o_final, DtypeId.FP32, write=True),
            ],
        )
        status = dev.wait_task(tid, timeout_s=30.0)
        assert status == Status.OK
        return o_final

    def reference_layer_attention(q, k_app, v_app, layer: int):
        """Same-layer attention computed fully on the host.

        Args:
            q: ``[heads, q_rows, D_head]`` query.
            k_app: Appended K.
            v_app: Appended V.
            layer: Layer index.

        Returns:
            ``[heads, q_rows, D_head]`` attention output.
        """
        k_merged = merge_kv(blob[layer, 0], k_app, positions, n_ctx, N_Q)
        v_merged = merge_kv(blob[layer, 1], v_app, positions, n_ctx, N_Q)
        return reference_fused_attention(q, k_merged, v_merged, mask, spec.scale)

    def run_path(layer_attn) -> torch.Tensor:
        """Drive LAYERS of attention with the given attention backend.

        Args:
            layer_attn: Callable ``(q, k_app, v_app, layer) -> o``.

        Returns:
            Logits proxy from the HKVD rows.
        """
        x = hq_emb.clone()
        for layer in range(LAYERS):
            q = model.split(x @ model.wq[layer])
            k_app = model.split(x @ model.wk[layer])
            v_app = model.split(x @ model.wv[layer])
            o = layer_attn(q, k_app, v_app, layer)
            x = x + model.merge(o) @ model.wo[layer]
        return x @ model.wout

    device_logits = run_path(device_layer_attention)
    reference_logits = run_path(reference_layer_attention)
    max_err = (device_logits - reference_logits).abs().max().item()
    counters = dev.counters()
    dev.close()
    return {
        "parity": max_err < 1e-3,
        "max_err": max_err,
        "n_hkvd": n_hkvd,
        "counters": counters,
    }


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--timing", action="store_true", help="enable the SSD timing model"
    )
    args = parser.parse_args()
    result = run_pipeline(timing=args.timing)
    print(f"parity: {result['parity']} (max_err={result['max_err']:.2e})")
    print(f"HKVD tokens: {result['n_hkvd']}")
    for key, value in result["counters"].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
