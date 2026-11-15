# SIMT SSD Backend for LMCache (MemLLM-style In-Storage Processing)

**Date:** 2026-11-15
**Status:** Approved design, pending implementation plan
**References:**
- MemLLM: *End-to-end In-Storage Acceleration of On-device RAG using Precomputed KV Caches* (arXiv 2610.22579, MICRO 2026)
- SIMT SSD: *Enabling SIMT-based In-Storage Processing on SmartSSD* (FAST '22, Jo et al.)
- NVMe Computational Storage command set & SNIA Computational Storage Architecture and Programming Model

## 1. Goals

Build a "SIMT SSD" backend for LMCache's L2 adapter architecture that:

1. **Stores KV cache objects on a computational NVMe SSD** (custom FPGA-based device built on
   a Xilinx Virtex-UltraScale+-class FPGA — user hardware is *not* Samsung SmartSSD), as a
   first-class L2 adapter.
2. **Offloads the MemLLM attention pipeline to the SSD** via a *generic* program-offload
   mechanism (not a single fixed opcode): fused prefill attention (recomputation targets +
   user query over stored KV, jagged causal mask, online softmax), decode attention (GEMV),
   and out-of-place KV appends.
3. **Runs everywhere today**: an emulated ISP device executes the same programs on the host
   (CPU/CUDA via torch) with optional SSD timing/traffic modeling, so the full pipeline is
   testable without hardware.
4. **Specifies the host-device protocol** so the firmware team can implement the device side
   (2VP3602 FPGA) against a stable contract aligned with NVMe CS command semantics.

### Non-goals (explicitly out of scope)

- FPGA firmware implementation (we deliver the protocol spec; firmware is a separate effort).
- Inference-engine integration (vLLM connector changes for HKVD selection / attention
  replacement). The LMCache-side stack plus a tiny-model E2E demo validates the pipeline.
- GPUDirect / P2P DMA on real hardware (the protocol reserves `HOST_DMA` ranges; device-P2P
  is a later extension).
- KV cache compression / quantization (orthogonal; composes later).

## 2. Decisions (locked during brainstorming)

| # | Decision | Choice |
|---|----------|--------|
| 1 | Hardware target | Custom 2VP3602 FPGA NVMe; emulation mode first, real backend behind the same interface |
| 2 | Offload scope | Full MemLLM pipeline: fused prefill attention + decode GEMV + KV append persistence |
| 3 | Offload mechanism | **Generic Program abstraction** (Plan A): programs + memory-range descriptors, semantics aligned with the NVMe Computational Storage command set (Load/Activate/Execute/Delete Program, memory ranges). Genericity lives in the *interface*; speed lives in firmware implementations that can hard-wire hot programs |
| 4 | E2E scope | LMCache-side stack + tiny-model E2E demo on the emulator; no vLLM integration this round |
| 5 | KV layout (v1) | `passthrough`: objects stored verbatim; attention programs address stored KV through a per-object layout descriptor (per-layer K/V offsets/strides). `device_native` (K/V page-split, channel-interleaved) deferred as a config option |

## 3. Architecture

```
lmcache/v1/distributed/l2_adapters/
├── simtssd_l2_adapter.py          # L2 adapter (auto-discovered by pkgutil; zero wiring)
└── simtssd/                       # ISP device stack (sub-package pattern, like dax/, valkey/)
    ├── __init__.py
    ├── protocol.py                # Descriptors, command ids, status codes (pure data, no deps)
    ├── program.py                 # Program format, primitive ISA, program builders
    ├── programs/                  # Standard program library (MemLLM set)
    │   ├── fused_attn_prefill.py
    │   ├── attn_decode.py
    │   └── kv_filter_merge.py
    ├── device.py                  # IspDevice abstraction + task/completion model
    ├── emulator.py                # Emulated device: torch execution + timing/traffic model
    └── nvme_device.py             # Real backend: NVMe passthrough via io_uring (ctypes)
```

Layering rules:

- The adapter depends only on the `IspDevice` interface; emulator vs. NVMe device is a
  config choice, not a code path difference.
- The storage path (L2 blob store) and the compute path (attention programs) share one
  device instance, so attention can reference blobs stored by the adapter via
  `ObjectKey -> NAND ranges`.
- `protocol.py` has no first-party dependencies beyond stdlib so the firmware team can lift
  it as the wire-contract reference.

## 4. Protocol (simtssd/protocol.py)

Semantics mirror the NVMe Computational Storage command set, carried over vendor-specific
opcodes on the real device (admin vendor-specific opcode range, NVMe 1.4+; the protocol
defines its own command ids and `nvme_device.py` maps them to opcodes).

### Command lifecycle

| Command | Semantics |
|---|---|
| `LoadProgram(descriptor_blob)` | Upload/parse a program -> `program_id` |
| `ActivateProgram(program_id)` | Device-side validation + resource reservation |
| `ExecuteProgram(program_id, ranges, grid, status_addr)` | Run; SQE carries only descriptor-array addresses (MemLLM-style, >64B payloads never inline); completion status written to host memory |
| `DeleteProgram(program_id)` | Free device-side resources |
| Log page | Device capability report: channel count, NAND page size, die layout, max ranges per execute, max program size, SRAM/DRAM sizes, supported primitive set |

### MemoryRange descriptor (64 B, fixed layout, firmware-friendly)

```
kind:    NAND_LBA | DEV_DRAM | HOST_DMA
addr:    LBA (NAND_LBA) or 64-bit IOVA/host address (others)
length:  bytes
shape:   dtype, ndim, dims[8]          # tensor view metadata
flags:   dir (R/W/RW), flush, last
```

### Status codes

`OK, INVALID_PROGRAM, INVALID_RANGE, RESOURCE_EXHAUSTED, PROGRAM_TOO_LARGE, DEVICE_ERROR`.
The NVMe backend decodes CQE status into these; the emulator produces them directly.

## 5. Primitive ISA (simtssd/program.py)

A small, firmware-implementable set. Each primitive carries a tile iterator spec
(axis: tokens/heads/layers, tile size) so a program is a dataflow over tiles — the SIMT
"threadblock over data tiles" model:

- `matmul(mode=gemv|gemm)` — scaled optional (`1/sqrt(d)`)
- `softmax_tile` — in-situ partial softmax; emits `P`, `m_loc`, `l_loc` (online-softmax stats)
- `lse_reduce` — stateful online-softmax merge (device "global SRAM" accumulator)
- `filter_merge` — stream filter: compact valid tokens per mask; merge precomputed KV with
  out-of-place KV (HKVD/query/decode appends)
- `copy`

Program binary format: fixed header (magic, version, num_ops, num_ranges) + fixed-size op
records (opcode, dst/src range indices, iterator spec, params, mask index). Fixed sizes keep
firmware parsing trivial.

## 6. Standard program library (MemLLM pipeline)

- **`fused_attn_prefill`** — inputs: stored KV (per-layer ranges via layout descriptor),
  host-supplied `Q_fused` (recomputation targets + new query rows), jagged causal mask,
  recomputed HKVD K/V. One NAND pass: `filter_merge -> matmul(QK^T) -> softmax_tile ->
  matmul(PV)` per tile per channel; partial outputs `(O_part, m_loc, l_loc)` reduced by
  `lse_reduce` in device SRAM -> `O_final` returned to host (HOST_DMA write range, zero-copy);
  appends (HKVD K/V + query K/V) persisted **out-of-place**; original precomputed KV untouched.
- **`attn_decode`** — same skeleton, `Q_fused` collapsed to one row (GEMV); appends the new
  token's KV.
- **`kv_filter_merge`** — standalone merge, used for validation/debug of the mask logic.

Numerical contract: tiles accumulate in fp32; outputs match a torch SDPA + jagged-mask
reference within fp16 rounding tolerance (validated by parity tests).

## 7. Device layer

`IspDevice` (ABC) — one submission model for both storage and compute: submit task ->
poll/complete -> event notification; thread-safe (adapter is driven by 2 controller threads).
Task completions surface through distinct event fds per op class at the adapter level
(base-class requirement: store/lookup/load fds must all differ).

### EmulatedIspDevice

- Executes programs with torch on host CPU (CUDA optional) in submission order per device
  queue; deterministic (no hidden failure paths).
- Optional timing/traffic model (config: channels, dies/channel, page size=16 KiB default,
  `t_R`, `t_Out`, per-channel NAND BW, DRAM BW, SRAM sizes; ablation switches `fused`,
  `per_channel`, `dram_less_reduction` mirroring MemLLM's Baseline->Fused->PerCh->Full
  waterfall). Counters reported: `nand_read_bytes`, `nand_write_bytes`,
  `pcie_ingress_bytes`, `pcie_egress_bytes`, `dram_traffic_bytes`, `sram_traffic_bytes`,
  `simulated_time_us`. PCIe egress for an attention task stays O(1) w.r.t. context length —
  asserted in tests.

### NvmeIspDevice

- ctypes + io_uring NVMe passthrough (`NVME_IOCTL_IO_CMD`; io_uring passthrough available
  since Linux 5.19 — this machine runs 7.0). No new runtime dependencies.
- Probes the device at construction: unsupported protocol -> fail fast with a precise error.
- Unit-tested against a fake NVMe interface (descriptor serialization, command mapping);
  a hardware smoke script ships separately (skipped unless a device is present).

## 8. L2 adapter (simtssd_l2_adapter.py)

- `SimtssdL2AdapterConfig` registered as type `"simtssd"`; fields: `device_type`
  (emulator|nvme), device params (path for nvme; capacity/model params for emulator),
  `max_capacity_bytes`, optional KV layout descriptor, timing-model toggles.
- store: append MemoryObj blobs to NAND sequentially; lookup+lock: adapter-side index
  `ObjectKey -> (lba, size)` (in-memory v1; persistence is a follow-up, consistent with the
  research-emulator focus); load: read back; delete: index eviction + space reclaim.
- Byte accounting via base-class `_notify_keys_stored/_deleted`; `get_memory_tags()` returns
  local-disk tags (same segment/residency class as fs/dax adapters — verified against the
  enum at implementation time).
- `report_status()`: device health (probe state, error counters) + usage.

## 9. Error handling

- Malformed program / unknown `program_id` / bad ranges -> task fails immediately with the
  protocol status code (no silent retries).
- Device unavailable or unhealthy -> surfaced via `report_status()`; store/prefetch
  controllers see task failures, not hangs.
- Narrow `try/except` with specific types; `logger.exception` inside `except` blocks
  (repo discipline).

## 10. Testing strategy

1. **Protocol**: descriptor pack/unpack round-trips; command-id table completeness.
2. **Programs (parity)**: `fused_attn_prefill` / `attn_decode` vs torch SDPA + jagged-mask
   reference (fp32/fp16 tolerances); append semantics (original KV unchanged; appended KV
   visible to the next layer and decode).
3. **Emulator**: traffic counters sane (PCIe egress O(1) vs context length; NAND read ≈ KV
   volume); ablation switches change counters as expected.
4. **Adapter**: store/lookup/load/delete round-trip; storage-manager integration (pattern of
   existing adapter integration tests); usage accounting.
5. **E2E demo** (`examples/`): tiny HF model (SmolLM2-135M-class, CPU) through the emulator —
   precompute chunk KVs -> store -> RAG query: host layer-0 attention -> HKVD mask -> per-layer
   fused program -> decode. Validates the full MemLLM flow end to end without vLLM.

## 11. Deliverables

1. Code as laid out in §3 + config registration ("simtssd").
2. Design/protocol doc at `docs/design/v1/distributed/l2_adapters/simtssd.md` (mirrored-path
   convention; doubles as the firmware implementation guide for the 2VP3602 team).
3. Tests (§10) + E2E demo script.
4. All repo gates: `pre-commit run --all-files` (SKIP rust hooks if untouched), tests pass,
   Sphinx docs build clean (after adding the design doc).
