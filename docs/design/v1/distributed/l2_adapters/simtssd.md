# SIMT SSD L2 Adapter and ISP Protocol Design

This document describes the built-in `simtssd` L2 adapter and the
in-storage-processing (ISP) protocol it rides on. It doubles as the
firmware implementation guide for the protocol-capable computational
NVMe device (FPGA-based; not a Samsung SmartSSD).

## Overview

The MemLLM flow splits a precomputed-KV RAG inference between the host
and the SSD:

- **Host** (inference engine): HKVD identification (layer-0 full
  attention), Q/K/V projections, FFN, output projections.
- **Device** (this backend): fused attention over the KV caches stored
  in NAND — recomputation targets plus the new query rows in one pass,
  online-softmax reduction on-chip, out-of-place KV appends. PCIe
  egress per attention call is O(1) in context length: only `Q_fused`
  and `O_final` cross the bus.

```text
StoreController / PrefetchController        RAG attention loop (host)
                |                                    |
                v                                    v
        SimtssdL2Adapter   ----debug_get_device--> IspDevice
                |                                    |
                +------------ shared device ---------+
                v
   EmulatedIspDevice (host torch, counters)  or  NvmeIspDevice (NVMe passthrough)
                |                                          |
                v                                          v
        bytearray NAND + interpreter          NVMe vendor admin opcode + read/write
```

## Protocol

Semantics follow the NVMe Computational Storage command set (Load /
Activate / Execute / Delete Program plus memory ranges), carried over
a vendor-specific admin opcode (`0xC6`) so any FPGA NVMe controller
can implement it without stack changes.

| cdw10 (`CommandId`) | cdw11 | cdw12 | payload |
|---|---|---|---|
| 1 `LOAD_PROGRAM` | reserved | program bytes | program descriptor |
| 2 `ACTIVATE_PROGRAM` | program id | — | — |
| 3 `EXECUTE_PROGRAM` | program id | range count | 64 B range descriptors |
| 4 `DELETE_PROGRAM` | program id | — | — |
| 5 `QUERY_CAPS` | reserved | 72 | `DeviceCaps` blob |

Blob storage (KV objects) uses standard NVMe read (`0x01`) / write
(`0x02`) opcodes; the host keeps a page allocator and a key index.

Status codes (`protocol.Status`): `OK`, `INVALID_PROGRAM`,
`INVALID_RANGE`, `RESOURCE_EXHAUSTED`, `PROGRAM_TOO_LARGE`,
`DEVICE_ERROR`. A QUERY_CAPS response whose magic is not `SSD1` means
the device does not implement this protocol — the backend fails fast
with that error.

### MemoryRange descriptor (64 B)

`kind/dir/ndim/dtype (4 B) | pad (4 B) | addr (8 B) | length (8 B) |
dims[8] (32 B) | reserved (8 B)`

- `kind`: `NAND_LBA` (byte window at `lba * page_size`),
  `DEV_DRAM` (device scratch), `HOST_DMA` (host memory).
- `dir`: READ / WRITE flags; HOST_DMA WRITE ranges are zero-copy
  outputs — on the emulator the host tensor handle receives the
  result; on real hardware the address is an IOVA (GPUDirect/dma-buf
  is the documented follow-up).

### DeviceCaps log page (72 B)

`magic "SSD1" (4 B) | channels, dies_per_channel, page_size,
sram_bytes, dram_bytes, nand_read_bw_bps (6 × u64) |
max_ranges_per_execute, max_program_ops, max_program_bytes,
reserved (4 × u32) | pad (4 B)`

## Program format

Fixed header (`"SSDP"`, version, num_ops, num_ranges) + fixed 32-byte
op records (`opcode, dst, src_a, src_b, mask, axis, flags, rsvd,
tile_size, rsvd, f32 param, pad`). Fixed sizes keep firmware parsing
trivial. The primitive set is small enough to hard-wire as FPGA
datapaths; any composition is a valid program:

| op | semantics | flags |
|---|---|---|
| `MATMUL` | `dst = (a @ b^T?) * scale` | `TRANS_B`, `MULTI_CHANNEL` |
| `SOFTMAX_TILE` | masked row softmax (normalized) | `MULTI_CHANNEL` |
| `LSE_REDUCE` | merge partial outputs into the final range | — |
| `FILTER_MERGE` | stream filter: substitute HKVD rows, append query rows | `MERGE_K`, `MERGE_V` |
| `COPY` | `dst = src` | — |

`MULTI_CHANNEL` splits the KV axis into `caps.channels` stripes:
per-channel partial outputs are reduced on the SRAM path (MemLLM's
DRAM-less reduction). With the `dram_less` ablation off, the emulator
charges those bytes to DRAM traffic instead — reproducing the paper's
Baseline → Fused → PerCh → Full waterfall.

### `fused_attn_prefill` range roles

Fixed operand wiring (13 ranges): `0/1` K/V precomputed (NAND),
`2/3` K/V appended (HKVD recomputed + query rows, HOST),
`4` Q_fused, `5` HKVD positions (i32), `6` jagged causal mask (bool),
`7-10` device scratch (merged K/V, scores, probs), `11` partial
output scratch, `12` O_final (HOST write). Op order: merge K, merge V,
`QK^T·scale`, softmax, `PV` (per-stripe), LSE reduce.

`attn_decode` is the same program with one query row (GEMV regime);
`kv_filter_merge` is the merge step alone for validation.

## Device backends

- **`EmulatedIspDevice`** (`emulator.py`): executes programs with
  torch on the host, against a bytearray-backed NAND store. Traffic
  counters (`nand_read/write_bytes`, `pcie_ingress/egress_bytes`,
  `dram/sram_traffic_bytes`, `nand_pages_read`,
  `simulated_time_us`) plus the ablation switches (`fused`,
  `per_channel`, `dram_less`, `timing_enabled`) make it a drop-in
  MemLLM waterfall meter for research experiments.
- **`NvmeIspDevice`** (`nvme_device.py`): NVMe passthrough via
  `NVME_IOCTL_ADMIN_CMD` / `NVME_IOCTL_IO_CMD` (the 72-byte
  `nvme_passthru_cmd`, transcribed from the kernel ABI and asserted at
  import). Probe sends QUERY_CAPS and validates the magic. Sync
  completion behind the async `IspDevice` task API; io_uring
  passthrough is the follow-up optimization.

## Adapter

`SimtssdL2Adapter` (type name `"simtssd"`) stores MemoryObj payloads
verbatim (passthrough KV layout: attention ranges address stored blobs
via `lba * page_size` offsets; the demo shows a
`[layers, 2, heads, tokens, head_dim]` blob sliced per layer).
Lookup/lock is an in-adapter `ObjectKey -> (lba, size)` index; store
appends out-of-place and never rewrites stored blobs, so recomputed
HKVD / query / decode appends compose without invalidating other
requests' caches. `debug_get_device()` hands the same `IspDevice` to
compute callers, so attention reads the exact bytes the adapter
stored.

Config: `--l2-adapter '{"type":"simtssd","device_type":"emulator"}'`
(emulator; add `"capacity_mb"`, `"timing_enabled"`) or
`{"type":"simtssd","device_type":"nvme","dev_path":"/dev/ng0n1"}`
(real device; fails at startup if the probe rejects the protocol).

## Firmware notes (2VP3602)

- Parse only fixed-size records (program header, 32-byte ops, 64-byte
  ranges); reject unknown opcodes with `INVALID_PROGRAM`.
- Execute one NAND pass per layer: stream KV pages into per-channel
  scratch, apply the filter merge, run the fused GEMM/softmax tile
  loop, and reduce partials in the global SRAM buffer; write appended
  KV out-of-place in the background.
- Bounded egress: accumulate `O_final` on-chip; only `Q_fused` in,
  `O_final` out over PCIe.
- The emulator's counters define the expected traffic profile per
  program — firmware acceptance can diff device-observed counters
  against them.

## FEMU integration (hetgpu)

`femu-simtssd/` holds the in-storage engine and its FEMU deployment.
The compute fabric runs the same kernels on a real GPU: NVRTC compiles
`simtssd/hetgpu/simtssd_hetgpu_kernels.cu` to PTX and the engine
launches it via the CUDA driver API — functional execution on
hardware, NAND/channel timing in FEMU's SSD model.

Primary path: a **CSD shared-library program** — the Zettai-US/FEMU
fork implements the NVMe Computational Programs command set, so the
engine ships as `simtssd_csd_plugin.c` (branch `simtssd-hetgpu`,
`hw/femu/csd/programs/simtssd/`), exporting
`simtssd_fused_main(FemuCsdArgs *)`: MRS-resolved buffers,
`cparam1` = KV MRS index, `cparam2` = score scale bits, and the 13
descriptors in the EXECUTE payload. The emulator selects this fabric
per deployment with `exec_backend: "gpu"`. A callback-based variant
(`simtssd_engine.c`, vendor-opcode story for the real FPGA device) is
kept alongside; both are cross-validated against the Python reference
by `test_simtssd_femu_engine.py` / `test_simtssd_csd_plugin.py`.

## References

- MemLLM: arXiv 2610.22579 (MICRO 2026) — end-to-end ISP for
  precomputed-KV RAG.
- SIMT SSD: FAST '22 — SIMT programming model for computational SSDs.
- NVMe Computational Storage command set; SNIA Computational Storage
  Architecture and Programming Model.
- Design spec: `docs/superpowers/specs/2026-11-15-simtssd-backend-design.md`.
