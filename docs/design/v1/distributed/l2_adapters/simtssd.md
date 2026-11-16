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

## FEMU integration (hetGPU)

`FemuIspDevice` (`device_type: "femu"`) implements the same storage, program
and one-shot task-completion interface over FEMU's SLM/CP command sets.
`dev_path` selects the SLM generic namespace node; `compute_path` selects CP.
The device discovers their namespace IDs with `NVME_IOCTL_ID`, validates CSI
with Identify and checks the configured capacity against SLM. One adapter
exclusively owns both namespaces and CP
program slots 2–15. A lock serializes storage, allocation, compute and close.

Storage uses SLM Write (`0x05`) and Read (`0x02`) with byte offsets and lengths,
dword padding, and 4 KiB transfers. KV and temporary execution staging share
one page allocator. Staging holds host operands, indirect tables, descriptors
and output; its pages are reclaimed on success and failure. Existing KV stays
in SLM. Counters report SLM read/write bytes and successful executions.

CP snapshots each registered range twice, then scans it for changed bytes.
Registering unused capacity therefore costs time even for a single 16-token
KV page. On execution, the adapter registers the page-rounded prefix from zero
through the highest referenced KV byte, resident page-table byte, or staging
byte. A host page-offset list is inspected directly; a resident SLM table is
read before registration. Every referenced span must fit the namespace,
including the partial final page. Offsets keep their existing absolute SLM
meaning. Gaps below the highest address are still included: this optimization
does not compact fragmented allocations or provide zero-copy access.

One registration is reused while that prefix length is unchanged; a changed
length unregisters and recreates it under the device lock. Registration failure
leaves no cached ID and frees staging, allowing a subsequent retry. Close
handles storage-only instances without registering memory. `cp_range_bytes`
sums the registered span over successful executions (FEMU makes two snapshots
of each span); `cp_mrs_registrations` counts creations. Neither measures physical
CXL link bytes.

The program registry accepts only the canonical fused-attention operation
sequence. CP Load (`0x85`, shared-library type `0xc3`) and Activate (`0x88`)
install `libsimtssd_fused.so:simtssd_fused_main`. CP Execute (`0x01`) names a
registered MRS (`0x89`), avoiding inline CP DLEN in reserved command dword 4,
which Linux passthrough cannot populate. Completion DWORD 0 is command-specific
data (MRS ID, byte count, program return value); the ioctl return value carries
NVMe status. It must not be interpreted uniformly as an error field.

```text
SimtssdL2Adapter -> FemuIspDevice -> SLM KV + CP MRS/Execute
                                            |
                           simtssd_fused_main(FemuCsdArgs*)
                                            |
                               UNIX socket -> gpu_server
                                                 |
                                      hetGPU libnvcuda.so
```

The plugin receives resolved memory ranges. `cparam1` selects the range and
`cparam2` locates the 13 descriptors within it; all operand/page-table offsets
are relative to that range. AFDM and SLM use the same plugin ABI. The plugin
validates offsets, shapes and lengths and commits output only after receiving
a complete successful reply. The GPU server uses the shared kernel source,
converts wire int32 positions to kernel int64, and selects the driver through
`SIMTSSD_CUDA_LIBRARY`. An explicit library failure never selects another driver.
The validated hetGPU target is NVIDIA on RTX 5090; other targets are unverified.

The single-request GPU server keeps ten scratch buffers, growing each only
when the validated operand geometry requires it and releasing them at shutdown.
Each buffer is bounded to 64 MiB; retained memory is bounded by the sum of their
individual high-water marks across requests. Successful computation synchronizes
once before copying the output. Failed launches synchronize before returning,
so later requests cannot resize buffers still referenced by earlier work. This
removes per-request device allocation/free and the redundant success-path sync.

`femu-simtssd/bench_cxl.py` generates decode fixtures with 16-token KV pages and
measures a real guest's operand/table/descriptor writes, CP Execute, and output
read. Every iteration clears output first and verifies numerical parity after
timing, forcing FEMU's changed-byte commit even with repeated inputs. JSON stores
raw samples, warmup count, MRS size, per-stage statistics, and driver/server/QEMU
hashes. Registration and initial KV upload are outside steady-state timing;
Python orchestration and a complete model forward pass are not measured.

This is functional NVMe SLM offload, without CXL Type-3/DAX coherency, direct CMB
mapping or NAND timing. Host operands must be contiguous CPU buffers; attention
is FP32 with the canonical score scale. The socket has 30-second I/O timeouts
and a 64 MiB frame/per-scratch bound. `simtssd_engine.c` remains a separate
callback engine for the `0xC6` vendor-protocol integration.

See `femu-simtssd/README.md` and the user guide
`docs/source/developer_guide/simtssd_femu.rst` for deployment. Tests compile the
plugin/server and exercise them through hetGPU; Python device tests intercept
only ioctls. `test_cxl_csd.sh` additionally boots a real Linux/FEMU guest and
requires numerical parity through both AFDM and SLM/CP.

## References

- MemLLM: arXiv 2610.22579 (MICRO 2026) — end-to-end ISP for
  precomputed-KV RAG.
- SIMT SSD: FAST '22 — SIMT programming model for computational SSDs.
- NVMe Computational Storage command set; SNIA Computational Storage
  Architecture and Programming Model.
- Design spec: `docs/superpowers/specs/2026-11-15-simtssd-backend-design.md`.
