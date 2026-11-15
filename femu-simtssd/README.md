# SIMT SSD on FEMU (hetgpu integration)

This directory holds the in-storage compute engine that runs inside a
[FEMU](https://github.com/MoZhaoyang/FEMU) emulated NVMe device, plus
the glue needed to expose the SIMT SSD protocol (see
`docs/design/v1/distributed/l2_adapters/simtssd.md`) as vendor
commands. The compute fabric ("hetgpu") executes the same PTX kernels
the host-side stack uses — `simtssd_kernels_src.h` embeds
`lmcache/v1/distributed/l2_adapters/simtssd/hetgpu/simtssd_hetgpu_kernels.cu`
byte-for-byte, NVRTC-compiles it at engine start, and launches it on a
real GPU — while NAND/channel timing stays in FEMU's SSD model.

Functional correctness of this exact C engine is enforced by
`tests/v1/distributed/l2_adapters/test_simtssd_femu_engine.py`, which
compiles `simtssd_engine.c` with plain gcc, drives it the way the
vendor command would, and compares its output against the Python
reference.

## Layout

| file | role |
|---|---|
| `simtssd_engine.h/.c` | the engine: NVRTC+driver-API loader (dlopen, no CUDA dev headers needed), program registry, fused-attention executor with `host_resolve` / `read_pages` callbacks |
| `simtssd_kernels_src.h` | GENERATED — the embedded kernel source; regenerate with `bash femu-simtssd/gen_kernels_src.sh` after editing the `.cu` |
| `gen_kernels_src.sh` | regenerates the embedded source |

The engine compiles standalone:
`gcc -std=c11 -fsyntax-only femu-simtssd/simtssd_engine.c` (and the
test above builds and runs it as a shared object).

## Wiring into FEMU

Target tree: MoZhaoyang/FEMU (QEMU-based; NVMe emulation under
`hw/femu/`). Steps:

1. **Copy the engine in.** Place this directory at `hw/femu/simtssd/`.
2. **Build.** Add `hw/femu/simtssd/simtssd_engine.o` to the
   `femu-obj-y` list (next to the other `hw/femu` objects) and `-ldl`
   to the link line.
3. **Vendor command dispatch.** In FEMU's NVMe admin command path
   (`hw/femu/nemu/nemu.c`, the admin opcode switch), intercept
   opcode `0xC6` and route by `cdw10` (`CommandId`):
   - `QUERY_CAPS (5)`: fill a 72 B `DeviceCaps` blob (magic `SSD1`,
     channels/page size/etc. from the femu config) into the PRP buffer.
   - `LOAD_PROGRAM (1)` / `ACTIVATE_PROGRAM (2)` /
     `DELETE_PROGRAM (4)`: call the matching
     `simtssd_engine_*` function; program bytes arrive via
     `pci_dma_read`/`dma_memory_read` at `data_addr`.
   - `EXECUTE_PROGRAM (3)`: DMA the `cdw12` 64-byte range descriptors,
     then call `simtssd_engine_execute_fused` with:
     - `host_resolve`: map a HOST_DMA address to host memory
       (`cpu_physical_memory_map` for guest RAM, direct pointers when
       the issuer is the host process).
     - `read_pages`: forward to FEMU's flash read path (e.g. the
       blackbox `ssd_read`/latency model) — this is where page reads
       charge the SSD timing; gather the u64 byte offsets the engine
       passes (16-token KV pages, channel-interleaved).
   - Completion: write `simtssd_engine_*`'s return code into the CQE
     status and raise the interrupt as FEMU does for admin commands.
4. **KV placement.** The LMCache side stores KV blobs through standard
   NVMe writes and records a 16-token page table per key; EXECUTE
   carries the table as a `PAGE_INDIRECT` range (see `protocol.py`
   `RangeFlags`). No FTL changes are required — the engine reads via
   the same flash path writes went through.

## Timing model

Functional execution happens on the GPU; performance attribution lives
in two places, both calibrated against the emulator's counters
(`EmulatedIspDevice.counters()` — the MemLLM waterfall):

- NAND bytes: charged by the `read_pages` glue into FEMU's per-channel
  latency accounting (16-token pages interleave `p % channels`).
- Compute/SRAM: the emulator's ablation switches (`fused`,
  `per_channel`, `dram_less`) define the analytical cost; the FEMU glue
  can either replay those or measure host-side kernel time from CUDA
  events.

## Status

- Engine + kernels: functional, cross-validated against the Python
  reference on a real GPU (see the test).
- FEMU glue (steps 3-4): specified here, to be compiled in a FEMU
  checkout — upstream FEMU cannot be fetched from this environment
  (GitHub HTTPS auth), so the patch is delivered as files + recipe
  rather than a diff. Note the driver-ABI finding from bring-up:
  memory entry points must use the `_v2` symbols
  (`cuMemAlloc_v2`, `cuMemcpyHtoDAsync_v2`, ...) — the undecorated
  names bind to the legacy-context entry points and fail with
  `CUDA_ERROR_INVALID_CONTEXT` (the engine's `dlsym2` handles this).
