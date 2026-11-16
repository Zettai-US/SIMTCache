# SIMTCache on FEMU with hetGPU

This backend runs FP32 fused attention over KV stored in FEMU subsystem-local
memory (SLM). The guest uses Linux NVMe passthrough; a FEMU shared-library
program gathers the operands and sends them to a separate hetGPU process.
The same plugin also supports FEMU's older allocated fixed-device-memory
(AFDM) commands.

```text
SIMTCache FemuIspDevice (guest)
    | SLM Write/Read + CP Load/Activate/MRS/Execute
    v
FEMU SLM namespace + CP namespace
    | resolved memory range, descriptor offset
    v
libsimtssd_fused.so -- UNIX socket --> gpu_server --> hetGPU libnvcuda.so
    ^                                     |
    +------------ FP32 output ------------+
```

SLM is an NVMe memory namespace. This path does not emulate CXL Type-3/DAX
coherency, directly map a PCI CMB, or charge NAND latency. Its counters measure
SLM command traffic; GPU execution validates functionality, not SSD performance.
The callback engine in `simtssd_engine.c` remains a separate integration for
controllers implementing the `0xC6` SIMT SSD vendor protocol.

## Build

Requires a C11 compiler, make, Linux NVMe headers/ABI, NVRTC, and a working
hetGPU build. The default build needs no CUDA development headers:

```bash
make -C femu-simtssd all guest
```

Outputs are in `femu-simtssd/build/`: `gpu_server`, `libsimtssd_fused.so`, and
the statically linked `guest_test`. No precompiled executable is a source of
truth. Both compute implementations embed `simtssd_kernels_src.h`, generated
from `lmcache/v1/distributed/l2_adapters/simtssd/hetgpu/simtssd_hetgpu_kernels.cu`:

```bash
bash femu-simtssd/gen_kernels_src.sh
python femu-simtssd/guest/gen_embed.py  # needs the installed SIMTCache package
```

For a host with an NVIDIA GPU, build hetGPU's NVIDIA backend in a separate
output directory (do not overwrite an existing build for another target):

```bash
HETGPU_SOURCE=/path/to/hetGPU
cargo build --manifest-path "$HETGPU_SOURCE/Cargo.toml" \
  -p zluda --no-default-features --features nvidia \
  --target-dir "$PWD/femu-simtssd/build/hetgpu-target"
export SIMTSSD_CUDA_LIBRARY="$PWD/femu-simtssd/build/hetgpu-target/debug/libnvcuda.so"
```

hetGPU's build dependencies apply. An existing compatible LLVM build can be
selected with its `LLVM_ZLUDA_PREBUILT` variable. Other hetGPU targets can use
their own `libnvcuda.so`; their kernel support must be validated separately.
The server logs the actual loaded driver path and fails if the selected library
cannot initialize. It never falls back from an explicit library selection.
Without `SIMTSSD_CUDA_LIBRARY`, the standalone server loads `libcuda.so.1` for a
native-driver comparison. `SIMTSSD_NVRTC_LIBRARY` optionally selects NVRTC.

## FEMU deployment and VM test

Tested FEMU source: `Zettai-US/FEMU`, branch `simtssd-hetgpu`, commit
`f2a4b92bcffc75da629256caf93ad6e57f85cf34`. The plugin needs no FEMU source patch.

```bash
git clone --branch simtssd-hetgpu --depth 1 https://github.com/Zettai-US/FEMU.git
mkdir FEMU/build
(cd FEMU/build && ../configure --target-list=x86_64-softmmu --disable-docs \
  --disable-gtk --disable-sdl --disable-vnc --disable-rust && \
  ninja qemu-system-x86_64)

export FEMU_QEMU="$PWD/FEMU/build/qemu-system-x86_64"
export KERNEL=/boot/vmlinuz-7.0.0-43-generic
bash femu-simtssd/test_cxl_csd.sh
```

The script requires KVM, static BusyBox, cpio, gzip, modprobe, and matching
kernel modules. It creates a disposable initramfs, starts the selected hetGPU
server, boots FEMU with `fdm_size=16,csd_slm_size=16,csd_cp=on`, and verifies
both AFDM and SLM/CP attention against the embedded Python reference. It has
no guest disk or network. `KERNEL_RELEASE` overrides the module version when
`KERNEL` is a symlink; `BUSYBOX` and `LOG_DIR` override those paths.

Success requires both numerical comparisons and the final guest marker:

```text
max_err=2.38419e-07
E2E VERIFY OK (AFDM)
max_err=2.38419e-07
E2E VERIFY OK (SLM/CP)
SIMTSSD VM PASS: AFDM and SLM/CP
```

Logs stay in `build/vm-logs/guest.log` and `gpu-server.log`. The above result was
obtained through hetGPU's NVIDIA backend on an RTX 5090, not through a
non-NVIDIA accelerator. Native CUDA and hetGPU are distinct selectable drivers.

For a persistent VM, run the server on the host, export the same
`SIMTSSD_GPU_SOCK` when starting FEMU, and set
`csd_program_dir=/absolute/path/to/femu-simtssd/build`. The shared-library ABI
is in `csd_args_shim.h`; the shim matches the pinned FEMU packed structure.
The socket exists only on the host, outside the guest.

## SIMTCache configuration inside the guest

Find the SLM (CSI 3) and CP (CSI 4) generic character nodes. Node suffixes are
assigned in discovery order and need not equal namespace IDs. In the test VM,
SLM is NSID 2 and CP is NSID 3; `guest_test /dev/ng0nX --nsid` prints the ID.
Use the actual node paths:

```json
{
  "type": "simtssd",
  "device_type": "femu",
  "dev_path": "/dev/ng0n2",
  "compute_path": "/dev/ng0n3",
  "capacity_mb": 16
}
```

Pass this object to `--l2-adapter`. One adapter exclusively owns these
namespaces and CP slots 2–15. Storage allocation and temporary operand staging
share the capacity budget: leave room for the descriptors, host inputs, page
tables, and output. Capacity is checked against SLM Identify before use.

`adapter.debug_get_device()` exposes the same `IspDevice` used by store/load.
It accepts the standard `build_fused_attn_prefill` / `build_attn_decode` blobs
and 13 operands. KV addresses are SLM byte offsets; `PAGE_INDIRECT` handles
are lists of page offsets (such as the adapter's KV page tables). HOST_DMA
handles must be contiguous CPU buffers/tensors. Other programs and non-FP32
attention are unsupported. Each successful submit returns a distinct completion
ID; query/wait consumes it once. Close unloads owned programs and unregisters
the MRS.

Registration covers the page-rounded prefix containing the request's KV,
tables, and staging, and is reused while that length is unchanged. FEMU copies
this span twice and scans it on each Execute, so unused capacity is excluded.
Gaps below the highest referenced address are still copied. Resident SLM page
tables require an extra read to determine the span; host page-offset lists do
not. Counters include `cp_range_bytes` (sum of successful execution spans) and
`cp_mrs_registrations`. These are not physical CXL traffic counters.

The `nvme` device option targets the separate `0xC6` protocol and must not be
used for this FEMU SLM/CP path. `exec_backend` controls the Python emulator;
FEMU's execution backend is selected on the host by `SIMTSSD_CUDA_LIBRARY`.

## Measure 16-token KV pages

Keep `FEMU_QEMU`, `KERNEL` and `SIMTSSD_CUDA_LIBRARY` from the VM setup above:

```bash
export HETGPU_CHECKPOINT_ENABLED=0
python femu-simtssd/bench_cxl.py --contexts 16 256 4096 \
  --iterations 100 --warmup 20 --repeats 3 \
  --output femu-simtssd/build/perf/results.json
```

Defaults: 16-token KV pages, four heads, head dimension 64, FP32, one decode
query and no recomputed rows. The context lengths select 1, 16 and 256 pages
per K/V respectively. Each repeat boots a fresh VM/server and runs numerical
checks through AFDM and SLM/CP before benchmarking. Every iteration rewrites
host operands, page tables and descriptors, clears output, executes CP, reads
output, and verifies it outside the timed region. Clearing forces a real
changed-byte commit even when inputs repeat. Initial KV upload, registration,
Python orchestration and other model layers are outside the measurements.

JSON contains raw nanosecond samples and mean/median/p95 latency split into
write, Execute and read, plus the MRS size and driver/server/QEMU SHA-256 hashes.
`attention_requests_per_second` is the reciprocal mean request latency, not LLM
tokens/s. Logs and generated fixtures stay beside the JSON; the checked-in
correctness fixture is unchanged. This is FEMU SLM/CP software latency, not a
physical CXL bandwidth measurement.

To isolate registration overhead, repeat with `--mrs-bytes 16777216`, the
original full-capacity MRS. To compare server implementations, preserve the
baseline executable before rebuilding and pass `--server /path/to/gpu_server`.
Keep the hetGPU library and checkpoint setting identical. The optimized server
retains ten device buffers, growing them as needed (each at most 64 MiB) and
freeing them at shutdown; successful requests synchronize once. Different
request geometries may retain the sum of each buffer's largest allocation.

`guest/gen_embed.py --decode --context 256 --heads 4 --head-dim 64 --output
/tmp/fixture.h` creates a custom header. Build it with
`make -C femu-simtssd guest BUILD=/tmp/guest-build GUEST_HEADER=/tmp/fixture.h`.
The VM runner accepts `GUEST_BINARY`, `GPU_SERVER_BINARY`, `BENCH_ITERATIONS`,
`BENCH_WARMUP` and `BENCH_MRS_BYTES` for equivalent direct runs; zero MRS bytes
selects the working span and zero iterations selects correctness-only mode.

## Contracts and validation

- `cparam1` selects an entry of the resolved memory-range set; `cparam2` is the
  byte offset of 13 packed 64-byte descriptors within that entry. Every
  descriptor and indirect page offset is relative to the same entry.
- K/V/Q/output use `[heads, rows, head_dim]` FP32. Positions are int32 on the
  wire and converted to int64 for the shared kernels; they are sorted, unique,
  and inside the context. Masks are `[query_rows, context + new_query]` bytes.
- The plugin validates shapes, lengths, offsets and page tables before socket
  I/O. Failed or truncated replies leave its output window unchanged.
- Socket frames are little-endian: u32 body length; a 28-byte header containing
  six u32 fields `(heads, context, hkvd, query, head_dim, reserved=0)` and FP32
  scale; then K/V precomputed, K/V appended, Q, positions and mask. Reply:
  u32 status followed by FP32 output on success. Frame and individual scratch
  buffers are limited to 64 MiB. Socket send/receive timeouts are 30 seconds.
- CP Execute uses a registered MRS with no inline data. Linux passthrough
  cannot set CP's DLEN in reserved command dword 4. CP Load transfers are
  padded to dwords, and SLM Read/Write transfers are dword aligned and chunked.

```bash
SIMTSSD_CUDA_LIBRARY=/absolute/path/to/hetGPU/libnvcuda.so \
  python -m pytest --confcutdir=tests/v1/distributed -q \
  tests/v1/distributed/l2_adapters/test_simtssd_csd_plugin.py
```

These tests compile the real C plugin/server. They cover contiguous and paged
KV, decode with zero recomputed rows, malformed descriptors/frames, fragmented
and truncated socket replies, explicit backend failures, and Python device
storage/program/completion lifecycle. The Python-device tests intercept only
NVMe ioctls and execute the compiled plugin through the selected driver. The
VM test separately validates actual Linux/FEMU command submission.
