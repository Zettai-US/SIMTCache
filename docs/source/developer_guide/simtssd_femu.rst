SIMT SSD on FEMU with hetGPU
============================

The ``simtssd`` L2 adapter can store KV and execute FP32 fused attention in a
FEMU guest using an SLM memory namespace and a CP compute namespace. A shared
FEMU program forwards computation to a host process loading hetGPU's
``libnvcuda.so``. The host process keeps GPU runtime state outside QEMU.

Build and validate
------------------

Use the ``simtssd-hetgpu`` branch of ``Zettai-US/FEMU``. The validated revision
is ``f2a4b92bcffc75da629256caf93ad6e57f85cf34``. Build the repository components:

.. code-block:: bash

   make -C femu-simtssd all guest
   export SIMTSSD_CUDA_LIBRARY=/absolute/path/to/hetGPU/libnvcuda.so
   export FEMU_QEMU=/absolute/path/to/FEMU/build/qemu-system-x86_64
   export KERNEL=/boot/vmlinuz-7.0.0-43-generic
   bash femu-simtssd/test_cxl_csd.sh

This test requires KVM, static BusyBox, cpio, gzip, modprobe and matching kernel
modules. It creates a disposable guest, tests AFDM and SLM/CP attention against
reference values, and saves logs in ``femu-simtssd/build/vm-logs/``. Success
requires ``SIMTSSD VM PASS: AFDM and SLM/CP``. The server log records the loaded
driver; an invalid explicit driver path fails without fallback.

For a persistent VM, start ``femu-simtssd/build/gpu_server`` on the host and
start FEMU with the same ``SIMTSSD_GPU_SOCK`` environment variable. Set
``csd_program_dir`` to the absolute build directory, ``mode=csd``,
``fdm_size=16``, ``csd_slm_size=16`` and ``csd_cp=on``.

Guest adapter configuration
---------------------------

Pass the following JSON to ``--l2-adapter``, replacing paths with the actual
SLM and CP generic character nodes:

.. code-block:: json

   {
     "type": "simtssd",
     "device_type": "femu",
     "dev_path": "/dev/ng0n2",
     "compute_path": "/dev/ng0n3",
     "capacity_mb": 16
   }

Namespace node suffixes may differ from namespace IDs. The test topology uses
SLM NSID 2 and CP NSID 3; ``guest_test /dev/ng0nX --nsid`` reports the ID.
The adapter identifies both command sets and checks capacity at startup.
One adapter must exclusively own the namespaces and CP program slots 2–15.

``adapter.debug_get_device()`` returns the same device used for KV storage.
It supports standard fused prefill/decode programs with 13 operands, contiguous
or page-indirect KV in SLM, and contiguous CPU buffers for host operands.
Temporary execution staging shares the configured storage budget. Query/wait
consumes each completion once; close unregisters the MRS and unloads programs.

16-token page performance
-------------------------

The adapter registers only the page-rounded SLM prefix containing the request's
KV, page tables and staging. Repeated requests with the same span reuse the
registration. FEMU snapshots and scans registered memory, so excluding unused
capacity reduces small-request latency. Fragmentation below the highest address
still costs snapshots. The host server also reuses GPU scratch allocations.

With the environment from the build example, run:

.. code-block:: bash

   export HETGPU_CHECKPOINT_ENABLED=0
   python femu-simtssd/bench_cxl.py --contexts 16 256 4096 \
     --iterations 100 --warmup 20 --repeats 3 \
     --output femu-simtssd/build/perf/results.json

Every KV page contains 16 tokens. Context lengths are independent of that page
size. The default workload uses four heads, head dimension 64, FP32 and one
decode query. The benchmark boots a real guest, verifies every result and
records raw nanosecond samples plus median/p95 latency for SLM operand writes,
CP Execute and output reads. Initial KV upload, registration, Python adapter
overhead and other model layers are excluded. Reported requests/second is an
attention microbenchmark rate, not model decode throughput or physical CXL
bandwidth. Keep the driver, checkpoint setting and workload fixed when comparing.

``--mrs-bytes 16777216`` reproduces the original full-capacity CP registration;
the default uses the fixture's working span. ``--server`` selects a saved server
binary for comparison. JSON includes binary hashes and paths to guest/server
logs. ``cp_range_bytes`` and ``cp_mrs_registrations`` in the Python device's
counters expose registered-span traffic and registration churn.

Execution limits
----------------

The validated hetGPU target is its NVIDIA backend running on an RTX 5090.
Other hetGPU targets require separate correctness validation. Attention is FP32;
arbitrary ISP programs and GPU-resident host operand buffers are unsupported.
Socket requests and each scratch allocation are bounded to 64 MiB.

SLM is an NVMe memory namespace: this path does not implement CXL Type-3/DAX
coherency, direct CMB mapping, or NAND latency modeling. Traffic counters report
SLM transfers. The ``nvme`` device option uses a different vendor protocol;
``exec_backend`` controls only the Python emulator. For FEMU, select hetGPU on
the host with ``SIMTSSD_CUDA_LIBRARY``.

The repository's ``femu-simtssd/README.md`` documents build commands, wire
layouts and regression tests in detail.
