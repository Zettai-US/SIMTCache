# SPDX-License-Identifier: Apache-2.0
"""
Emulated SIMT SSD device.

Executes the same programs and storage commands as the real device on
host torch, so the LMCache-side stack runs and is testable without
hardware. An optional timing/traffic model produces the same counters
as MemLLM's waterfall analysis (NAND / PCIe / DRAM / SRAM bytes and
simulated time) under ablation switches mirroring the paper's
Baseline -> Fused -> PerCh -> Full configurations.
"""

# Standard
from dataclasses import dataclass
import math
import queue
import threading

# First Party
from lmcache.logging import init_logger
from lmcache.v1.distributed.l2_adapters.simtssd.device import IspDevice, PageAllocator
from lmcache.v1.distributed.l2_adapters.simtssd.program import (
    OpFlags,
    OpKind,
    decode_program,
)
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import (
    DeviceCaps,
    DtypeId,
    IspError,
    MemoryRange,
    RangeDir,
    RangeFlags,
    RangeKind,
    Status,
)

logger = init_logger(__name__)

_PCIE_BW_BPS = 16_000_000_000
"""PCIe 4.0 x4-ish reference bandwidth for the timing model."""


@dataclass
class EmulatedDeviceConfig:
    """Configuration for the emulated device (all timing knobs optional).

    The booleans mirror MemLLM's ablation ladder: ``fused`` (single
    NAND pass), ``per_channel`` (per-channel stripes), ``dram_less``
    (partial outputs reduced in SRAM instead of DRAM).
    """

    capacity_mb: float = 1024.0
    page_size: int = 16384
    channels: int = 8
    dies_per_channel: int = 4
    sram_bytes: int = 1 << 20
    dram_bytes: int = 1 << 30
    nand_read_bw_bps: int = 500_000_000
    t_r_us: float = 15.0
    """NAND sensing latency per page read, microseconds."""
    timing_enabled: bool = False
    fused: bool = True
    per_channel: bool = True
    dram_less: bool = True
    exec_backend: str = "cpu"
    """``"cpu"`` runs the interpreter on torch; ``"gpu"`` executes the
    hetgpu PTX kernels on a real GPU (identical math, see
    ``simtssd/hetgpu``)."""

    def __post_init__(self) -> None:
        """Validate the execution backend.

        Raises:
            ValueError: On an unknown exec_backend.
        """
        if self.exec_backend not in ("cpu", "gpu"):
            raise ValueError(
                f"exec_backend must be 'cpu' or 'gpu', got {self.exec_backend!r}"
            )


def _torch_dtype(dtype_id: DtypeId):
    """Map a protocol dtype to its torch dtype.

    Args:
        dtype_id: The protocol dtype.

    Returns:
        The matching torch dtype.
    """
    # Third Party
    import torch

    return {
        DtypeId.FP16: torch.float16,
        DtypeId.FP32: torch.float32,
        DtypeId.BF16: torch.bfloat16,
        DtypeId.INT8: torch.int8,
        DtypeId.BOOL: torch.bool,
        DtypeId.INT32: torch.int32,
    }[dtype_id]


class EmulatedIspDevice(IspDevice):
    """Emulated device: worker-thread execution + traffic counters."""

    def __init__(self, config: EmulatedDeviceConfig) -> None:
        """
        Args:
            config: Capacity / geometry / timing / ablation config.
        """
        self._config = config
        capacity_bytes = int(config.capacity_mb * (1 << 20))
        self._storage = bytearray(capacity_bytes)
        total_pages = capacity_bytes // config.page_size
        self._allocator = PageAllocator(config.page_size, total_pages)
        self._caps = DeviceCaps(
            channels=config.channels,
            dies_per_channel=config.dies_per_channel,
            page_size=config.page_size,
            sram_bytes=config.sram_bytes,
            dram_bytes=config.dram_bytes,
            nand_read_bw_bps=config.nand_read_bw_bps,
            max_ranges_per_execute=64,
            max_program_ops=256,
            max_program_bytes=65536,
        )
        self._programs: dict[int, tuple[int, list]] = {}
        self._next_program_id = 0
        self._next_task_id = 0
        self._task_status: dict[int, Status | None] = {}
        self._lock = threading.Lock()
        self._counters: dict[str, int] = {
            "nand_read_bytes": 0,
            "nand_write_bytes": 0,
            "pcie_ingress_bytes": 0,
            "pcie_egress_bytes": 0,
            "dram_traffic_bytes": 0,
            "sram_traffic_bytes": 0,
            "simulated_time_us": 0,
            "nand_pages_read": 0,
        }
        self._queue: queue.Queue = queue.Queue()
        self._worker = threading.Thread(
            target=self._run_worker, daemon=True, name="simtssd-emulator"
        )
        self._worker.start()

    # ------------------
    # Caps
    # ------------------

    def caps(self) -> DeviceCaps:
        """Return the emulated capability report."""
        return self._caps

    # ------------------
    # Program lifecycle
    # ------------------

    def load_program(self, blob: bytes) -> int:
        """Load a program blob and assign a program id.

        Args:
            blob: Program descriptor.

        Returns:
            The program id.

        Raises:
            IspError: PROGRAM_TOO_LARGE / INVALID_PROGRAM.
        """
        if len(blob) > self._caps.max_program_bytes:
            raise IspError(Status.PROGRAM_TOO_LARGE, f"{len(blob)} bytes")
        try:
            num_ranges, ops = decode_program(blob)
        except ValueError as e:
            raise IspError(Status.INVALID_PROGRAM, str(e)) from e
        with self._lock:
            pid = self._next_program_id
            self._next_program_id += 1
            self._programs[pid] = (num_ranges, ops)
        return pid

    def activate_program(self, program_id: int) -> None:
        """Mark a loaded program executable.

        Args:
            program_id: Id from ``load_program``.

        Raises:
            IspError: INVALID_PROGRAM when unknown.
        """
        with self._lock:
            if program_id not in self._programs:
                raise IspError(Status.INVALID_PROGRAM, f"id {program_id}")

    def delete_program(self, program_id: int) -> None:
        """Drop a program.

        Args:
            program_id: Id from ``load_program``.

        Raises:
            IspError: INVALID_PROGRAM when unknown.
        """
        with self._lock:
            if self._programs.pop(program_id, None) is None:
                raise IspError(Status.INVALID_PROGRAM, f"id {program_id}")

    # ------------------
    # Storage
    # ------------------

    def alloc_pages(self, count: int) -> int:
        """Allocate NAND pages via the page allocator."""
        with self._lock:
            return self._allocator.alloc_pages(count)

    def free_pages(self, lba: int, count: int) -> None:
        """Free a previously allocated page window."""
        with self._lock:
            self._allocator.free_pages(lba, count)

    def submit_write(self, lba: int, data: bytes) -> int:
        """Queue a blob write.

        Args:
            lba: Base page; byte offset is ``lba * page_size``.
            data: Payload bytes.

        Returns:
            Task id.

        Raises:
            IspError: INVALID_RANGE when out of bounds.
        """
        offset = lba * self._caps.page_size
        self._check_bounds(offset, len(data))
        tid = self._new_task()
        payload = bytes(data)
        self._queue.put((tid, self._make_write_task(tid, offset, payload)))
        return tid

    def query_write(self, task_id: int) -> Status | None:
        """Return the write task status, or ``None`` while running."""
        return self._pop_status(task_id)

    def submit_read(self, lba: int, length: int, out: memoryview) -> int:
        """Queue a blob read into ``out``.

        Args:
            lba: Base page; byte offset is ``lba * page_size``.
            length: Bytes to read.
            out: Destination buffer (at least ``length`` bytes).

        Returns:
            Task id.

        Raises:
            IspError: INVALID_RANGE when out of bounds or buffer small.
        """
        offset = lba * self._caps.page_size
        self._check_bounds(offset, length)
        if len(out) < length:
            raise IspError(Status.INVALID_RANGE, "output buffer too small")
        tid = self._new_task()
        self._queue.put((tid, self._make_read_task(tid, offset, length, out)))
        return tid

    def query_read(self, task_id: int) -> Status | None:
        """Return the read task status, or ``None`` while running."""
        return self._pop_status(task_id)

    # ------------------
    # Counters / lifecycle
    # ------------------

    def counters(self) -> dict[str, int]:
        """Snapshot the traffic counters."""
        with self._lock:
            return dict(self._counters)

    def close(self) -> None:
        """Stop the worker thread; pending tasks are discarded."""
        self._queue.put(None)
        self._worker.join(timeout=5.0)

    # ------------------
    # Internals
    # ------------------

    def _check_bounds(self, offset: int, length: int) -> None:
        """Validate a NAND byte window against capacity.

        Args:
            offset: Byte offset into the backing store.
            length: Window length in bytes.

        Raises:
            IspError: INVALID_RANGE when the window is out of bounds.
        """
        if offset + length > len(self._storage):
            raise IspError(Status.INVALID_RANGE, "NAND window out of bounds")

    def _new_task(self) -> int:
        """Register and return a fresh task id."""
        with self._lock:
            tid = self._next_task_id
            self._next_task_id += 1
            self._task_status[tid] = None
        return tid

    def _pop_status(self, task_id: int) -> Status | None:
        """One-shot status consumption."""
        with self._lock:
            return self._task_status.pop(task_id, None)

    def wait_task(self, task_id: int, timeout_s: float = 30.0) -> Status:
        """Block until the task completes.

        Args:
            task_id: Task id from any submit call.
            timeout_s: Max wait in seconds.

        Returns:
            The final status.

        Raises:
            TimeoutError: On timeout.
        """
        import time

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                status = self._task_status.get(task_id)
            if status is not None:
                with self._lock:
                    self._task_status.pop(task_id, None)
                return status
            time.sleep(0.002)
        raise TimeoutError(f"task {task_id} did not complete in {timeout_s}s")

    def _run_worker(self) -> None:
        """Drain the (tid, fn) task queue until closed."""
        while True:
            item = self._queue.get()
            if item is None:
                return
            tid, fn = item
            try:
                fn()
            except Exception:
                logger.exception("simtssd emulator task failed")
                self._set_status(tid, Status.DEVICE_ERROR)
            finally:
                self._queue.task_done()

    def _set_status(self, task_id: int, status: Status) -> None:
        """Record a task status."""
        with self._lock:
            self._task_status[task_id] = status

    def _make_write_task(self, tid: int, offset: int, data: bytes):
        """Build the closure completing a write task.

        Args:
            tid: Task id.
            offset: Byte offset into the backing store.
            data: Payload bytes.

        Returns:
            A zero-arg callable completing the task.
        """

        def run() -> None:
            self._storage[offset : offset + len(data)] = data
            with self._lock:
                self._counters["nand_write_bytes"] += len(data)
                if self._config.timing_enabled:
                    self._counters["simulated_time_us"] += self._nand_time_us(len(data))
            self._set_status(tid, Status.OK)

        return run

    def _make_read_task(self, tid: int, offset: int, length: int, out: memoryview):
        """Build the closure completing a read task.

        Args:
            tid: Task id.
            offset: Byte offset into the backing store.
            length: Byte count.
            out: Destination buffer.

        Returns:
            A zero-arg callable completing the task.
        """

        def run() -> None:
            out[0:length] = self._storage[offset : offset + length]
            with self._lock:
                self._counters["nand_read_bytes"] += length
                if self._config.timing_enabled:
                    self._counters["simulated_time_us"] += self._nand_time_us(length)
            self._set_status(tid, Status.OK)

        return run

    def _nand_time_us(self, num_bytes: int) -> int:
        """Simulated NAND access time in microseconds.

        Args:
            num_bytes: Transferred byte count.

        Returns:
            Simulated microseconds (bandwidth + per-page sensing).
        """
        pages = math.ceil(num_bytes / self._caps.page_size)
        bw_total = self._caps.nand_read_bw_bps * (
            self._config.channels if self._config.per_channel else 1
        )
        return int(num_bytes / bw_total * 1e6 + pages * self._config.t_r_us)

    # ---- execute path (implemented with the interpreter below) ----

    def submit_execute(self, program_id: int, ranges: list[MemoryRange]) -> int:
        """Validate and queue a program execution.

        Args:
            program_id: Activated program id.
            ranges: Operand descriptors; HOST_DMA WRITE ranges must
                carry a tensor ``handle`` the emulator writes into.

        Returns:
            Task id for ``query_execute`` / ``wait_task``.

        Raises:
            IspError: INVALID_PROGRAM when the program is unknown,
                INVALID_RANGE on operand mismatch.
        """
        with self._lock:
            entry = self._programs.get(program_id)
            if entry is None:
                raise IspError(Status.INVALID_PROGRAM, f"id {program_id}")
        num_ranges, ops = entry
        if len(ranges) != num_ranges:
            raise IspError(
                Status.INVALID_RANGE,
                f"program needs {num_ranges} ranges, got {len(ranges)}",
            )
        self._validate_operands(ranges)
        tid = self._new_task()
        self._queue.put((tid, self._make_execute_task(tid, ops, ranges)))
        return tid

    def query_execute(self, task_id: int) -> Status | None:
        """Return the execute task status, or ``None`` while running."""
        return self._pop_status(task_id)

    def _validate_operands(self, ranges: list[MemoryRange]) -> None:
        """Check range kinds/dirs before enqueueing.

        Args:
            ranges: Operand descriptors.

        Raises:
            IspError: INVALID_RANGE on out-of-bounds NAND windows,
                malformed page-indirect ranges, or missing handles on
                HOST_DMA write ranges.
        """
        for r in ranges:
            if r.kind == RangeKind.NAND_LBA:
                if r.flags & RangeFlags.PAGE_INDIRECT:
                    self._validate_page_indirect(r)
                else:
                    self._check_bounds(r.addr, r.length)
            if (
                r.kind == RangeKind.HOST_DMA
                and (r.dir_ & RangeDir.WRITE)
                and r.handle is None
            ):
                raise IspError(
                    Status.INVALID_RANGE, "HOST_DMA write range needs a handle"
                )

    def _validate_page_indirect(self, r: MemoryRange) -> None:
        """Validate a ``PAGE_INDIRECT`` NAND range.

        Args:
            r: The operand descriptor; ``handle`` must carry the u64
                page-offset table and ``page_bytes`` the per-entry
                gather size.

        Raises:
            IspError: INVALID_RANGE on a missing table, zero page
                size, a table too short for the range, or out-of-range
                page offsets.
        """
        if r.page_bytes <= 0:
            raise IspError(Status.INVALID_RANGE, "page-indirect range needs page_bytes")
        table = _as_offset_list(r.handle)
        if table is None or not table:
            raise IspError(Status.INVALID_RANGE, "page-indirect range needs a table")
        if len(table) * r.page_bytes < r.length:
            raise IspError(
                Status.INVALID_RANGE,
                f"table has {len(table)} pages, need {-(-r.length // r.page_bytes)}",
            )
        for off in table:
            self._check_bounds(int(off), r.page_bytes)

    def _make_execute_task(self, tid: int, ops: list, ranges: list[MemoryRange]):
        """Build the closure executing a program.

        Args:
            tid: Task id.
            ops: Parsed program ops.
            ranges: Operand descriptors.

        Returns:
            A zero-arg callable completing the task.
        """

        def run() -> None:
            _run_program(self, ops, ranges)
            _charge_pcie(self, ranges)
            with self._lock:
                if self._config.timing_enabled:
                    self._counters["simulated_time_us"] += self._pcie_time_us(ranges)
            self._set_status(tid, Status.OK)

        return run

    def _pcie_time_us(self, ranges: list[MemoryRange]) -> int:
        """Simulated PCIe transfer time for host ranges, microseconds.

        Args:
            ranges: Operand descriptors.

        Returns:
            Simulated microseconds.
        """
        moved = sum(r.length for r in ranges if r.kind == RangeKind.HOST_DMA)
        return int(moved / _PCIE_BW_BPS * 1e6)


def _charge_pcie(dev: EmulatedIspDevice, ranges: list[MemoryRange]) -> None:
    """Charge PCIe ingress/egress counters for host ranges.

    Args:
        dev: The executing device.
        ranges: Operand descriptors.
    """
    ingress = sum(
        r.length
        for r in ranges
        if r.kind == RangeKind.HOST_DMA and not (r.dir_ & RangeDir.WRITE)
    )
    egress = sum(
        r.length
        for r in ranges
        if r.kind == RangeKind.HOST_DMA and (r.dir_ & RangeDir.WRITE)
    )
    with dev._lock:
        dev._counters["pcie_ingress_bytes"] += ingress
        dev._counters["pcie_egress_bytes"] += egress


def _as_offset_list(handle: object) -> list[int] | None:
    """Coerce a page-table handle to a list of int offsets.

    Args:
        handle: A list/tuple/ndarray/tensor of u64 byte offsets.

    Returns:
        The offsets as ints, or ``None`` when the handle is absent or
        not convertible.
    """
    if handle is None:
        return None
    if hasattr(handle, "tolist"):
        return [int(v) for v in handle.tolist()]
    if isinstance(handle, (list, tuple)):
        try:
            return [int(v) for v in handle]
        except (TypeError, ValueError):
            return None
    return None


def _gather_pages(dev: EmulatedIspDevice, r: MemoryRange):
    """Gather a ``PAGE_INDIRECT`` NAND range through its page table.

    Charges the actual per-page reads (``nand_pages_read``) so the
    waterfall sees the scattered 16-token page pattern; the logical
    NAND read bytes stay charged by the ops that consume them.

    Args:
        dev: The executing device.
        r: The page-indirect operand descriptor (validated already).

    Returns:
        A torch tensor of ``r.shape()`` with the gathered bytes.
    """
    # Third Party
    import torch

    table = _as_offset_list(r.handle) or []
    chunks: list[bytes] = []
    for off in table:
        chunks.append(bytes(dev._storage[off : off + r.page_bytes]))
    raw = b"".join(chunks)[: r.length]
    with dev._lock:
        dev._counters["nand_pages_read"] += len(table)
    t = torch.frombuffer(bytearray(raw), dtype=_torch_dtype(r.dtype))
    return t.reshape(r.shape())


def _materialize(dev: EmulatedIspDevice, ranges: list[MemoryRange]) -> list:
    """Turn descriptors into torch tensors for one execution.

    Direct NAND slices become views into a copy of the backing-store
    window, ``PAGE_INDIRECT`` NAND ranges gather through their page
    table, HOST_DMA ranges borrow the caller's tensor handles
    (zero-copy), and DEV_DRAM ranges are freshly allocated fp32
    scratch buffers.

    Args:
        dev: The executing device.
        ranges: Operand descriptors.

    Returns:
        Tensors aligned with ``ranges``.
    """
    # Third Party
    import torch

    tensors: list = []
    for r in ranges:
        shape = r.shape()
        if r.kind == RangeKind.NAND_LBA:
            if r.flags & RangeFlags.PAGE_INDIRECT:
                tensors.append(_gather_pages(dev, r))
                continue
            raw = bytes(dev._storage[r.addr : r.addr + r.length])
            t = torch.frombuffer(bytearray(raw), dtype=_torch_dtype(r.dtype))
            tensors.append(t.reshape(shape))
        elif r.kind == RangeKind.HOST_DMA:
            tensors.append(r.handle)
        else:
            tensors.append(torch.zeros(shape, dtype=torch.float32))
    return tensors


def _hetgpu_executor(dev: EmulatedIspDevice):
    """Return the hetgpu executor when the GPU backend is enabled.

    Args:
        dev: The executing device.

    Returns:
        The executor, or ``None`` for the CPU backend or when the GPU
        stack is unavailable (logged once per call site).
    """
    if dev._config.exec_backend != "gpu":
        return None
    # First Party
    from lmcache.v1.distributed.l2_adapters.simtssd.hetgpu.executor import (
        get_executor,
    )

    return get_executor()


def _run_program(dev: EmulatedIspDevice, ops: list, ranges: list[MemoryRange]) -> None:
    """Execute a program's ops against materialized operands.

    Implements the five primitives. With ``per_channel`` enabled and
    ``MULTI_CHANNEL`` ops, the KV axis is processed in
    ``caps.channels`` stripes and partial outputs are charged to the
    "SRAM" path (or to DRAM traffic when ``dram_less`` is off),
    mirroring MemLLM's channel-parallel tiling and DRAM-less reduction.
    The emulator computes probabilities in globally normalized form, so
    per-stripe partials sum directly to the full output — numerically
    identical to the LSE merge the hardware performs.

    Args:
        dev: The executing device.
        ops: Parsed program ops.
        ranges: Operand descriptors (validated by the caller).
    """
    # Third Party
    import torch

    tensors = _materialize(dev, ranges)
    cfg = dev._config
    n_stripe = cfg.channels if (cfg.per_channel and cfg.channels > 0) else 1
    gpu = _hetgpu_executor(dev)

    for op in ops:
        if op.kind == OpKind.COPY:
            tensors[op.dst].copy_(tensors[op.src_a])

        elif op.kind == OpKind.FILTER_MERGE:
            pre = tensors[op.src_a].float()
            app = tensors[op.src_b].float()
            positions = tensors[op.mask_range].to(torch.long)
            n_ctx = pre.shape[1]
            n_hkvd = positions.numel()
            n_q = app.shape[1] - n_hkvd
            if gpu is not None:
                merged = gpu.filter_merge(
                    pre.cuda(), app.cuda(), positions.cuda(), n_ctx, n_q
                ).cpu()
            else:
                merged = torch.cat(
                    [pre, pre.new_zeros(pre.shape[0], n_q, pre.shape[2])], dim=1
                )
                merged[:, positions, :] = app[:, :n_hkvd, :]
                merged[:, n_ctx:, :] = app[:, n_hkvd : n_hkvd + n_q, :]
            dst = tensors[op.dst]
            dst.copy_(merged.to(dst.dtype))
            pre_bytes = pre.numel() * pre.element_size()
            passes = 1 if cfg.fused else 2
            pages = -(-pre_bytes // dev.caps().page_size)
            with dev._lock:
                dev._counters["nand_read_bytes"] += pre_bytes * passes
                dev._counters["nand_pages_read"] += pages * passes

        elif op.kind == OpKind.MATMUL:
            a = tensors[op.src_a].float()
            b = tensors[op.src_b].float()
            trans = bool(op.flags & OpFlags.TRANS_B)
            if gpu is not None:
                out = gpu.matmul(a.cuda(), b.cuda().contiguous(), trans, op.param).cpu()
            else:
                bt = b.transpose(-1, -2) if trans else b
                out = (a @ bt) * op.param
            if op.flags & OpFlags.MULTI_CHANNEL:
                dst = tensors[op.dst]
                if gpu is None:
                    bt = b.transpose(-1, -2) if trans else b
                    acc = torch.zeros_like(out)
                    kv_axis = bt.shape[-2]
                    edges = [(i * kv_axis) // n_stripe for i in range(n_stripe + 1)]
                    for s in range(n_stripe):
                        s0, s1 = edges[s], edges[s + 1]
                        acc += (a[..., s0:s1] @ bt[..., s0:s1, :]) * op.param
                    dst.copy_(acc.to(dst.dtype))
                else:
                    dst.copy_(out.to(dst.dtype))
                partial_bytes = out.numel() * 4 * n_stripe
                with dev._lock:
                    if cfg.dram_less:
                        dev._counters["sram_traffic_bytes"] += partial_bytes
                    else:
                        dev._counters["dram_traffic_bytes"] += partial_bytes
            else:
                tensors[op.dst].copy_(out.to(tensors[op.dst].dtype))

        elif op.kind == OpKind.SOFTMAX_TILE:
            x = tensors[op.src_a].float()
            mask = tensors[op.mask_range].bool()
            if gpu is not None:
                probs = gpu.softmax_masked(x.cuda(), mask.cuda()).cpu()
            else:
                m = x.masked_fill(
                    ~mask.view(1, mask.shape[-2], mask.shape[-1]).expand_as(x),
                    float("-inf"),
                )
                row_max = m.amax(dim=-1, keepdim=True)
                safe_max = torch.where(
                    torch.isinf(row_max), torch.zeros_like(row_max), row_max
                )
                e = torch.exp(m - safe_max)
                denom = e.sum(dim=-1, keepdim=True).clamp(min=1e-30)
                probs = e / denom
            tensors[op.dst].copy_(probs.to(tensors[op.dst].dtype))

        elif op.kind == OpKind.LSE_REDUCE:
            dst = tensors[op.dst]
            dst.copy_(tensors[op.src_a])
            merge_bytes = dst.numel() * 4
            with dev._lock:
                if cfg.dram_less:
                    dev._counters["sram_traffic_bytes"] += merge_bytes
                else:
                    dev._counters["dram_traffic_bytes"] += merge_bytes

        else:
            raise IspError(Status.INVALID_PROGRAM, f"unknown op {op.kind}")

    # Charge the Q_broadcast / append ingress to internal SRAM once.
    with dev._lock:
        for r in ranges:
            if r.kind == RangeKind.HOST_DMA and not (r.dir_ & RangeDir.WRITE):
                dev._counters["sram_traffic_bytes"] += r.length
