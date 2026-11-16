# SPDX-License-Identifier: Apache-2.0
"""
L2 adapter for a SIMT SSD computational storage device.

Stores KV cache objects on the device's NAND and exposes the same
``IspDevice`` for program offload (attention on stored KV). Backends:
``emulator`` (host torch execution, no hardware needed) and ``nvme``
(NVMe passthrough on a protocol-capable device).
"""

# Future
from __future__ import annotations

# Standard
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional
import queue
import threading

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
    from lmcache.v1.distributed.internal_api import L1MemoryDesc
    from lmcache.v1.distributed.l2_adapters.simtssd.device import IspDevice
    from lmcache.v1.memory_management import MemoryObj

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.logging import init_logger
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.internal_api import L2StoreResult
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.l2_adapters.simtssd.emulator import (
    EmulatedDeviceConfig,
    EmulatedIspDevice,
)
from lmcache.v1.distributed.l2_adapters.simtssd.femu_device import (
    FemuDeviceConfig,
    FemuIspDevice,
)
from lmcache.v1.distributed.l2_adapters.simtssd.kv_format import (
    DEFAULT_PAGE_TOKENS,
    KVFormat,
)
from lmcache.v1.distributed.l2_adapters.simtssd.nvme_device import (
    NvmeDeviceConfig,
    NvmeIspDevice,
)
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import (
    DtypeId,
    IspError,
    Status,
)
from lmcache.v1.platform import create_event_notifier

logger = init_logger(__name__)


@dataclass
class _StoreTask:
    """Queued store work: NAND writes + completion bookkeeping."""

    task_id: L2TaskId
    allocations: list[tuple[ObjectKey, int, int, int]]
    """(key, lba, size, object index) per stored object."""
    payloads: list[bytes]

    def run(self, adp: SimtssdL2Adapter) -> None:
        """Write payloads, notify listeners, and complete the task.

        Args:
            adp: The owning adapter.
        """
        total = 0
        stored_keys: list[ObjectKey] = []
        stored_sizes: list[int] = []
        for (key, lba, size, _idx), payload in zip(
            self.allocations, self.payloads, strict=True
        ):
            tid = adp._device.submit_write(lba, payload)
            status = adp._device.wait_task(tid, timeout_s=30.0)
            if status != Status.OK:
                raise IspError(status, f"device write failed for {key}")
            total += size
            stored_keys.append(key)
            stored_sizes.append(size)
        with adp._lock:
            adp._completed_stores[self.task_id] = L2StoreResult(True, total)
        if stored_keys:
            adp._notify_keys_stored(stored_keys, stored_sizes)
        adp._store_efd.notify()


@dataclass
class _LookupTask:
    """Queued lookup+lock work over the in-adapter index."""

    task_id: L2TaskId
    keys: list[ObjectKey]

    def run(self, adp: SimtssdL2Adapter) -> None:
        """Build the hit bitmap and complete the task.

        Args:
            adp: The owning adapter.
        """
        bitmap = Bitmap(len(self.keys))
        with adp._lock:
            for i, key in enumerate(self.keys):
                if key in adp._entries:
                    bitmap.set(i)
                    adp._locked[key] += 1
            adp._completed_lookups[self.task_id] = bitmap
        adp._lookup_efd.notify()


@dataclass
class _LoadTask:
    """Queued load work: NAND reads into caller buffers."""

    task_id: L2TaskId
    keys: list[ObjectKey]
    buffers: list[memoryview]

    def run(self, adp: SimtssdL2Adapter) -> None:
        """Read payloads into the destination buffers.

        Args:
            adp: The owning adapter.
        """
        bitmap = Bitmap(len(self.keys))
        accessed: list[ObjectKey] = []
        for i, key in enumerate(self.keys):
            with adp._lock:
                entry = adp._entries.get(key)
            if entry is None:
                continue
            lba, size = entry
            tid = adp._device.submit_read(lba, size, self.buffers[i])
            status = adp._device.wait_task(tid, timeout_s=30.0)
            if status != Status.OK:
                raise IspError(status, f"device read failed for {key}")
            bitmap.set(i)
            accessed.append(key)
        with adp._lock:
            adp._completed_loads[self.task_id] = bitmap
        if accessed:
            adp._notify_keys_accessed(accessed)
        adp._load_efd.notify()


class SimtssdL2AdapterConfig(L2AdapterConfigBase):
    """Config for the SIMT SSD L2 adapter.

    Fields:
    - device_type: "emulator", "nvme", or "femu" (SLM/CP).
    - capacity_mb: storage budget in MB (emulator or FEMU, including staging).
    - dev_path: NVMe path, or FEMU SLM generic node (required for devices).
    - compute_path: FEMU CP generic node on the same controller.
    - timing_enabled: emulator timing/traffic model toggle.
    - exec_backend: emulator primitive execution, "cpu" (torch) or
      "gpu" (hetgpu PTX kernels on a real GPU; identical math).
    - kv_format: optional SIMT KV geometry enabling the device-native
      16-token page layout (default page_tokens=16).
    """

    def __init__(
        self,
        device_type: str,
        capacity_mb: float = 1024.0,
        dev_path: str = "",
        timing_enabled: bool = False,
        exec_backend: str = "cpu",
        kv_format: KVFormat | dict | None = None,
        compute_path: str = "",
    ) -> None:
        self.device_type = device_type
        self.capacity_mb = capacity_mb
        self.dev_path = dev_path
        self.compute_path = compute_path
        self.timing_enabled = timing_enabled
        if exec_backend not in ("cpu", "gpu"):
            raise ValueError(
                f"exec_backend must be 'cpu' or 'gpu', got {exec_backend!r}"
            )
        self.exec_backend = exec_backend
        if isinstance(kv_format, dict):
            kv_format = self._parse_kv_format(kv_format)
        self.kv_format = kv_format
        self.max_capacity_bytes = int(capacity_mb * (1 << 20))

    @classmethod
    def from_dict(cls, d: dict) -> SimtssdL2AdapterConfig:
        """Parse the adapter config from a JSON-style dict.

        Args:
            d: Dict with ``device_type`` and optional fields.

        Returns:
            The parsed config.

        Raises:
            ValueError: On unknown device type, missing device paths,
                non-positive capacity, a malformed kv_format, or an
                unknown exec_backend.
        """
        device_type = d.get("device_type")
        if device_type not in ("emulator", "nvme", "femu"):
            raise ValueError(
                f"device_type must be emulator, nvme or femu, got {device_type!r}"
            )
        dev_path = d.get("dev_path", "")
        if device_type in ("nvme", "femu") and not dev_path:
            raise ValueError(f"dev_path is required for device_type {device_type!r}")
        compute_path = d.get("compute_path", "")
        if device_type == "femu" and not compute_path:
            raise ValueError("compute_path is required for device_type 'femu'")
        capacity_mb = d.get("capacity_mb", 1024.0)
        if not isinstance(capacity_mb, (int, float)) or capacity_mb <= 0:
            raise ValueError("capacity_mb must be a positive number")
        timing_enabled = bool(d.get("timing_enabled", False))
        exec_backend = d.get("exec_backend", "cpu")
        return cls(
            device_type=device_type,
            capacity_mb=float(capacity_mb),
            dev_path=str(dev_path),
            compute_path=str(compute_path),
            timing_enabled=timing_enabled,
            exec_backend=str(exec_backend),
            kv_format=cls._parse_kv_format(d.get("kv_format")),
        )

    @classmethod
    def _parse_kv_format(cls, d: object) -> KVFormat | None:
        """Parse the optional SIMT KV geometry.

        Args:
            d: Dict with ``layers``, ``heads``, ``head_dim`` and
                optional ``dtype_id`` / ``page_tokens`` (default 16),
                or ``None``.

        Returns:
            The parsed format, or ``None`` for passthrough layout.

        Raises:
            ValueError: When the dict is malformed.
        """
        if d is None:
            return None
        if not isinstance(d, dict):
            raise ValueError(f"kv_format must be a dict, got {type(d).__name__}")
        try:
            return KVFormat(
                layers=int(d["layers"]),
                heads=int(d["heads"]),
                head_dim=int(d["head_dim"]),
                dtype=DtypeId(int(d.get("dtype_id", DtypeId.FP32))),
                page_tokens=int(d.get("page_tokens", DEFAULT_PAGE_TOKENS)),
            )
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"invalid kv_format: {e}") from e

    @classmethod
    def help(cls) -> str:
        """Return CLI help text for the config fields."""
        return (
            "Simtssd L2 adapter config fields:\n"
            "- device_type (str): 'emulator', 'nvme', or 'femu' (required)\n"
            "- capacity_mb (float): emulated capacity in MB"
            " (emulator/FEMU including staging, default 1024)\n"
            "- dev_path (str): NVMe or FEMU SLM generic node (required)\n"
            "- compute_path (str): FEMU CP generic node (femu, required)\n"
            "- timing_enabled (bool): emulator timing model (default false)\n"
            "- exec_backend (str): emulator primitive execution, 'cpu' or"
            " 'gpu' (hetgpu PTX on a real GPU, default 'cpu')\n"
            "- kv_format (dict): SIMT KV geometry {layers, heads, head_dim,"
            " dtype_id, page_tokens=16} enabling the device-native"
            " 16-token page layout"
        )


class SimtssdL2Adapter(L2AdapterInterface):
    """L2 adapter over an ``IspDevice`` (emulator or NVMe backend)."""

    def __init__(self, config: SimtssdL2AdapterConfig) -> None:
        """Create the adapter, its device, and the worker thread.

        Args:
            config: Parsed adapter config.
        """
        super().__init__(max_capacity_bytes=config.max_capacity_bytes)
        self._config = config
        self._device = self._create_device(config)
        self._store_efd = create_event_notifier()
        self._lookup_efd = create_event_notifier()
        self._load_efd = create_event_notifier()
        self._entries: dict[ObjectKey, tuple[int, int]] = {}  # key -> (lba, size)
        self._kv_tables: dict[ObjectKey, dict[tuple[int, int], list[int]]] = {}
        self._locked: dict[ObjectKey, int] = defaultdict(int)
        self._completed_stores: dict[L2TaskId, L2StoreResult] = {}
        self._completed_lookups: dict[L2TaskId, Bitmap] = {}
        self._completed_loads: dict[L2TaskId, Bitmap] = {}
        self._next_task_id: L2TaskId = 0
        self._lock = threading.Lock()
        self._task_queue: queue.Queue = queue.Queue()
        self._worker = threading.Thread(
            target=self._run_worker, daemon=True, name="simtssd-l2-adapter"
        )
        self._worker.start()

    def _create_device(self, config: SimtssdL2AdapterConfig) -> IspDevice:
        """Instantiate the configured backend device.

        Args:
            config: Parsed adapter config.

        Returns:
            The device instance.

        Raises:
            ValueError: On unsupported device_type.
        """
        if config.device_type == "emulator":
            return EmulatedIspDevice(
                EmulatedDeviceConfig(
                    capacity_mb=config.capacity_mb,
                    timing_enabled=config.timing_enabled,
                    exec_backend=config.exec_backend,
                )
            )
        if config.device_type == "femu":
            return FemuIspDevice(
                FemuDeviceConfig(
                    dev_path=config.dev_path,
                    compute_path=config.compute_path,
                    capacity_bytes=config.max_capacity_bytes,
                )
            )
        return NvmeIspDevice(NvmeDeviceConfig(dev_path=config.dev_path))

    def caps(self):
        """Return the underlying device capability report."""
        return self._device.caps()

    # --------------------
    # Event Fd Interface
    # --------------------

    def get_store_event_fd(self) -> int:
        """Event fd signaled on store completion."""
        return self._store_efd.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        """Event fd signaled on lookup+lock completion."""
        return self._lookup_efd.fileno()

    def get_load_event_fd(self) -> int:
        """Event fd signaled on load completion."""
        return self._load_efd.fileno()

    # --------------------
    # Store Interface
    # --------------------

    def submit_store_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        """Queue a store of the given objects into device NAND.

        Duplicate keys and objects over capacity are skipped; the
        result reports only bytes actually written. With ``kv_format``
        configured, payloads must follow the SIMT KV token-major
        format and a 16-token page-offset table is recorded per
        (layer, K/V) tensor for page-indirect attention access.

        Args:
            keys: Keys to store.
            objects: Payloads (``byte_array`` is read from each).

        Returns:
            The store task id.
        """
        allocations: list[tuple[ObjectKey, int, int, int]] = []
        tables: dict[ObjectKey, dict[tuple[int, int], list[int]]] = {}
        page_size = self._device.caps().page_size
        with self._lock:
            for idx, (key, obj) in enumerate(zip(keys, objects, strict=True)):
                size = obj.get_size()
                if key in self._entries or size > self._max_capacity_bytes:
                    continue
                try:
                    lba = self._device.alloc_pages(max(-(-size // page_size), 1))
                except IspError:
                    logger.warning(
                        "simtssd adapter: out of device space; skipping %s", key
                    )
                    continue
                self._entries[key] = (lba, size)
                allocations.append((key, lba, size, idx))
                if self._config.kv_format is not None:
                    tables[key] = self._build_kv_tables(key, lba, size)
            self._kv_tables.update(tables)
        payloads = [
            bytes(objects[idx].byte_array[:size])
            for (_key, _lba, size, idx) in allocations
        ]
        task = _StoreTask(
            task_id=self._new_task_id(), allocations=allocations, payloads=payloads
        )
        self._task_queue.put(task)
        return task.task_id

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        """Pop completed store tasks keyed by task id."""
        with self._lock:
            done = self._completed_stores
            self._completed_stores = {}
        return done

    # --------------------
    # Lookup and Lock Interface
    # --------------------

    def submit_lookup_and_lock_task(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> L2TaskId:
        """Queue a lookup+lock over the in-adapter index.

        Args:
            keys: Keys to look up.
            group_layout_descs: Advisory layouts; ignored here.

        Returns:
            The lookup task id.
        """
        task = _LookupTask(task_id=self._new_task_id(), keys=list(keys))
        self._task_queue.put(task)
        return task.task_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        """Return the lookup hit bitmap once, or ``None`` while running."""
        with self._lock:
            return self._completed_lookups.pop(task_id, None)

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        """Unlock keys.

        The lock refcount lives in this adapter's memory, so unlock is
        a local decrement with no device interaction and no retry path.

        Args:
            keys: Keys to unlock.
        """
        with self._lock:
            for key in keys:
                if key not in self._locked:
                    continue
                if self._locked[key] <= 1:
                    del self._locked[key]
                else:
                    self._locked[key] -= 1

    # --------------------
    # Load Interface
    # --------------------

    def submit_load_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        """Queue a load of stored payloads into the given buffers.

        Args:
            keys: Keys to load.
            objects: Destination buffers (``byte_array`` is written).

        Returns:
            The load task id.
        """
        task = _LoadTask(
            task_id=self._new_task_id(),
            keys=list(keys),
            buffers=[memoryview(obj.byte_array) for obj in objects],
        )
        self._task_queue.put(task)
        return task.task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        """Return the load result bitmap once, or ``None`` while running."""
        with self._lock:
            return self._completed_loads.pop(task_id, None)

    # --------------------
    # Memory Tags / Status
    # --------------------

    def get_memory_tags(self) -> MemoryTags:
        """Local NVMe storage tags."""
        return MemoryTags(MemorySegment.STORAGE, MemoryResidency.LOCAL)

    def report_status(self) -> dict:
        """Health plus device counters."""
        healthy = True
        try:
            counters = self._device.counters()
        except Exception:
            logger.exception("simtssd adapter: device counters failed")
            healthy = False
            counters = {}
        return {
            "is_healthy": healthy,
            "type": "SimtssdL2Adapter",
            "device_type": self._config.device_type,
            "stored_object_count": len(self._entries),
            "counters": counters,
        }

    # --------------------
    # Eviction Interface
    # --------------------

    def delete(self, keys: list[ObjectKey]) -> None:
        """Delete keys from the index and free their NAND pages.

        Args:
            keys: Keys to remove.
        """
        page_size = self._device.caps().page_size
        freed: list[tuple[ObjectKey, int]] = []
        with self._lock:
            for key in keys:
                entry = self._entries.pop(key, None)
                self._kv_tables.pop(key, None)
                if entry is None:
                    continue
                lba, size = entry
                self._device.free_pages(lba, max(-(-size // page_size), 1))
                freed.append((key, size))
        if freed:
            self._notify_keys_deleted([k for k, _ in freed], [s for _, s in freed])

    def close(self) -> None:
        """Stop the worker and release the device and event fds."""
        self._task_queue.put(None)
        self._worker.join(timeout=5.0)
        self._device.close()
        self._store_efd.close()
        self._lookup_efd.close()
        self._load_efd.close()

    # --------------------
    # Debug helpers
    # --------------------

    def debug_get_location(self, key: ObjectKey) -> tuple[int, int] | None:
        """Return ``(lba, size)`` for a stored key (debug/tests).

        Args:
            key: The stored key.

        Returns:
            The NAND location, or ``None`` if absent.
        """
        with self._lock:
            return self._entries.get(key)

    def debug_get_device(self) -> IspDevice:
        """Expose the underlying device for compute offload (debug)."""
        return self._device

    def debug_get_kv_table(
        self, key: ObjectKey, layer: int, kv: int
    ) -> list[int] | None:
        """Return the device-native page table of one stored tensor.

        Only populated when ``kv_format`` is configured at store time.

        Args:
            key: The stored key.
            layer: Layer index.
            kv: 0 for K, 1 for V.

        Returns:
            The u64 byte-offset page table, or ``None`` when absent.
        """
        with self._lock:
            tables = self._kv_tables.get(key)
        if tables is None:
            return None
        return tables.get((layer, kv))

    # --------------------
    # KV page tables
    # --------------------

    def _build_kv_tables(
        self, key: ObjectKey, lba: int, size: int
    ) -> dict[tuple[int, int], list[int]]:
        """Build the 16-token page tables for a stored KV blob.

        The blob must follow the SIMT KV token-major format
        ``[layers][2][heads][tokens][head_dim]``.

        Args:
            key: The stored key (for error messages).
            lba: The blob's base LBA.
            size: Payload byte size.

        Returns:
            One page-offset table per ``(layer, kv)`` tensor.

        Raises:
            ValueError: When the payload size does not match the
                configured geometry.
        """
        fmt = self._config.kv_format
        assert fmt is not None  # callers guard on kv_format
        token_set_bytes = 2 * fmt.heads * fmt.head_dim * fmt.dtype.itemsize
        blob_bytes = fmt.layers * token_set_bytes
        if size % blob_bytes != 0:
            raise ValueError(
                f"simtssd adapter: payload for {key} is {size} bytes, not a "
                f"multiple of the SIMT KV format ({blob_bytes} bytes per token "
                f"with layers={fmt.layers})"
            )
        n_tokens = size // blob_bytes
        base_offset = lba * self._device.caps().page_size
        tables: dict[tuple[int, int], list[int]] = {}
        for layer in range(fmt.layers):
            for kv in range(2):
                span = fmt.kv_span(layer, kv, n_tokens)
                tables[(layer, kv)] = fmt.page_table(
                    n_tokens, base_offset, tensor_span=span
                )
        return tables

    # --------------------
    # Worker
    # --------------------

    def _new_task_id(self) -> L2TaskId:
        """Allocate the next task id."""
        with self._lock:
            self._next_task_id += 1
            return self._next_task_id

    def _run_worker(self) -> None:
        """Execute queued storage tasks until closed."""
        while True:
            task = self._task_queue.get()
            if task is None:
                return
            try:
                task.run(self)
            except Exception:
                logger.exception("simtssd adapter task failed")
                self._fail_task(task)
            finally:
                self._task_queue.task_done()

    def _fail_task(self, task: object) -> None:
        """Complete a failed task so pollers never hang.

        Store tasks report a failed result; lookup/load tasks complete
        with an all-zero bitmap (misses).

        Args:
            task: The failed task object.
        """
        if isinstance(task, _StoreTask):
            with self._lock:
                self._completed_stores[task.task_id] = L2StoreResult(False, 0)
            self._store_efd.notify()
        elif isinstance(task, _LookupTask):
            with self._lock:
                self._completed_lookups[task.task_id] = Bitmap(len(task.keys))
            self._lookup_efd.notify()
        elif isinstance(task, _LoadTask):
            with self._lock:
                self._completed_loads[task.task_id] = Bitmap(len(task.keys))
            self._load_efd.notify()


# Self-register config type and adapter factory
register_l2_adapter_type("simtssd", SimtssdL2AdapterConfig)


def _create_simtssd_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: Optional[L1MemoryDesc] = None,
) -> L2AdapterInterface:
    """Create a SimtssdL2Adapter from config.

    Args:
        config: The parsed adapter config.
        l1_memory_desc: Unused for this adapter.

    Returns:
        A new adapter instance.
    """
    return SimtssdL2Adapter(config)  # type: ignore[arg-type]


register_l2_adapter_factory("simtssd", _create_simtssd_adapter)
