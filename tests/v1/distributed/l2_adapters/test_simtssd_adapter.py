# SPDX-License-Identifier: Apache-2.0
"""Store/lookup/load/delete behavior tests for the simtssd L2 adapter."""

# Standard
import time
from typing import cast

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.l2_adapters.simtssd_l2_adapter import (
    SimtssdL2Adapter,
    SimtssdL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj


class _RecordingListener:
    """Captures listener callbacks (duck-typed L2AdapterListener)."""

    def __init__(self) -> None:
        self.stored: list[tuple[ObjectKey, int]] = []
        self.accessed: list[ObjectKey] = []
        self.deleted: list[ObjectKey] = []

    def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        self.stored.extend(zip(keys, sizes, strict=True))

    def on_l2_keys_accessed(self, keys: list[ObjectKey]) -> None:
        self.accessed.extend(keys)

    def on_l2_keys_deleted(self, keys: list[ObjectKey]) -> None:
        self.deleted.extend(keys)


class _Buf:
    """Minimal MemoryObj stand-in exposing ``byte_array``."""

    def __init__(self, data: bytes) -> None:
        self._data = bytearray(data)

    @property
    def byte_array(self) -> memoryview:
        """Raw payload bytes."""
        return memoryview(self._data)

    def get_size(self) -> int:
        """Payload size in bytes."""
        return len(self._data)


def _key(h: bytes, salt: str = "alice") -> ObjectKey:
    """Build an ObjectKey."""
    return ObjectKey(chunk_hash=h, model_name="llama", kv_rank=42, cache_salt=salt)


@pytest.fixture
def adapter():
    """Adapter with a recording listener; closed on teardown."""
    adp = SimtssdL2Adapter(
        SimtssdL2AdapterConfig(device_type="emulator", capacity_mb=1)
    )
    listener = _RecordingListener()
    adp.register_listener(listener)
    yield adp, listener
    adp.close()


def _store_and_wait(adp: SimtssdL2Adapter, keys, payloads) -> None:
    """Submit a store task and wait for its completion."""
    tid = adp.submit_store_task(keys, cast("list[MemoryObj]",
                                           [_Buf(p) for p in payloads]))
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if tid in adp.pop_completed_store_tasks():
            return
        time.sleep(0.005)
    pytest.fail("store task did not complete")


def _lookup_and_wait(adp: SimtssdL2Adapter, keys) -> list[bool]:
    """Submit a lookup task and return per-key hit flags."""
    tid = adp.submit_lookup_and_lock_task(
        keys, {0: MemoryLayoutDesc(shapes=[], dtypes=[])}
    )
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        bitmap = adp.query_lookup_and_lock_result(tid)
        if bitmap is not None:
            return [bitmap.test(i) for i in range(len(keys))]
        time.sleep(0.005)
    pytest.fail("lookup task did not complete")


def _load_and_wait(adp: SimtssdL2Adapter, keys, bufs) -> list[bool]:
    """Submit a load task and return per-key success flags."""
    tid = adp.submit_load_task(keys, cast("list[MemoryObj]", bufs))
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        bitmap = adp.query_load_result(tid)
        if bitmap is not None:
            return [bitmap.test(i) for i in range(len(keys))]
        time.sleep(0.005)
    pytest.fail("load task did not complete")


def test_store_lookup_load_roundtrip(adapter) -> None:
    adp, listener = adapter
    k1, k2 = _key(b"\x01"), _key(b"\x02")
    _store_and_wait(adp, [k1, k2], [b"a" * 100, b"b" * 200])
    assert {k for k, _ in listener.stored} == {k1, k2}

    hits = _lookup_and_wait(adp, [k1, _key(b"\xff")])
    assert hits == [True, False]

    out1, out2 = _Buf(b"\x00" * 100), _Buf(b"\x00" * 200)
    ok = _load_and_wait(adp, [k1, k2], [out1, out2])
    assert ok == [True, True]
    assert bytes(out1.byte_array) == b"a" * 100
    assert bytes(out2.byte_array) == b"b" * 200


def test_usage_accounting(adapter) -> None:
    adp, _ = adapter
    k = _key(b"\x03")
    _store_and_wait(adp, [k], [b"x" * 512])
    usage = adp.get_usage()
    assert usage.total_bytes_used == 512
    adp.delete([k])
    assert adp.get_usage().total_bytes_used == 0


def test_delete_frees_space_and_notifies(adapter) -> None:
    adp, listener = adapter
    k = _key(b"\x04")
    _store_and_wait(adp, [k], [b"y" * 256])
    assert adp.debug_get_location(k) is not None
    adp.delete([k])
    assert listener.deleted == [k]
    assert adp.debug_get_location(k) is None


def test_store_skips_when_over_capacity(adapter) -> None:
    adp, _ = adapter
    big = _key(b"\x05")
    _store_and_wait(adp, [big], [b"z" * (2 * 1024 * 1024)])
    assert adp.debug_get_location(big) is None
    assert adp.get_usage().total_bytes_used == 0


def test_event_fds_are_distinct(adapter) -> None:
    adp, _ = adapter
    fds = {
        adp.get_store_event_fd(),
        adp.get_lookup_and_lock_event_fd(),
        adp.get_load_event_fd(),
    }
    assert len(fds) == 3


def test_memory_tags_local_storage(adapter) -> None:
    adp, _ = adapter
    # First Party
    from lmcache.v1.distributed.api import MemoryResidency, MemorySegment

    tags = adp.get_memory_tags()
    assert tags.segment == MemorySegment.STORAGE
    assert tags.residency == MemoryResidency.LOCAL


def test_report_status_reports_device(adapter) -> None:
    adp, _ = adapter
    status = adp.report_status()
    assert status["is_healthy"] is True
    assert "nand_write_bytes" in status["counters"]
