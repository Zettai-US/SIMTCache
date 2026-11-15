# SPDX-License-Identifier: Apache-2.0
"""Storage-path tests for EmulatedIspDevice."""

# Standard
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.simtssd.emulator import (
    EmulatedDeviceConfig,
    EmulatedIspDevice,
)
from lmcache.v1.distributed.l2_adapters.simtssd.protocol import IspError, Status


@pytest.fixture
def dev() -> EmulatedIspDevice:
    """A small emulated device, closed on teardown."""
    dev = EmulatedIspDevice(
        EmulatedDeviceConfig(capacity_mb=1, page_size=4096, channels=2)
    )
    yield dev
    dev.close()


def wait_status(query, task_id: int, timeout_s: float = 10.0):
    """Poll a query callable until it yields a non-None status."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status = query(task_id)
        if status is not None:
            return status
        time.sleep(0.005)
    raise TimeoutError(f"task {task_id} did not complete")


def test_write_read_roundtrip(dev: EmulatedIspDevice) -> None:
    lba = dev.alloc_pages(2)
    payload = bytes(range(256)) * 40  # 10240 bytes, unaligned to 4096
    tid = dev.submit_write(lba, payload)
    assert wait_status(dev.query_write, tid) == Status.OK

    out = bytearray(len(payload))
    tid = dev.submit_read(lba, len(payload), memoryview(out))
    assert wait_status(dev.query_read, tid) == Status.OK
    assert bytes(out) == payload


def test_read_out_of_bounds_fails(dev: EmulatedIspDevice) -> None:
    lba = dev.alloc_pages(1)
    with pytest.raises(IspError) as exc:
        dev.submit_read(lba, 2 * 4096 + 1, memoryview(bytearray(8192)))
    assert exc.value.status == Status.INVALID_RANGE


def test_write_updates_counters(dev: EmulatedIspDevice) -> None:
    lba = dev.alloc_pages(1)
    tid = dev.submit_write(lba, b"\x00" * 1000)
    wait_status(dev.query_write, tid)
    counters = dev.counters()
    assert counters["nand_write_bytes"] >= 1000


def test_wait_task_on_write(dev: EmulatedIspDevice) -> None:
    lba = dev.alloc_pages(1)
    tid = dev.submit_write(lba, b"abc")
    assert dev.wait_task(tid, timeout_s=10.0) == Status.OK


def test_caps_report(dev: EmulatedIspDevice) -> None:
    caps = dev.caps()
    assert caps.channels == 2
    assert caps.page_size == 4096


def test_concurrent_writes_are_thread_safe(dev: EmulatedIspDevice) -> None:
    lbas = [dev.alloc_pages(1) for _ in range(8)]
    tids = [dev.submit_write(lba, bytes([i]) * 100) for i, lba in enumerate(lbas)]
    for tid in tids:
        assert dev.wait_task(tid, timeout_s=10.0) == Status.OK
