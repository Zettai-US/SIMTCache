# SPDX-License-Identifier: Apache-2.0
"""Config parsing and factory registration tests for the simtssd adapter."""

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.config import (
    get_l2_adapter_config_class,
    get_registered_l2_adapter_types,
)
from lmcache.v1.distributed.l2_adapters.factory import create_l2_adapter_from_registry
from lmcache.v1.distributed.l2_adapters.simtssd_l2_adapter import (
    SimtssdL2Adapter,
    SimtssdL2AdapterConfig,
)


def test_type_is_registered() -> None:
    assert "simtssd" in get_registered_l2_adapter_types()
    assert get_l2_adapter_config_class("simtssd") is SimtssdL2AdapterConfig


def test_from_dict_emulator() -> None:
    cfg = SimtssdL2AdapterConfig.from_dict(
        {"device_type": "emulator", "capacity_mb": 8, "timing_enabled": False}
    )
    assert cfg.device_type == "emulator"
    assert cfg.capacity_mb == 8
    assert cfg.max_capacity_bytes == 8 * 1024 * 1024


def test_from_dict_rejects_bad_type() -> None:
    with pytest.raises(ValueError):
        SimtssdL2AdapterConfig.from_dict({"device_type": "scsi"})


def test_from_dict_rejects_nvme_without_path() -> None:
    with pytest.raises(ValueError):
        SimtssdL2AdapterConfig.from_dict({"device_type": "nvme"})


def test_factory_creates_adapter() -> None:
    cfg = SimtssdL2AdapterConfig.from_dict(
        {"device_type": "emulator", "capacity_mb": 2}
    )
    adapter = create_l2_adapter_from_registry(cfg)
    try:
        assert isinstance(adapter, SimtssdL2Adapter)
        assert adapter.caps().channels > 0
    finally:
        adapter.close()
