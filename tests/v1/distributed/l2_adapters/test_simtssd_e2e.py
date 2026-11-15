# SPDX-License-Identifier: Apache-2.0
"""End-to-end test: full MemLLM pipeline through the emulated device."""

# Standard
import importlib.util
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEMO_PATH = _REPO_ROOT / "examples" / "simtssd_rag_demo.py"


def _load_demo():
    """Import the demo module by path (examples/ is not a package)."""
    spec = importlib.util.spec_from_file_location("simtssd_rag_demo", _DEMO_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pipeline_parity() -> None:
    """Device pipeline output matches the host reference; PCIe egress
    is exactly the O_final bytes of every layer (O(1) in context)."""
    demo = _load_demo()
    result = demo.run_pipeline(timing=False)
    assert result["parity"], f"max_err={result['max_err']}"
    counters = result["counters"]
    q_rows = result["n_hkvd"] + demo.N_Q
    expected_egress = demo.HEADS * q_rows * demo.D_HEAD * 4 * demo.LAYERS
    assert counters["pcie_egress_bytes"] == expected_egress


def test_pipeline_with_timing() -> None:
    """The timing model produces positive simulated time."""
    demo = _load_demo()
    result = demo.run_pipeline(timing=True)
    assert result["parity"]
    assert result["counters"]["simulated_time_us"] > 0
