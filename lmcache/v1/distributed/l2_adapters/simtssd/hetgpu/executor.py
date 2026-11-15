# SPDX-License-Identifier: Apache-2.0
"""
hetgpu executor: runs the SIMT SSD compute fabric as PTX on a real GPU.

The CUDA sources in ``simtssd_hetgpu_kernels.cu`` are compiled at
runtime through NVRTC and loaded via the CUDA driver API (cuModuleLoad
Data), so the functional execution happens on hardware — the same PTX
the FEMU in-storage engine launches — while SSD-side timing stays in
the device model. No new dependencies: NVRTC ships with the CUDA
toolkit (and with torch's bundled CUDA wheels), libcuda comes with the
driver.

All tensors crossing this API are torch CUDA fp32 tensors (int64 for
positions, bool for masks); memory comes from torch's allocator, which
shares the primary context this executor attaches to, so kernels can
consume ``tensor.data_ptr()`` directly with no copies.
"""

# Standard
import ctypes
import ctypes.util
import glob
import os
import pathlib
from typing import Callable

# Third Party
import torch

# First Party
from lmcache.logging import init_logger

logger = init_logger(__name__)

_KERNELS_FILE = pathlib.Path(__file__).parent / "simtssd_hetgpu_kernels.cu"
_BLOCK = 256

_CUDA_SUCCESS = 0


def _find_so(*names: str) -> str | None:
    """Locate a shared library by candidate names and search paths.

    Args:
        names: Library soname candidates (e.g. ``libnvrtc.so.12``).

    Returns:
        The first existing path, or ``None``.
    """
    candidates: list[str] = []
    for name in names:
        found = ctypes.util.find_library(name)
        if found:
            return found
        candidates.extend(glob.glob(f"/usr/local/cuda*/lib64/{name}*"))
        candidates.extend(glob.glob(f"/usr/lib/x86_64-linux-gnu/{name}*"))
    import site

    for prefix in {site.getsitepackages()[0], site.getusersitepackages()}:
        candidates.extend(glob.glob(f"{prefix}/nvidia/*/lib/{name}*"))
        candidates.extend(glob.glob(f"{prefix}/torch/lib/{name}*"))
    for path in candidates:
        if os.path.exists(path.split(".so")[0] + ".so") or os.path.exists(path):
            first = candidates[0]
            base = first.split(".so")[0]
            for real in (base + ".so", base + ".so.12", base + ".so.12.0"):
                if os.path.exists(real):
                    return real
            return first
    return None


class _Cuda:
    """Thin ctypes bindings over NVRTC and the CUDA driver API."""

    def __init__(self) -> None:
        """Resolve and bind libnvrtc + libcuda.

        Raises:
            RuntimeError: When either library is unavailable.
        """
        nvrtc_path = _find_so("libnvrtc.so.12", "libnvrtc.so")
        cuda_path = _find_so("libcuda.so.1", "libcuda.so")
        if nvrtc_path is None or cuda_path is None:
            raise RuntimeError(
                f"hetgpu requires libnvrtc ({nvrtc_path}) and libcuda ({cuda_path})"
            )
        self.nvrtc = ctypes.CDLL(nvrtc_path)
        self.cuda = ctypes.CDLL(cuda_path)

        self.nvrtcCreateProgram = self.nvrtc.nvrtcCreateProgram
        self.nvrtcCreateProgram.restype = ctypes.c_int
        self.nvrtcCompileProgram = self.nvrtc.nvrtcCompileProgram
        self.nvrtcCompileProgram.restype = ctypes.c_int
        self.nvrtcGetPTXSize = self.nvrtc.nvrtcGetPTXSize
        self.nvrtcGetPTXSize.restype = ctypes.c_int
        self.nvrtcGetPTX = self.nvrtc.nvrtcGetPTX
        self.nvrtcGetPTX.restype = ctypes.c_int
        self.nvrtcGetProgramLogSize = self.nvrtc.nvrtcGetProgramLogSize
        self.nvrtcGetProgramLogSize.restype = ctypes.c_int
        self.nvrtcGetProgramLog = self.nvrtc.nvrtcGetProgramLog
        self.nvrtcGetProgramLog.restype = ctypes.c_int

        for fn in (
            "cuInit",
            "cuDeviceGet",
            "cuDevicePrimaryCtxRetain",
            "cuCtxSetCurrent",
            "cuModuleLoadData",
            "cuModuleGetFunction",
            "cuLaunchKernel",
            "cuGetErrorName",
            "cuStreamSynchronize",
        ):
            getattr(self.cuda, fn).restype = ctypes.c_int
        self.cuda.cuMemAlloc.restype = ctypes.c_int

    def err(self, result: int, api: str) -> None:
        """Raise on a non-success CUDA result.

        Args:
            result: The CUDA/NVRTC result code.
            api: The API name for the message.

        Raises:
            RuntimeError: When ``result`` is not CUDA_SUCCESS.
        """
        if result == _CUDA_SUCCESS:
            return
        name = ctypes.c_char_p()
        detail = hex(result)
        if (
            self.cuda.cuGetErrorName(result, ctypes.byref(name)) == _CUDA_SUCCESS
            and name.value is not None
        ):
            detail = name.value.decode()
        raise RuntimeError(f"hetgpu: {api} failed: {detail}")
        raise RuntimeError(f"hetgpu: {api} failed: {detail}")


def nvrtc_compile(cuda: _Cuda, source: str, name: str) -> bytes:
    """Compile CUDA C source to PTX via NVRTC.

    Args:
        cuda: The bound libraries.
        source: The ``.cu`` source text.
        name: Program name for logs.

    Returns:
        The compiled PTX bytes.

    Raises:
        RuntimeError: On compilation failure (log included).
    """
    prog = ctypes.c_void_p()
    src = ctypes.create_string_buffer(source.encode())
    cuda.err(
        cuda.nvrtcCreateProgram(ctypes.byref(prog), src, name.encode(), 0, None, None),
        "nvrtcCreateProgram",
    )
    opts = (ctypes.c_char_p * 2)(
        b"--std=c++17",
        b"-arch=compute_80",
    )
    result = cuda.nvrtcCompileProgram(prog, 2, opts)
    if result != _CUDA_SUCCESS:
        log_size = ctypes.c_size_t()
        cuda.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
        log = ctypes.create_string_buffer(log_size.value)
        cuda.nvrtcGetProgramLog(prog, log)
        raise RuntimeError(f"hetgpu: NVRTC compile failed: {log.value.decode()}")
    ptx_size = ctypes.c_size_t()
    cuda.err(cuda.nvrtcGetPTXSize(prog, ctypes.byref(ptx_size)), "nvrtcGetPTXSize")
    ptx = ctypes.create_string_buffer(ptx_size.value)
    cuda.err(cuda.nvrtcGetPTX(prog, ptx), "nvrtcGetPTX")
    return ptx.value or b""


class HetGpuExecutor:
    """Launches the SIMT SSD primitives as PTX kernels on a real GPU."""

    def __init__(self, device_index: int = 0) -> None:
        """Bind the driver, compile the kernels, attach the context.

        Args:
            device_index: CUDA device ordinal.

        Raises:
            RuntimeError: When the driver/NVRTC/device is unavailable
                or compilation fails.
        """
        self._cuda = _Cuda()
        dev = ctypes.c_int()
        self._cuda.err(self._cuda.cuda.cuInit(0), "cuInit")
        self._cuda.err(
            self._cuda.cuda.cuDeviceGet(ctypes.byref(dev), device_index),
            "cuDeviceGet",
        )
        ctx = ctypes.c_void_p()
        self._cuda.err(
            self._cuda.cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev),
            "cuDevicePrimaryCtxRetain",
        )
        self._cuda.err(self._cuda.cuda.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
        ptx = nvrtc_compile(
            self._cuda, _KERNELS_FILE.read_text(), "simtssd_hetgpu_kernels"
        )
        module = ctypes.c_void_p()
        self._cuda.err(
            self._cuda.cuda.cuModuleLoadData(ctypes.byref(module), ptx),
            "cuModuleLoadData",
        )
        self._module = module
        self._functions: dict[str, ctypes.c_void_p] = {}

    def available(self) -> bool:
        """Whether the executor is loaded and usable.

        Returns:
            ``True`` (construction failure raises instead).
        """
        return True

    def _function(self, name: str) -> ctypes.c_void_p:
        """Fetch (and cache) a kernel function handle.

        Args:
            name: The ``extern "C" __global__`` kernel name.

        Returns:
            The CUfunction handle.
        """
        if name not in self._functions:
            fn = ctypes.c_void_p()
            self._cuda.err(
                self._cuda.cuda.cuModuleGetFunction(
                    ctypes.byref(fn), self._module, name.encode()
                ),
                f"cuModuleGetFunction({name})",
            )
            self._functions[name] = fn
        return self._functions[name]

    def _launch(self, name: str, grid: int, args: list) -> None:
        """Launch one kernel on torch's current CUDA stream.

        Args:
            name: Kernel name.
            grid: Number of blocks (block size fixed at ``_BLOCK``).
            args: Scalar / pointer arguments (ctypes-convertible).
        """
        values: list[ctypes._CData] = []
        for arg in args:
            if isinstance(arg, torch.Tensor):
                values.append(ctypes.c_void_p(arg.data_ptr()))
            elif isinstance(arg, bool):
                values.append(ctypes.c_int(arg))
            elif isinstance(arg, float):
                values.append(ctypes.c_float(arg))
            else:
                values.append(ctypes.c_int(arg))
        params = (ctypes.c_void_p * len(values))(
            *[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in values]
        )
        stream = torch.cuda.current_stream().cuda_stream
        self._cuda.err(
            self._cuda.cuda.cuLaunchKernel(
                self._function(name),
                grid,
                1,
                1,
                _BLOCK,
                1,
                1,
                0,
                ctypes.c_void_p(stream),
                params,
                None,
            ),
            f"cuLaunchKernel({name})",
        )

    @staticmethod
    def _grid(total: int) -> int:
        """Block count covering ``total`` threads.

        Args:
            total: Work items.

        Returns:
            Grid size (at least 1).
        """
        return max(1, -(-total // _BLOCK))

    def filter_merge(
        self,
        pre: torch.Tensor,
        app: torch.Tensor,
        positions: torch.Tensor,
        n_ctx: int,
        n_q: int,
    ) -> torch.Tensor:
        """Stream-filter merge of precomputed and appended KV.

        Args:
            pre: CUDA fp32 ``[heads, n_ctx, d]``.
            app: CUDA fp32 ``[heads, n_hkvd + n_q, d]``.
            positions: CUDA int64 ``[n_hkvd]``.
            n_ctx: Precomputed token count.
            n_q: Appended query rows.

        Returns:
            CUDA fp32 ``[heads, n_ctx + n_q, d]`` merged KV.
        """
        heads, _, d = pre.shape
        out = torch.empty(
            (heads, n_ctx + n_q, d), dtype=torch.float32, device=pre.device
        )
        total = (n_ctx + n_q) * heads * d
        self._launch(
            "simtssd_filter_merge",
            self._grid(total),
            [pre, app, positions, out, n_ctx, positions.numel(), n_q, heads, d],
        )
        return out

    def matmul(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        trans_b: bool,
        scale: float,
    ) -> torch.Tensor:
        """Head-batched matmul with optional B transpose and scale.

        Args:
            a: CUDA fp32 ``[heads, m, k]``.
            b: CUDA fp32 ``[heads, n, k]`` (``trans_b``) or
                ``[heads, k, n]``.
            trans_b: Multiply by ``b`` transposed on its last two axes.
            scale: Output scale.

        Returns:
            CUDA fp32 ``[heads, m, n]``.
        """
        heads, m, k = a.shape
        n = b.shape[1] if trans_b else b.shape[2]
        out = torch.empty((heads, m, n), dtype=torch.float32, device=a.device)
        self._launch(
            "simtssd_matmul",
            self._grid(heads * m * n),
            [a, b, out, heads, m, k, n, trans_b, scale],
        )
        return out

    def softmax_masked(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Masked row softmax over the last axis (globally normalized).

        Args:
            x: CUDA fp32 ``[heads, q, n]`` scores.
            mask: CUDA bool ``[q, n]``; broadcast over heads.

        Returns:
            CUDA fp32 ``[heads, q, n]`` probabilities.
        """
        heads, q, n = x.shape
        out = torch.empty_like(x)
        mask_u8 = mask.view(torch.uint8)
        self._launch(
            "simtssd_softmax_masked",
            self._grid(heads * q),
            [x, mask_u8, out, heads, q, n],
        )
        return out


_EXECUTOR_FACTORY: Callable[[], HetGpuExecutor] | None = None
_EXECUTOR: HetGpuExecutor | None = None


def is_gpu_exec_available() -> bool:
    """Whether the hetgpu path can run on this machine.

    Tensors must be movable to CUDA and the driver/NVRTC must load.

    Returns:
        ``True`` when CUDA is usable and the executor constructs.
    """
    global _EXECUTOR
    if not torch.cuda.is_available():
        return False
    if _EXECUTOR is None:
        try:
            _EXECUTOR = HetGpuExecutor()
        except RuntimeError as e:
            logger.warning("hetgpu executor unavailable: %s", e)
            return False
    return True


def get_executor() -> HetGpuExecutor:
    """Return the process-wide hetgpu executor.

    Returns:
        The lazily constructed singleton.

    Raises:
        RuntimeError: When GPU execution is unavailable.
    """
    global _EXECUTOR
    if _EXECUTOR is None:
        _EXECUTOR = HetGpuExecutor()
    return _EXECUTOR
