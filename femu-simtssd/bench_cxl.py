# SPDX-License-Identifier: Apache-2.0
"""Measure resident 16-token KV pages through a real FEMU SLM/CP guest.

Requires FEMU_QEMU, KERNEL and SIMTSSD_CUDA_LIBRARY, like test_cxl_csd.sh.
Results include raw nanosecond samples, per-stage latency and binary hashes.
This measures functional emulation, not physical CXL bandwidth or LLM tokens/s.
"""

# Standard
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys


def digest(path: Path) -> str:
    """Return the SHA-256 of a binary at path; propagate file access errors."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def latency(samples: list[int]) -> dict[str, float]:
    """Summarize nonempty nanosecond samples in microseconds.

    Args:
        samples: Durations of successful, verified requests.

    Returns:
        Mean, median and nearest-rank p95 latency in microseconds.
    """
    ordered = sorted(samples)
    return {
        "mean_us": statistics.mean(samples) / 1000,
        "median_us": statistics.median(samples) / 1000,
        "p95_us": ordered[(95 * len(ordered) + 99) // 100 - 1] / 1000,
    }


def main() -> None:
    """Build isolated fixtures, boot FEMU for each run, and save verified timings.

    Raises:
        subprocess.CalledProcessError: A build, boot or correctness check failed.
        ValueError: The guest did not produce the requested number of samples.
    """
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contexts", type=int, nargs="+", default=[16, 256, 4096])
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--server", type=Path, default=root / "build/gpu_server")
    parser.add_argument(
        "--mrs-bytes",
        type=int,
        default=0,
        help="0: working span; 16777216: original Python device's full capacity",
    )
    parser.add_argument("--output", type=Path, default=root / "build/perf/results.json")
    args = parser.parse_args()
    if (
        min(args.contexts + [args.heads, args.head_dim, args.iterations, args.repeats])
        <= 0
        or not 0 <= args.warmup <= 100000
        or args.iterations > 100000
        or not 0 <= args.mrs_bytes <= 16 * 1024 * 1024
        or args.mrs_bytes % 4
    ):
        parser.error("invalid geometry, sample counts or MRS size")
    for key in ("FEMU_QEMU", "KERNEL", "SIMTSSD_CUDA_LIBRARY"):
        if key not in os.environ:
            parser.error(f"set {key}")
    subprocess.run(["make", "-C", str(root), "all"], check=True)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    server = args.server.resolve()
    driver = Path(os.environ["SIMTSSD_CUDA_LIBRARY"]).resolve()
    runs: list[dict[str, object]] = []
    report = {
        "scope": "FEMU guest SLM writes + CP Execute + output read; resident KV",
        "excludes": (
            "initial KV upload, MRS/program registration, "
            "Python orchestration, model layers"
        ),
        "host": platform.platform(),
        "server": {"path": str(server), "sha256": digest(server)},
        "driver": {"path": str(driver), "sha256": digest(driver)},
        "qemu": {
            "path": os.environ["FEMU_QEMU"],
            "sha256": digest(Path(os.environ["FEMU_QEMU"])),
        },
        "checkpoint_enabled": os.environ.get("HETGPU_CHECKPOINT_ENABLED", "unset"),
        "runs": runs,
    }
    for ctx in args.contexts:
        build = output.parent / f"ctx-{ctx}"
        build.mkdir(exist_ok=True)
        header = build / "fixture.h"
        subprocess.run(
            [
                sys.executable,
                str(root / "guest/gen_embed.py"),
                "--decode",
                "--heads",
                str(args.heads),
                "--head-dim",
                str(args.head_dim),
                "--context",
                str(ctx),
                "--output",
                str(header),
            ],
            check=True,
        )
        subprocess.run(
            [
                "make",
                "-C",
                str(root),
                f"BUILD={build}",
                f"GUEST_HEADER={header}",
                "guest",
            ],
            check=True,
        )
        for repeat in range(args.repeats):
            log_dir = build / f"run-{repeat}"
            env = dict(
                os.environ,
                GUEST_BINARY=str(build / "guest_test"),
                GPU_SERVER_BINARY=str(server),
                LOG_DIR=str(log_dir),
                BENCH_ITERATIONS=str(args.iterations),
                BENCH_WARMUP=str(args.warmup),
                BENCH_MRS_BYTES=str(args.mrs_bytes),
            )
            subprocess.run(
                ["bash", str(root / "test_cxl_csd.sh")],
                env=env,
                check=True,
                timeout=240,
            )
            lines = (log_dir / "guest.log").read_text().splitlines()
            metadata = [
                json.loads(x.removeprefix("BENCH_META "))
                for x in lines
                if x.startswith("BENCH_META ")
            ]
            samples = [
                json.loads(x.removeprefix("BENCH_SAMPLE "))
                for x in lines
                if x.startswith("BENCH_SAMPLE ")
            ]
            if len(metadata) != 1 or len(samples) != args.iterations:
                raise ValueError(f"incomplete benchmark: {log_dir}")
            total = [sum(row) for row in samples]
            summary = {
                name: latency([row[i] for row in samples])
                for i, name in enumerate(("write", "execute", "read"))
            }
            summary["total"] = latency(total)
            runs.append(
                {
                    **metadata[0],
                    "repeat": repeat,
                    "samples_ns": samples,
                    "sample_columns": ["write", "execute", "read"],
                    "latency": summary,
                    "attention_requests_per_second": 1e9 / statistics.mean(total),
                    "logs": str(log_dir),
                }
            )
            output.write_text(json.dumps(report, indent=2) + "\n")
            print(f"ctx={ctx} run={repeat}: {summary['total']}", flush=True)
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
