#!/usr/bin/env bash
# Regenerates simtssd_kernels_src.h (the NVRTC-embedded kernel source)
# from the canonical simtssd_hetgpu_kernels.cu. Run from the repo root
# after editing the .cu.
set -euo pipefail
OUT=femu-simtssd/simtssd_kernels_src.h
SRC=lmcache/v1/distributed/l2_adapters/simtssd/hetgpu/simtssd_hetgpu_kernels.cu
{
  echo '/* SPDX-License-Identifier: Apache-2.0'
  echo ' * GENERATED from '"$SRC"' by femu-simtssd/gen_kernels_src.sh; keep in sync. */'
  echo ''
  echo 'static const char g_simtssd_kernels_src[] ='
  python3 - "$SRC" <<'PY'
import sys
for line in open(sys.argv[1]).read().splitlines():
    esc = line.replace("\\", "\\\\").replace('"', '\\"')
    print(f'"{esc}\\n"')
PY
  echo ';'
} > "$OUT"
echo "wrote $OUT"
