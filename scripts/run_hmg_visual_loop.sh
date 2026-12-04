#!/usr/bin/env bash
set -euo pipefail
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
mkdir -p ../.cache/hmg-benchmark/numba
module=luna_sonic.sim.hmg_visual_loop
if [[ "${1:-}" == --direct-targets ]]; then
  module=luna_sonic.sim.hmg_direct_targets
  shift
fi
exec env -u LD_LIBRARY_PATH \
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
  HTTPS_PROXY="${HTTPS_PROXY:-http://127.0.0.1:7897}" \
  HTTP_PROXY="${HTTP_PROXY:-http://127.0.0.1:7897}" \
  MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2 \
  NUMBA_CACHE_DIR="$project_root/../.cache/hmg-benchmark/numba" \
  "$project_root/../humanoidmimicgen/.venv/bin/python" -B -m "$module" "$@"
