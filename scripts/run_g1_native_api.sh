#!/usr/bin/env bash
set -euo pipefail
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
exec env -u LD_LIBRARY_PATH \
  HTTPS_PROXY="${HTTPS_PROXY:-http://127.0.0.1:7897}" \
  HTTP_PROXY="${HTTP_PROXY:-http://127.0.0.1:7897}" \
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
  MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  "$project_root/../MJZ_sonic/bin/python" -m luna_sonic.sim.g1_native_api "$@"
