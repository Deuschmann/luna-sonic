#!/usr/bin/env bash
set -euo pipefail
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
exec env -u LD_LIBRARY_PATH \
  HTTPS_PROXY="${HTTPS_PROXY:-http://127.0.0.1:7897}" \
  HTTP_PROXY="${HTTP_PROXY:-http://127.0.0.1:7897}" \
  MUJOCO_GL=egl \
  "$project_root/../humanoidmimicgen/.venv/bin/python" -m luna_sonic.sim.hmg_drill_api "$@"
