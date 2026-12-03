#!/bin/bash
# Install the worked-example runs (examples/si1550_runs) into runs/ on this machine; existing runs are never
# overwritten. Called by hpc/setup_env.sh and by ./hpc/bridge.sh seed (login node on a cluster: no GPU needed).
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source hpc/storage.sh
ms_detect
if [ "$MS_SITE" != local ]; then ms_layout safe >/dev/null 2>&1 || true; fi   # runs/ -> WORK before copying
MODS=$(cat .venv/.modules 2>/dev/null || true)
if [ -n "$MODS" ] && command -v module >/dev/null 2>&1; then module load $MODS >/dev/null 2>&1 || true; fi
unset PYTHONPATH
PY=.venv/bin/python; [ -x "$PY" ] || PY=python3
"$PY" tools/seed_examples.py
