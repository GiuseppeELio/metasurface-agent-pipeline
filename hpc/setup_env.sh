#!/bin/bash
# Create the Python environment (.venv in the repository root) with torch + dependencies.
# On a cluster the environment is built in WORK ($METASURF_WORK/metasurf/venv) and .venv is a symlink to it;
# pip caches go to WORK as well (hpc/storage.sh). Locally nothing changes.
# On a cluster run it on a LOGIN node (compute nodes usually have no internet) via ./hpc/bridge.sh setup.
#   TORCH_INDEX  wheel index matching the GPU driver, e.g. https://download.pytorch.org/whl/cu126
#                (old drivers, CUDA 11.x: .../whl/cu118 with TORCH_SPEC=torch==2.7.1); empty = PyPI default
#   MODULES      environment modules to load first (space separated), e.g. "python/3.11"
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source hpc/storage.sh
ms_export_caches
VENV=$(ms_env_prefix .venv)
if [ -n "${MODULES:-}" ] && command -v module >/dev/null 2>&1; then module purge || true; module load $MODULES; fi
# Some sites (e.g. CINECA Leonardo) put their own pip/packages on PYTHONPATH in the python module;
# they would shadow the venv, so drop it.
unset PYTHONPATH
PY=$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)
echo "using $PY ($($PY --version))"
$PY -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install --upgrade pip
if [ -n "${TORCH_INDEX:-}" ]; then python -m pip install --upgrade "${TORCH_SPEC:-torch}" --index-url "$TORCH_INDEX"
else python -m pip install --upgrade "${TORCH_SPEC:-torch}"; fi
python -m pip install "numpy<2.3" scipy matplotlib pyyaml   # pyyaml: refractiveindex.info database files
python -m pip install --no-deps torcwa          # RCWA solver (LGPL); --no-deps keeps the torch build chosen above
echo "${MODULES:-}" > "$VENV/.modules"
python -c "import torch, torcwa; print('torch', torch.__version__, '| cuda build', torch.version.cuda, '| cuda available', torch.cuda.is_available())"
echo "OK: environment in $VENV"
bash hpc/seed_examples.sh || echo "[seed] could not install the worked examples (run ./hpc/bridge.sh seed)"
