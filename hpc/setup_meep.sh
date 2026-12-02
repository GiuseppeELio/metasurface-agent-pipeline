#!/bin/bash
# Install MIT Meep (MPI build, conda-forge) in .meep-env using a private micromamba. Needs internet.
# On a cluster .meep-env and .mamba are symlinks into WORK and the package cache is in WORK (hpc/storage.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
# shellcheck disable=SC1091
source hpc/storage.sh
ms_export_caches
PREFIX=$(ms_env_prefix .meep-env)
MAMBA_ROOT=$(ms_env_prefix .mamba)
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) PLAT=linux-64 ;; Linux-aarch64) PLAT=linux-aarch64 ;;
  Darwin-arm64) PLAT=osx-arm64 ;; Darwin-x86_64) PLAT=osx-64 ;; *) echo "unsupported platform"; exit 1 ;;
esac
[ -x bin/micromamba ] || curl -Ls "https://micro.mamba.pm/api/micromamba/$PLAT/latest" | tar -xvj bin/micromamba
export MAMBA_ROOT_PREFIX="$MAMBA_ROOT"
[ -d "$PREFIX" ] && [ -z "$(ls -A "$PREFIX")" ] && rmdir "$PREFIX"   # micromamba wants a new prefix
./bin/micromamba create -y -p "$PREFIX" -c conda-forge python=3.11 "pymeep=*=mpi_mpich_*" numpy scipy h5py pyyaml
"$ROOT/.meep-env/bin/mpirun" -np 2 "$ROOT/.meep-env/bin/python" -c "import meep as mp; print('meep', mp.__version__)"
echo "OK: Meep environment in $PREFIX (.meep-env)"
