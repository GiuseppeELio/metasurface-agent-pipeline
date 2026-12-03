#!/bin/bash
# Local-LLM test (docs/LOCAL_AI.md): build llama.cpp with CUDA for this GPU, convert the Hugging Face weights to
# GGUF, quantize (LLM_QUANTS) and benchmark. No internet needed: hpc/llm/llm.sh fetch ran on the login node.
# Resources come from the bridge (GPU_SBATCH, time LLM_BUILD_TIME).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
# shellcheck disable=SC1091
source hpc/llm/common.sh
llm_home
ms_export_caches
export HF_HUB_OFFLINE=1
llm_modules ${ENV_MODULES:-}
unset PYTHONPATH
L="$LLM_HOME/llama.cpp"; B="$L/build"; PY="$LLM_HOME/venv/bin/python"; M="$LLM_HOME/models"
[ -d "$L" ] && [ -x "$PY" ] || { echo "[llm] llama.cpp or venv missing: run ./hpc/bridge.sh setup-llm"; exit 1; }
export PATH="$LLM_HOME/venv/bin:$PATH"   # cmake and ninja from pip
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
nvcc --version | tail -n 2
ARCH="${LLM_CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '. ')}"
ARCH="${ARCH:-80}"
echo "[llm] CUDA architecture $ARCH"

t0=$(date +%s)
cmake -S "$L" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build "$B" -j "${SLURM_CPUS_PER_TASK:-8}" --target llama-server llama-quantize llama-bench
echo "[llm] build $(( $(date +%s) - t0 )) s"

if [ -n "${LLM_GGUF_FILE:-}" ]; then
  GG=$(llm_model_file)
  [ -f "$GG" ] || { echo "[llm] $GG missing: run ./hpc/bridge.sh setup-llm"; exit 1; }
else
  HF="$LLM_HOME/hf/$LLM_NAME"
  [ -f "$HF/config.json" ] || { echo "[llm] weights missing in $HF: run ./hpc/bridge.sh setup-llm"; exit 1; }
  BF="$M/$LLM_NAME-BF16.gguf"
  t0=$(date +%s)
  [ -f "$BF" ] || "$PY" "$L/convert_hf_to_gguf.py" "$HF" --outtype bf16 --outfile "$BF"
  echo "[llm] convert $(( $(date +%s) - t0 )) s"
  for q in $LLM_QUANTS; do
    case "$q" in BF16|bf16) continue ;; esac
    out="$M/$LLM_NAME-$q.gguf"
    [ -f "$out" ] || "$B/bin/llama-quantize" "$BF" "$out" "$q" "${SLURM_CPUS_PER_TASK:-8}"
  done
  GG=$(llm_model_file)
fi
ls -lh "$M"
# prompt processing at agent-like prompt sizes, and generation speed (one GPU only: skipped for multi-GPU models)
if [ "${LLM_GPUS:-1}" -le 1 ]; then "$B/bin/llama-bench" -m "$GG" -ngl 99 -p 8192 -n 256 -r 2 || true
else echo "[llm] LLM_GPUS=$LLM_GPUS: benchmark skipped here (the server log reports the speed)"; fi
echo "OK: $GG ready. Next: ./hpc/bridge.sh llm-start"
