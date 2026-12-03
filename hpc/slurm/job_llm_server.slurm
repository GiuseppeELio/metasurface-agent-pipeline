#!/bin/bash
# Local-LLM test (docs/LOCAL_AI.md): serve the model with llama-server (OpenAI-compatible API, tool calls through
# the model's chat template) for one agent session. Writes "<node> <port> <jobid>" to $LLM_HOME/endpoint and a
# fresh token to $LLM_HOME/api_key (mode 600, read from a file so it never shows in ps).
# ./hpc/bridge.sh llm-tunnel forwards the port to the user's machine. Resources from the bridge (time LLM_TIME).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
# shellcheck disable=SC1091
source hpc/llm/common.sh
llm_home
llm_modules
GG=$(llm_model_file)
SRV="$LLM_HOME/llama.cpp/build/bin/llama-server"
[ -f "$GG" ] && [ -x "$SRV" ] || { echo "[llm] $GG or llama-server missing: run ./hpc/bridge.sh build-llm"; exit 1; }
PORT=$(( 20000 + ${SLURM_JOB_ID:-0} % 20000 ))
umask 077
od -An -N24 -tx1 /dev/urandom | tr -d ' \n' > "$LLM_HOME/api_key"
trap 'rm -f "$LLM_HOME/endpoint"' EXIT
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
echo "$(hostname -s) $PORT ${SLURM_JOB_ID:-0}" > "$LLM_HOME/endpoint"
echo "[llm] serving $GG as '$LLM_ALIAS' on $(hostname -s):$PORT, context $LLM_CTX, GPUs ${CUDA_VISIBLE_DEVICES:-?}"
# shellcheck disable=SC2086
"$SRV" -m "$GG" --alias "$LLM_ALIAS" --host 0.0.0.0 --port "$PORT" --api-key-file "$LLM_HOME/api_key" \
  -c "$LLM_CTX" -ngl 999 --jinja --parallel 1 -t "${SLURM_CPUS_PER_TASK:-8}" --metrics ${LLM_SERVER_ARGS:-}
