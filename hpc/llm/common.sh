#!/bin/bash
# Shared settings for the local-LLM orchestrator test (docs/LOCAL_AI.md). Sourced by hpc/llm/llm.sh and by
# hpc/slurm/job_llm_*.slurm. Everything lives in WORK, under $METASURF_LLM_HOME (default <metasurf WORK>/llm):
#   llama.cpp/            sources, and build/bin/ after job_llm_build
#   venv/                 HF -> GGUF converter, Hugging Face client, cmake and ninja
#   hf/<model>/           original weights (safetensors)
#   models/<model>-<QUANT>.gguf
#   endpoint, api_key     "<node> <port> <jobid>" of the running server, and its token (mode 600)
# Settings come from hpc/site.env through the bridge; see hpc/site.env.example ("local LLM").
LLM_HF_REPO="${LLM_HF_REPO:-Qwen/Qwen3.5-9B}"
LLM_QUANTS="${LLM_QUANTS:-Q8_0}"              # quantizations made by job_llm_build (space separated)
LLM_QUANT="${LLM_QUANT:-${LLM_QUANTS%% *}}"   # the one served by job_llm_server
LLM_CTX="${LLM_CTX:-65536}"
LLM_NAME="${LLM_HF_REPO##*/}"
if [ -n "${LLM_GGUF_REPO:-}" ]; then LLM_NAME="${LLM_GGUF_REPO##*/}"; LLM_NAME="${LLM_NAME%-GGUF}"; LLM_NAME="${LLM_NAME%-gguf}"; fi
LLM_ALIAS="${LLM_ALIAS:-$(printf '%s' "$LLM_NAME" | tr 'A-Z' 'a-z')}"
LLM_BUILD_MODULES="${LLM_BUILD_MODULES:-gcc cuda}"
LLM_GPUS="${LLM_GPUS:-1}"                    # GPUs of the server job (large MoE models: 2-4 on one node)
# Ready-made GGUF (no conversion): LLM_GGUF_REPO + LLM_GGUF_FILE (file to serve, relative to models/; for a split
# model the first shard, e.g. Q4_K_M/model-Q4_K_M-00001-of-00003.gguf) + optional LLM_GGUF_INCLUDE (glob of all
# the files to download, e.g. "Q4_K_M/*"; default: LLM_GGUF_FILE only)
LLAMA_CPP_REF="${LLAMA_CPP_REF:-master}"

llm_home() {
  # shellcheck disable=SC1091
  source "$(dirname "${BASH_SOURCE[0]}")/../storage.sh"
  ms_detect
  LLM_HOME="${METASURF_LLM_HOME:-$MS_DATA/llm}"
  # On a cluster the model (tens of GB) must go to WORK: refuse to fall back to the repository in HOME
  if [ -z "${METASURF_LLM_HOME:-}" ] && [ "$MS_SITE" = local ] && command -v sbatch >/dev/null 2>&1; then
    echo "[llm] WORK not detected (no \$WORK / METASURF_WORK): refusing to install in HOME." >&2
    echo "[llm] Run through the bridge (login shell), or set METASURF_WORK or METASURF_LLM_HOME in hpc/site.env." >&2
    exit 1
  fi
  ms_root_ok || exit 1
}

llm_model_file() {   # the GGUF to serve; LLM_GGUF_FILE may be a folder of shards: serve its first shard
  if [ -n "${LLM_GGUF_FILE:-}" ]; then
    local f="$LLM_HOME/models/${LLM_GGUF_FILE%/}" first=""
    if [ -d "$f" ]; then
      first=$(ls "$f"/*-00001-of-*.gguf 2>/dev/null | head -n 1)
      [ -n "$first" ] || first=$(ls "$f"/*.gguf 2>/dev/null | sort | head -n 1)
      f="${first:-$f/MISSING.gguf}"
    fi
    echo "$f"
  else echo "$LLM_HOME/models/$LLM_NAME-$LLM_QUANT.gguf"; fi
}

llm_modules() {   # $@ = extra modules (e.g. the Python module) loaded with LLM_BUILD_MODULES
  command -v module >/dev/null 2>&1 || return 0
  module purge >/dev/null 2>&1 || true
  local m
  for m in "$@" $LLM_BUILD_MODULES; do
    [ -n "$m" ] || continue
    if ! module load "$m" >/dev/null 2>&1; then
      echo "[llm] cannot load module '$m'. Available:"; module avail "${m%%/*}" 2>&1 | tail -n 20
      echo "[llm] set LLM_BUILD_MODULES in hpc/site.env (e.g. LLM_BUILD_MODULES=\"gcc/12.2.0 cuda/12.2\")"
      return 1
    fi
  done
}
