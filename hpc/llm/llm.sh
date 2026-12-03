#!/bin/bash
# Local-LLM orchestrator test (docs/LOCAL_AI.md): helper the bridge runs on the cluster login node.
#   fetch      needs internet: llama.cpp sources, converter environment, model weights
#   endpoint   "<node> <port> <jobid>" of the running llama-server (nothing if none)
#   key        token of the running server
#   info       paths, settings and downloaded models
set -euo pipefail
cd "$(dirname "$0")/../.."
# shellcheck disable=SC1091
source hpc/llm/common.sh
llm_home

case "${1:-info}" in
  fetch)
    ms_export_caches                       # pip and Hugging Face caches in WORK, never in HOME
    mkdir -p "$LLM_HOME/models" "$LLM_HOME/hf"
    if [ -n "${ENV_MODULES:-}" ] && command -v module >/dev/null 2>&1; then module load $ENV_MODULES; fi
    unset PYTHONPATH                       # after module load: the Python module puts its own pip on it (Leonardo)
    L="$LLM_HOME/llama.cpp"
    if [ -d "$L/.git" ]; then
      git -C "$L" fetch -q --depth 1 origin "$LLAMA_CPP_REF" && git -C "$L" checkout -q FETCH_HEAD
    else
      git clone -q --depth 1 --branch "$LLAMA_CPP_REF" https://github.com/ggml-org/llama.cpp "$L"
    fi
    echo "[llm] llama.cpp $(git -C "$L" log -1 --format='%h %cs')"
    [ -x "$LLM_HOME/venv/bin/python" ] || python3 -m venv "$LLM_HOME/venv"
    PY="$LLM_HOME/venv/bin/python"
    "$PY" -m pip install -q --upgrade pip
    if [ -f "$L/requirements/requirements-convert_hf_to_gguf.txt" ]; then
      ( cd "$L" && "$PY" -m pip install -q -r requirements/requirements-convert_hf_to_gguf.txt )
    else
      "$PY" -m pip install -q numpy safetensors sentencepiece transformers torch \
        --extra-index-url https://download.pytorch.org/whl/cpu
    fi
    "$PY" -m pip install -q huggingface_hub cmake ninja
    if [ -n "${LLM_GGUF_REPO:-}" ]; then        # ready-made GGUF: no conversion
      : "${LLM_GGUF_FILE:?set LLM_GGUF_FILE together with LLM_GGUF_REPO}"
      REPO_ID="$LLM_GGUF_REPO" PATTERN="${LLM_GGUF_INCLUDE:-$LLM_GGUF_FILE}" DEST="$LLM_HOME/models" "$PY" - <<'PYEOF'
import os
from huggingface_hub import snapshot_download
print(snapshot_download(os.environ["REPO_ID"], local_dir=os.environ["DEST"], allow_patterns=[os.environ["PATTERN"]]))
PYEOF
      GG=$(llm_model_file)
      [ -f "$GG" ] || { echo "[llm] $GG not found after download: check LLM_GGUF_FILE / LLM_GGUF_INCLUDE"; ls -R "$LLM_HOME/models" | head -30; exit 1; }
      echo "[llm] will serve $GG"
    else                                         # original weights, converted and quantized by job_llm_build
      REPO_ID="$LLM_HF_REPO" DEST="$LLM_HOME/hf/$LLM_NAME" "$PY" - <<'PYEOF'
import os
from huggingface_hub import snapshot_download
p = snapshot_download(os.environ["REPO_ID"], local_dir=os.environ["DEST"],
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken"])
print(p)
PYEOF
    fi
    du -sh "$LLM_HOME/hf" "$LLM_HOME/models" 2>/dev/null || true
    echo "OK: fetched. Next: ./hpc/bridge.sh build-llm" ;;

  endpoint)
    [ -s "$LLM_HOME/endpoint" ] || exit 0
    read -r node port jid < "$LLM_HOME/endpoint"
    if [ -n "$(squeue -h -j "$jid" 2>/dev/null)" ]; then echo "$node $port $jid"; fi ;;

  key)
    [ -s "$LLM_HOME/api_key" ] && cat "$LLM_HOME/api_key" ;;

  info)
    echo "home      $LLM_HOME"
    echo "model     $LLM_HF_REPO${LLM_GGUF_REPO:+ (GGUF: $LLM_GGUF_REPO/$LLM_GGUF_FILE)} | server GPUs $LLM_GPUS"
    echo "served    $(llm_model_file)  (alias $LLM_ALIAS, context $LLM_CTX)"
    echo "built     $([ -x "$LLM_HOME/llama.cpp/build/bin/llama-server" ] && echo yes || echo no)"
    ls -lh "$LLM_HOME/models" 2>/dev/null | tail -n +2 ;;

  *) sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
