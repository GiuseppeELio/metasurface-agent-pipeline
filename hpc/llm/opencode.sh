#!/bin/bash
# Local-LLM test (docs/LOCAL_AI.md): start opencode in the terminal, in the repository root, with the LLM served on
# the cluster. Run after ./hpc/bridge.sh llm-start and ./hpc/bridge.sh llm-tunnel. llm-tunnel writes the project
# config ./opencode.json (address and token, from the template hpc/llm/opencode.json); the opencode desktop app
# opened on this folder reads the same file. opencode reads AGENTS.md by itself.
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -s opencode.json ] || { echo "no opencode.json: run ./hpc/bridge.sh llm-tunnel"; exit 1; }
port=$(sed -nE 's#.*"baseURL": "http://127\.0\.0\.1:([0-9]+)/v1".*#\1#p' opencode.json | head -n 1)
curl -fsS -m 5 "http://127.0.0.1:${port:-8080}/health" >/dev/null \
  || { echo "server not reachable on localhost:${port:-8080} (still loading, or tunnel down: ./hpc/bridge.sh llm-tunnel)"; exit 1; }
command -v opencode >/dev/null || { echo "opencode not installed: npm install -g opencode-ai, or the desktop app (opencode.ai)"; exit 1; }
exec opencode "$@"
