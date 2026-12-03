#!/bin/bash
# Execution bridge between the AI agent and the compute resource (local machine or SLURM cluster).
#
# Run from the repository root:
#   ./hpc/bridge.sh help
#   ./hpc/bridge.sh watch          # agent mode: executes requests the agent writes in queue/*.req
#
# Settings live in hpc/site.env (never committed). The agent creates it with the user at first use;
# see AGENTS.md ("First-run onboarding") and hpc/site.env.example.
#
# Modes (EXEC_MODE in site.env):
#   local  : jobs run on this machine (CUDA GPU if available, else CPU)
#   slurm  : jobs are submitted over SSH to a SLURM cluster; code is synced with rsync
#
# Storage on a cluster (hpc/storage.sh): HOME keeps code and configs only; runs/, logs/ and the environments are
# symlinks into WORK; SLURM logs, temporary files and intermediate checkpoints go to scratch, and each job copies
# its finals plus the last 200 log lines to WORK when it ends. Optional overrides in site.env: METASURF_WORK,
# METASURF_SCRATCH, METASURF_INSTANCE, METASURF_HOME_WARN, METASURF_HOME_QUOTA_GB.
#
# Compatible with bash 3.2 (macOS default) and Linux bash.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
ENVF="$HERE/site.env"
[ -f "$ENVF" ] || { echo "Missing hpc/site.env: ask your agent to run the first-run onboarding (see AGENTS.md)."; exit 1; }
# shellcheck disable=SC1090
source "$ENVF"
EXEC_MODE="${EXEC_MODE:-local}"
Q="$REPO/queue"
mkdir -p "$REPO/logs" "$REPO/runs" "$Q/done" "$Q/failed"

# ---------------------------------------------------------------- local helpers
LOCAL_PY="${LOCAL_PYTHON:-python3}"
LOCAL_DEV="${LOCAL_DEVICE:-auto}"
LOCAL_MPI_NP="${LOCAL_MPI_NP:-4}"
local_run() {  # $1=log name, rest=command; returns exit code
  local name="$1"; shift
  ( cd "$REPO" && "$@" ) < /dev/null > "$REPO/logs/$name.out" 2>&1
}

# ---------------------------------------------------------------- slurm helpers
if [ "$EXEC_MODE" = "slurm" ]; then
  : "${SSH_TARGET:?set SSH_TARGET=user@login.host in hpc/site.env}"
  REMOTE_DIR="${REMOTE_DIR:-metasurface-agent-pipeline}"   # relative to the remote $HOME
  CTRL="$HOME/.ssh/cm-bridge-%r@%h:%p"
  mkdir -p "$HOME/.ssh"
  SSH=(ssh -o BatchMode=yes -o ServerAliveInterval=60 -o ControlMaster=auto -o ControlPersist=4h -o ControlPath="$CTRL" "$SSH_TARGET")
  RSYNC_E="ssh -o ControlMaster=auto -o ControlPersist=4h -o ControlPath=$CTRL"
  ACC=""; [ -n "${SLURM_ACCOUNT:-}" ] && ACC="--account=$SLURM_ACCOUNT"
  remote() { "${SSH[@]}" "cd ~/$REMOTE_DIR && $*"; }
  # storage overrides from site.env, passed to every remote storage/sbatch command
  MSENV=""
  for v in METASURF_WORK METASURF_SCRATCH METASURF_INSTANCE METASURF_HOME_WARN METASURF_HOME_QUOTA_GB; do
    eval "x=\${$v:-}"; [ -n "$x" ] && MSENV="$MSENV$v='$x' "
  done
  # local-LLM test settings (docs/LOCAL_AI.md), passed to hpc/llm/llm.sh and the llm jobs
  LLMENV=""
  for v in LLM_HF_REPO LLM_GGUF_REPO LLM_GGUF_FILE LLM_QUANTS LLM_QUANT LLM_CTX LLM_ALIAS LLM_BUILD_MODULES \
           LLM_CUDA_ARCH LLM_SERVER_ARGS LLAMA_CPP_REF METASURF_LLM_HOME ENV_MODULES LLM_GPUS LLM_GGUF_INCLUDE; do
    eval "x=\${$v:-}"; [ -n "$x" ] && LLMENV="$LLMENV$v='$x' "
  done
  # storage.sh in a login shell (site variables such as $WORK and $CINECA_SCRATCH are set there)
  rstorage() { remote "${MSENV}bash -l hpc/storage.sh $*"; }
  # sbatch with the SLURM log in $METASURF_SCRATCH/metasurf/<run_name>/ ($1 run name, $2 sbatch options,
  # $3 log file pattern, rest = job script and its arguments). HOME quota warning on stderr.
  sb() {
    local rn="$1" opts="$2" pat="$3"; shift 3
    remote "LOGD=\$(${MSENV}bash -l hpc/storage.sh prejob $rn | tail -n 1) && [ -d \"\$LOGD\" ] && ${MSENV}METASURF_RUN_NAME=$rn METASURF_LOG_DIR=\$LOGD sbatch $ACC $opts --output=\$LOGD/$pat --error=\$LOGD/$pat $*"
  }
fi
# run name used for the scratch log folder: basename without extension, safe characters only
runname() { printf '%s' "$(basename "${1:-job}")" | sed 's/\.[^.]*$//' | tr -c 'A-Za-z0-9_.-' '_'; }

usage() { sed -n '/^# Commands:/,/^# end/p' "$0" | sed 's/^# \{0,1\}//'; }
# Commands:
#   login                      run SSH_LOGIN_CMD (e.g. a 2FA certificate helper); slurm only
#   push | pull                sync code to / results from the cluster; slurm only
#   setup | setup-meep         create the Python env (torch + deps) / the Meep env on the target
#   seed                       install the worked-example runs (examples/si1550_runs) in runs/ of the target (also done by setup)
#   storage [paths|layout|doctor|migrate [--apply]]   HOME/WORK/SCRATCH layout on the target (hpc/storage.sh)
#   doctor                     = storage doctor: tiers, HOME quota, symlinks into scratch, runs/ and envs in WORK
#   check                      short GPU sanity job (CUDA visible? eig benchmark)
#   submit <config> [args]     one optimization (run_topopt.py)
#   array <list.txt>           one task per line (run_topopt.py args, or a line starting with <script>.py)
#   meep <list.txt>            Meep FDTD validations, one meep_validate.py call per line (CPU)
#   status | log <id> | cancel <id> | usage [YYYY-MM-DD]
#   setup-llm | build-llm      local-LLM test (docs/LOCAL_AI.md): fetch on the login node / build + quantize job
#   llm-start | llm-tunnel | llm-stop   serve the LLM (LLM_GPUS GPUs) / forward it to localhost / stop both
#   (the llm-* commands are typed by the user; the watcher does not accept them from queue/*.req)
#   watch                      agent mode: execute queue/*.req, report state in queue/.watcher_state
# end

cmd="${1:-help}"; shift || true
case "$cmd" in
  help|-h|--help) usage ;;

  login)
    [ -n "${SSH_LOGIN_CMD:-}" ] && eval "$SSH_LOGIN_CMD" || echo "No SSH_LOGIN_CMD configured (nothing to do)." ;;

  push)
    [ "$EXEC_MODE" = "slurm" ] || { echo "push: local mode, nothing to do"; exit 0; }
    "${SSH[@]}" "mkdir -p ~/$REMOTE_DIR"
    # Excludes without trailing slash also protect the remote symlinks into WORK from --delete;
    # -K (--keep-dirlinks) writes through remote symlinked folders (e.g. the materials database in WORK).
    rsync -azK --delete -e "$RSYNC_E" --exclude '.git' --exclude '.DS_Store' --exclude '/runs' --exclude '/logs' \
      --exclude '/queue' --exclude '/journal' --exclude '/opencode.json' --include 'hpc/site.env.example' --exclude 'hpc/site.env*' --exclude 'hpc/storage.env' \
      --exclude '.venv' --exclude '.meep-env' --exclude '.mamba' --exclude '*.migrating.*' \
      "$REPO/" "$SSH_TARGET:~/$REMOTE_DIR/" ;;

  pull)
    [ "$EXEC_MODE" = "slurm" ] || { echo "pull: local mode, nothing to do"; exit 0; }
    remote "[ -e runs ] && [ -e logs ] || ${MSENV}bash -l hpc/storage.sh layout >/dev/null"   # runs/, logs/ -> WORK
    rsync -az -e "$RSYNC_E" --exclude 'checkpoint.pt' "$SSH_TARGET:~/$REMOTE_DIR/runs/" "$REPO/runs/"
    rsync -az -e "$RSYNC_E" "$SSH_TARGET:~/$REMOTE_DIR/logs/" "$REPO/logs/" ;;

  setup)
    if [ "$EXEC_MODE" = "slurm" ]; then
      remote "${MSENV}MODULES='${ENV_MODULES:-}' TORCH_INDEX='${TORCH_INDEX:-}' TORCH_SPEC='${TORCH_SPEC:-torch}' bash -l hpc/setup_env.sh"
    else
      ( cd "$REPO" && TORCH_INDEX="${TORCH_INDEX:-}" TORCH_SPEC="${TORCH_SPEC:-torch}" bash hpc/setup_env.sh )
    fi ;;

  setup-meep)
    if [ "$EXEC_MODE" = "slurm" ]; then remote "${MSENV}bash -l hpc/setup_meep.sh"
    else ( cd "$REPO" && bash hpc/setup_meep.sh ); fi ;;

  seed)
    if [ "$EXEC_MODE" = "slurm" ]; then "$0" push >/dev/null || { echo "push failed"; exit 1; }; remote "${MSENV}bash -l hpc/seed_examples.sh"
    else ( cd "$REPO" && bash hpc/seed_examples.sh ); fi ;;

  storage|doctor)
    [ "$cmd" = doctor ] && set -- doctor
    if [ "$EXEC_MODE" = "slurm" ]; then rstorage "$@"; else bash "$HERE/storage.sh" "$@"; fi ;;

  check)
    if [ "$EXEC_MODE" = "slurm" ]; then
      sb gpucheck "${GPU_SBATCH:-} ${GPU_SHORT_SBATCH:---time=00:30:00} --job-name=gpucheck" '%x_%j.out' hpc/slurm/job_gpu.slurm --check-only
    else
      local_run gpucheck "$REPO/.venv/bin/python" -u hpc/gpu_check.py && echo "Submitted local job gpucheck" || echo "local gpucheck failed (see logs/gpucheck.out)"
    fi ;;

  submit)
    if [ "$EXEC_MODE" = "slurm" ]; then
      sb "$(runname "$1")" "${GPU_SBATCH:-} --job-name=topopt" '%x_%j.out' hpc/slurm/job_gpu.slurm "$*"
    else
      id="local$(date +%s)"
      local_run "topopt_$id" "$REPO/.venv/bin/python" -u run_topopt.py --device "$LOCAL_DEV" --config "$@" \
        && echo "Submitted local job $id COMPLETED" || echo "Submitted local job $id FAILED"
    fi ;;

  array)
    LIST="$1"
    if [ "$EXEC_MODE" = "slurm" ]; then
      n=$(grep -c . "$REPO/$LIST" | tr -d ' ')
      sb "$(runname "$LIST")" "${GPU_SBATCH:-} --job-name=topopt_arr --array=1-$n%${MAX_PARALLEL_GPU:-1}" '%x_%A_%a.out' hpc/slurm/job_array.slurm "$LIST"
    else
      id="local$(date +%s)"; i=0; st=COMPLETED
      while IFS= read -r line || [ -n "$line" ]; do
        [ -z "$line" ] && continue; i=$((i+1)); set -f
        first=${line%% *}
        if [ "${first##*.}" = "py" ]; then local_run "arr_${id}_$i" "$REPO/.venv/bin/python" -u $line || st=FAILED
        else local_run "arr_${id}_$i" "$REPO/.venv/bin/python" -u run_topopt.py --device "$LOCAL_DEV" $line || st=FAILED; fi
        set +f
      done < "$REPO/$LIST"
      echo "Submitted local job $id $st"
    fi ;;

  meep)
    LIST="$1"
    if [ "$EXEC_MODE" = "slurm" ]; then
      sb "meep_$(runname "$LIST")" "${CPU_SBATCH:-} --job-name=meep" '%x_%j.out' hpc/slurm/job_meep.slurm "$LIST"
    else
      id="local$(date +%s)"; st=COMPLETED; i=0
      while IFS= read -r line || [ -n "$line" ]; do
        [ -z "$line" ] && continue; i=$((i+1)); set -f
        case "$line" in *.py\ *|*.py) mline="$line" ;; *) mline="validation/meep_validate.py $line" ;; esac
        local_run "meep_${id}_$i" "$REPO/.meep-env/bin/mpirun" -np "$LOCAL_MPI_NP" "$REPO/.meep-env/bin/python" -u $mline || st=FAILED
        set +f
      done < "$REPO/$LIST"
      echo "Submitted local job $id $st"
    fi ;;

  status) [ "$EXEC_MODE" = "slurm" ] && "${SSH[@]}" "squeue --me -o '%.12i %.14j %.8T %.10M %.10l %R'" || echo "local mode: jobs run synchronously in the watcher" ;;
  log)    if [ "$EXEC_MODE" = "slurm" ]; then rstorage log "$1" "${2:-40}"; else tail -n "${2:-40}" "$REPO"/logs/*"$1"*.out; fi ;;
  cancel) [ "$EXEC_MODE" = "slurm" ] && "${SSH[@]}" "scancel $1" ;;
  usage)  # consumption since a date from sacct: billing units x elapsed hours
    [ "$EXEC_MODE" = "slurm" ] || { echo "local mode: no accounting"; exit 0; }
    since="${1:-$(date +%Y-%m-%d)}"
    "${SSH[@]}" "sacct -X -n -P -S $since -o JobID,JobName,State,ElapsedRaw,AllocCPUS,AllocTRES" | awk -F'|' '
      { b=$5; n=split($6,t,","); for(i=1;i<=n;i++) if (t[i] ~ /^billing=/) { sub("billing=","",t[i]); b=t[i] }
        h=$4/3600; tot+=h*b; printf "%-14s %-14s %-10s %7.2f h x %4s = %8.2f\n", $1, $2, $3, h, b, h*b }
      END { printf "TOTAL (billing x elapsed) since '"$since"': %.1f core-hours\n", tot }' ;;

  setup-llm|build-llm|llm-start|llm-tunnel|llm-stop)   # local-LLM orchestrator test, docs/LOCAL_AI.md
    [ "$EXEC_MODE" = "slurm" ] || { echo "$cmd: slurm mode only (docs/LOCAL_AI.md explains a local llama.cpp)"; exit 1; }
    LLM_LOCAL_PORT="${LLM_LOCAL_PORT:-8080}"
    fwd() { ssh -o ControlPath="$CTRL" -O "$1" -L "$2" "$SSH_TARGET" 2>/dev/null; }
    case "$cmd" in
      setup-llm)
        "$0" push >/dev/null || { echo "push failed"; exit 1; }
        remote "${MSENV}${LLMENV}bash -l hpc/llm/llm.sh fetch" ;;
      build-llm)
        "$0" push >/dev/null || { echo "push failed"; exit 1; }
        MSENV="$MSENV$LLMENV" sb llm_build "${GPU_SBATCH:-} --time=${LLM_BUILD_TIME:-01:30:00} --job-name=llm_build" \
          '%x_%j.out' hpc/slurm/job_llm_build.slurm ;;
      llm-start)
        running=$("${SSH[@]}" "squeue --me -h -n llm_server -o %i" 2>/dev/null || true)
        [ -n "$running" ] && { echo "llm_server already running or queued: job $running"; exit 0; }
        "$0" push >/dev/null || { echo "push failed"; exit 1; }
        g="${LLM_GPUS:-1}"; multi=""
        [ "$g" -gt 1 ] && multi="--gres=gpu:$g --cpus-per-task=$((8 * g)) --mem=$((110 * g))G"
        MSENV="$MSENV$LLMENV" sb llm_server "${GPU_SBATCH:-} $multi --time=${LLM_TIME:-06:00:00} --job-name=llm_server" \
          '%x_%j.out' hpc/slurm/job_llm_server.slurm ;;
      llm-tunnel)   # through the bridge's SSH master connection: no new login or 2FA
        "${SSH[@]}" true || { echo "SSH unavailable: ./hpc/bridge.sh login"; exit 1; }
        ep=$(remote "${MSENV}${LLMENV}bash -l hpc/llm/llm.sh endpoint" 2>/dev/null | tail -n 1)
        [ -n "$ep" ] || { echo "no running llm_server: ./hpc/bridge.sh llm-start, then wait for it in ./hpc/bridge.sh status"; exit 1; }
        set -- $ep
        [ -s "$Q/.llm_tunnel" ] && fwd cancel "$(cat "$Q/.llm_tunnel")"
        spec="$LLM_LOCAL_PORT:$1:$2"
        fwd forward "$spec" || { echo "port forward failed (is localhost:$LLM_LOCAL_PORT in use? set LLM_LOCAL_PORT)"; exit 1; }
        echo "$spec" > "$Q/.llm_tunnel"
        ( umask 077; remote "${MSENV}${LLMENV}bash -l hpc/llm/llm.sh key" 2>/dev/null | tail -n 1 > "$Q/.llm_key" )
        echo "tunnel localhost:$LLM_LOCAL_PORT -> $1:$2 (job $3); token in queue/.llm_key"
        # project config for opencode (terminal or desktop app opened on this folder); git-ignored, not pushed
        name="${LLM_GGUF_REPO:-${LLM_HF_REPO:-Qwen/Qwen3.5-9B}}"; name="${name##*/}"; name="${name%-GGUF}"; name="${name%-gguf}"
        alias="${LLM_ALIAS:-$(printf '%s' "$name" | tr 'A-Z' 'a-z')}"
        ( umask 077; sed -e "s#{env:LLM_LOCAL_PORT}#$LLM_LOCAL_PORT#" -e "s#{env:METASURF_LLM_KEY}#$(cat "$Q/.llm_key")#" \
            -e "s#__LLM_ALIAS__#$alias#g" -e "s#__LLM_NAME__#$name#g" -e "s#__LLM_CTX__#${LLM_CTX:-65536}#g" \
            "$REPO/hpc/llm/opencode.json" > "$REPO/opencode.json" )
        echo "opencode.json written: open this folder in the opencode desktop app, or run hpc/llm/opencode.sh"
        for i in 1 2 3 4 5 6 7 8 9 10 11 12; do
          h=$(curl -s -m 5 "http://127.0.0.1:$LLM_LOCAL_PORT/health" || true)
          case "$h" in *ok*) echo "server ready. Start the agent: desktop app on this folder, or hpc/llm/opencode.sh"; exit 0 ;; esac
          echo "waiting for the model to load... ${h:-no answer}"; sleep 10
        done
        echo "server not ready yet: see ./hpc/bridge.sh log $3, then re-run llm-tunnel" ;;
      llm-stop)
        [ -s "$Q/.llm_tunnel" ] && fwd cancel "$(cat "$Q/.llm_tunnel")"
        rm -f "$Q/.llm_tunnel" "$Q/.llm_key" "$REPO/opencode.json"
        "${SSH[@]}" "scancel -u \$USER -n llm_server" && echo "llm_server stopped, tunnel closed" ;;
    esac ;;

  watch)
    # Agent mode. A request is a file queue/<name>.req containing ONE line with an allowed subcommand, e.g.
    #   submit configs/metagrating_si1550_robust.json --iters 300
    # The watcher validates it, (slurm) pushes code and submits, follows the job, pulls results, then moves
    # the request to queue/done/ (with .state) or queue/failed/ (with .err). Heartbeat: queue/.heartbeat
    echo "[watch] mode=$EXEC_MODE queue=$Q (Ctrl-C to stop)"
    while true; do
      date '+%Y-%m-%d %H:%M:%S' > "$Q/.heartbeat"
      if [ "$EXEC_MODE" = "slurm" ]; then
        if ! "${SSH[@]}" true 2>/dev/null; then
          echo "ssh_down $(date '+%H:%M')" > "$Q/.watcher_state"
          echo "[watch] $(date '+%H:%M') SSH unavailable (expired certificate/key?) -> ./hpc/bridge.sh login"; sleep 60; continue
        fi
        "${SSH[@]}" "squeue --me -o '%.12i %.14j %.8T %.10M %.10l %R'" > "$Q/.squeue" 2>&1 || true
      fi
      for req in "$Q"/*.req; do
        [ -e "$req" ] || continue
        [ -e "$req.jobid" ] && continue
        line=$(head -n 1 "$req" | tr -d '\r')
        sub=${line%% *}
        case "$sub" in submit|array|meep|check|doctor) ;; *) echo "subcommand not allowed: $sub" > "$req.err"; mv "$req" "$req.err" "$Q/failed/"; continue ;; esac
        case "$line" in *[\;\|\&\$\`\>\<]*) echo "forbidden characters" > "$req.err"; mv "$req" "$req.err" "$Q/failed/"; continue ;; esac
        # requests that cannot work are rejected here, with the reason in queue/failed/<name>.req.err
        msg=""; arg1=$(echo "$line" | awk '{print $2}')
        case "$sub" in
          submit) case "$arg1" in
                    *.json) [ -f "$REPO/$arg1" ] || msg="config $arg1 not found" ;;
                    *) msg="submit needs a JSON config as first argument (submit configs/<file>.json ...). To run a script: python3 tools/queue_job.py --name <name> <script.py> <arguments>" ;;
                  esac ;;
          array|meep) [ -f "$REPO/$arg1" ] || msg="list $arg1 not found" ;;
        esac
        if [ -n "$msg" ]; then
          echo "$msg" > "$req.err"; mv "$req" "$req.err" "$Q/failed/"; echo "[watch] rejected $(basename "$req"): $msg"; continue
        fi
        echo "[watch] $(date '+%H:%M') new request $(basename "$req"): $line"
        echo "running $(basename "$req")" > "$Q/.watcher_state"
        if [ "$sub" = doctor ]; then   # read-only storage check: report in queue/done/<name>.req.state
          "$0" doctor > "$req.state" 2>&1 || true; mv "$req" "$req.state" "$Q/done/"
          echo "[watch] $(date '+%H:%M') storage doctor done"; continue
        fi
        [ "$EXEC_MODE" = "slurm" ] && { "$0" push >/dev/null 2>&1 || { echo "[watch] push failed"; continue; }; }
        set -f; outp=$("$0" $line 2>&1) || true; set +f
        if echo "$outp" | grep -q '\[storage\]'; then   # e.g. HOME above 80%: keep it visible for the agent
          echo "$outp" | grep '\[storage\]' | tee "$Q/.storage_warning"
        else rm -f "$Q/.storage_warning"; fi
        jid=$(echo "$outp" | sed -nE 's/.*Submitted (batch|local) job ([0-9a-z]+).*/\2/p' | head -n 1)
        if [ -z "$jid" ]; then
          echo "$outp" > "$req.err"; mv "$req" "$req.err" "$Q/failed/"; echo "[watch] submission failed"; continue
        fi
        echo "$jid" > "$req.jobid"; echo "[watch] job $jid"
        if [ "$EXEC_MODE" = "local" ]; then   # local jobs are synchronous: already finished
          echo "$outp" > "$req.state"; mv "$req" "$req.jobid" "$req.state" "$Q/done/"
          echo "[watch] $(date '+%H:%M') local job $jid finished"
        fi
      done
      if [ "$EXEC_MODE" = "slurm" ]; then
        for jf in "$Q"/*.req.jobid; do
          [ -e "$jf" ] || continue
          jid=$(cat "$jf"); req=${jf%.jobid}
          if [ -z "$("${SSH[@]}" "squeue -h -j $jid" 2>/dev/null)" ]; then
            "$0" pull >/dev/null 2>&1 || true
            "${SSH[@]}" "sacct -X -n -j $jid -o JobID,State,Elapsed,ExitCode" > "$req.state" 2>&1 || true
            rl=$(head -n 1 "$req" | tr -d '\r'); ra=$(echo "$rl" | awk '{print $2}')
            case "$rl" in submit*|array*) rn=$(runname "$ra") ;; meep*) rn="meep_$(runname "$ra")" ;; *) rn=gpucheck ;; esac
            echo "log: logs/$rn/ (last lines of each task; the final line names the full log on the cluster)" >> "$req.state"
            mv "$req" "$jf" "$req.state" "$Q/done/"
            echo "[watch] $(date '+%H:%M') job $jid finished, results pulled"
          fi
        done
      fi
      echo "ok $(date '+%H:%M')" > "$Q/.watcher_state"
      sleep "${WATCH_INTERVAL:-60}"
    done ;;

  *) usage; exit 1 ;;
esac
