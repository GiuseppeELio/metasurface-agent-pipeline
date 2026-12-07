#!/bin/bash
# Storage layout of the pipeline on a cluster: HOME / WORK / SCRATCH.
#
#   Tier     Holds                                                        CINECA (G100, Leonardo)   Generic fallback
#   HOME     code, configs, hpc/site.env only                             $HOME                     $HOME
#   WORK     runs, final results, logs (tails), Python/conda envs,        $WORK/$USER               $WORK, $PROJECT, $STORE
#            caches, materials database
#   SCRATCH  SLURM logs, solver temporary files, intermediate checkpoints $CINECA_SCRATCH           $SCRATCH, $TMPDIR
#
# Rules: persistent data never lives in scratch, not even through a symlink (scratch is purged by the site).
# The repository keeps its usual paths (runs/, logs/, .venv, ...): on a cluster they are symlinks into WORK.
# On a local machine nothing changes: WORK and SCRATCH default to the repository itself.
#
# Use from the repository root on the execution target (the bridge runs these for you: ./hpc/bridge.sh storage ...):
#   bash hpc/storage.sh paths               detected tiers and data directories
#   bash hpc/storage.sh layout              create the WORK/SCRATCH folders and the repository symlinks (safe, idempotent)
#   bash hpc/storage.sh doctor              checks: tiers, HOME quota, symlinks from HOME into scratch, layout
#   bash hpc/storage.sh migrate [--apply]   move runs/, logs/, environments and the materials database of this checkout
#                                           to WORK and leave symlinks (rsync, verify, then remove). Dry run without --apply.
#   bash hpc/storage.sh home-usage          percentage of the HOME quota in use and how it was measured
#   bash hpc/storage.sh log <jobid> [n]     last n lines of a job log (scratch first, then the tails kept in WORK)
# Sourced by the SLURM job scripts (ms_job_begin / ms_job_end) and by the setup scripts.
#
# Overrides (environment, or hpc/site.env on the agent side, passed through by bridge.sh):
#   METASURF_WORK, METASURF_SCRATCH   tier roots (e.g. METASURF_WORK=/path/to/project_work/$USER)
#   METASURF_INSTANCE                 sub-folder for a second checkout on the same cluster (e.g. "release")
#   METASURF_HOME_WARN                HOME usage warning threshold in percent (default 80)
#   METASURF_HOME_QUOTA_GB            HOME quota, used with du when no quota tool answers
# `layout` saves the resolved tiers in hpc/storage.env on the target (not tracked, not pushed), so jobs and
# non-login shells see the same paths.
#
# Compatible with bash 3.2.

# repository item : name under the WORK data folder
MS_ITEMS="runs:runs logs:logs .venv:venv .meep-env:meep-env .mamba:mamba
refractiveindex.info-database-main:refractiveindex.info-database-main
materials/refractiveindex.info-database:materials-refractiveindex.info-database"
MS_ALWAYS=" runs logs "          # created by `layout` even when absent

ms_realpath() {
  readlink -f "$1" 2>/dev/null && return 0
  python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$1" 2>/dev/null && return 0
  echo "$1"
}

ms_detect() {
  [ -n "${MS_DETECTED:-}" ] && return 0
  MS_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
  local w="${METASURF_WORK:-}" s="${METASURF_SCRATCH:-}" i="${METASURF_INSTANCE-__unset__}"
  MS_SAVED_SITE=""
  # shellcheck disable=SC1091
  [ -f "$MS_REPO/hpc/storage.env" ] && . "$MS_REPO/hpc/storage.env"
  [ -n "$w" ] && METASURF_WORK=$w
  [ -n "$s" ] && METASURF_SCRATCH=$s
  [ "$i" != "__unset__" ] && METASURF_INSTANCE=$i
  MS_SITE=local
  if [ -n "${METASURF_WORK:-}" ]; then MS_SITE=${MS_SAVED_SITE:-custom}
  elif [ -n "${CINECA_SCRATCH:-}" ] && [ -n "${WORK:-}" ]; then METASURF_WORK="$WORK/${USER:-$(id -un)}"; MS_SITE=cineca
  elif [ -n "${WORK:-}" ]; then METASURF_WORK=$WORK; MS_SITE=hpc
  elif [ -n "${PROJECT:-}" ] && [ -d "${PROJECT:-}" ]; then METASURF_WORK=$PROJECT; MS_SITE=hpc
  elif [ -n "${STORE:-}" ] && [ -d "${STORE:-}" ]; then METASURF_WORK=$STORE; MS_SITE=hpc
  fi
  if [ "$MS_SITE" = local ]; then
    METASURF_WORK=$MS_REPO
    METASURF_SCRATCH=${METASURF_SCRATCH:-$MS_REPO}
    MS_DATA=$MS_REPO; MS_SCR=$MS_REPO/logs; MS_CACHE=""
  else
    if [ -z "${METASURF_SCRATCH:-}" ]; then
      for c in "${CINECA_SCRATCH:-}" "${SCRATCH:-}" "${TMPDIR:-}"; do [ -n "$c" ] && { METASURF_SCRATCH=$c; break; }; done
    fi
    local sub="metasurf${METASURF_INSTANCE:+/$METASURF_INSTANCE}"
    MS_DATA="$METASURF_WORK/$sub"
    MS_SCR="${METASURF_SCRATCH:-$METASURF_WORK/tmp}/$sub"
    MS_CACHE="$METASURF_WORK/metasurf/cache"
  fi
  MS_RUNS=$MS_REPO/runs; MS_LOGS=$MS_REPO/logs
  export METASURF_WORK METASURF_SCRATCH
  MS_DETECTED=1
}

ms_save() {   # remember the resolved tiers on this machine
  [ "$MS_SITE" = local ] && return 0
  cat > "$MS_REPO/hpc/storage.env" <<EOF
# hpc/storage.env -- written by hpc/storage.sh on this machine. Not tracked, not pushed.
METASURF_WORK='$METASURF_WORK'
METASURF_SCRATCH='${METASURF_SCRATCH:-}'
METASURF_INSTANCE='${METASURF_INSTANCE:-}'
MS_SAVED_SITE='$MS_SITE'
EOF
}

ms_root_ok() {   # the site's WORK root must exist: never create a project area (e.g. $WORK of an expired project)
  local root
  case "$MS_SITE" in cineca) root=$(dirname "$METASURF_WORK") ;; hpc) root=$METASURF_WORK ;; *) return 0 ;; esac
  [ -d "$root" ] && return 0
  echo "ERROR  WORK root $root does not exist: check cindata and set METASURF_WORK (e.g. another project area)" >&2
  return 1
}

ms_export_caches() {   # pip, conda, torch and Hugging Face caches go to WORK, never to HOME
  ms_detect
  [ -z "$MS_CACHE" ] && return 0
  mkdir -p "$MS_CACHE"/{pip,conda_pkgs,torch,hf,xdg,matplotlib} 2>/dev/null || true
  export PIP_CACHE_DIR="$MS_CACHE/pip" CONDA_PKGS_DIRS="$MS_CACHE/conda_pkgs" TORCH_HOME="$MS_CACHE/torch" \
         HF_HOME="$MS_CACHE/hf" XDG_CACHE_HOME="$MS_CACHE/xdg" MPLCONFIGDIR="$MS_CACHE/matplotlib"
}

ms_scratch_roots() {
  local r
  for r in "${CINECA_SCRATCH:-}" "${SCRATCH:-}" "${METASURF_SCRATCH:-}"; do
    [ -n "$r" ] && [ "$r" != "${METASURF_WORK:-}" ] && [ "$r" != "${MS_REPO:-}" ] && ms_realpath "$r"
  done
}
ms_in_scratch() {   # $1 = resolved path
  local r
  for r in $(ms_scratch_roots); do case "$1" in "$r"|"$r"/*) return 0 ;; esac; done
  return 1
}

ms_size() { timeout 120 du -sh "$1" 2>/dev/null | cut -f1; }

# One repository item. mode: check (read-only, doctor) | safe (links, never moves data) | plan (dry run) |
# migrate (move + symlink)
# Returns 0 ok, 1 needs migration / failed, 2 symlink into scratch.
ms_item() {
  local item="$1" name="$2" mode="$3"
  local src="$MS_REPO/$item" dst="$MS_DATA/$name" t
  if [ -L "$src" ]; then
    t=$(ms_realpath "$src")
    if ms_in_scratch "$t"; then echo "ERROR  $item -> $t is in scratch (purged): persistent data must be in WORK"; return 2; fi
    if [ ! -e "$src" ]; then   # dangling link: its WORK folder was deleted
      case "$mode" in plan|check) echo "MISSING $item -> $t (target folder does not exist)"; return 1 ;; esac
      mkdir -p "$t" && echo "created $t (target of $item was missing)" || { echo "FAIL   cannot create $t"; return 1; }
    fi
    if [ "$t" = "$(ms_realpath "$dst")" ]; then echo "ok     $item -> $dst"
    else echo "note   $item -> $t (not the default $dst; left as is)"; fi
    return 0
  fi
  if [ -d "$src" ]; then
    if [ -z "$(ls -A "$src" 2>/dev/null)" ] && [ "$mode" != plan ] && [ "$mode" != check ]; then
      rmdir "$src" && mkdir -p "$dst" && ln -s "$dst" "$src" && echo "linked $item -> $dst (was empty)"; return 0
    fi
    case "$mode" in
      safe|check) echo "MOVE   $item is a real folder in the checkout ($(ms_size "$src")): run  bash hpc/storage.sh migrate --apply"; return 1 ;;
      plan) echo "plan   $item ($(ms_size "$src")) -> $dst"; return 0 ;;
    esac
    mkdir -p "$dst" || { echo "FAIL   cannot create $dst"; return 1; }
    [ -n "$(ls -A "$dst" 2>/dev/null)" ] && echo "note   $dst is not empty: merging"
    echo "rsync  $item ($(ms_size "$src")) -> $dst"
    rsync -a "$src"/ "$dst"/ || { echo "FAIL   rsync $item: source kept"; return 1; }
    local left ns nd
    left=$(rsync -a -n --out-format='%n' "$src"/ "$dst"/ | grep -v '^\./$' | head -n 5)
    ns=$(find "$src" | wc -l); nd=$(find "$dst" | wc -l)
    if [ -n "$left" ] || [ "$nd" -lt "$ns" ]; then
      echo "FAIL   verify $item (files $ns -> $nd; differences: ${left:-none}): source kept"; return 1
    fi
    mv "$src" "$src.migrating.$$" && ln -s "$dst" "$src" && rm -rf "$src.migrating.$$" \
      && echo "moved  $item -> $dst ($nd entries verified)" || { echo "FAIL   swap $item: check $src*"; return 1; }
    return 0
  fi
  [ -e "$src" ] && { echo "skip   $item: not a folder"; return 0; }
  if [ "$mode" = check ]; then
    [ -d "$dst" ] && echo "info   $item missing: layout will link it to the existing $dst"
    return 0
  fi
  if [ -d "$dst" ]; then
    mkdir -p "$(dirname "$src")" && ln -s "$dst" "$src" && echo "linked $item -> $dst (existing data in WORK)"
  elif case "$MS_ALWAYS" in *" $item "*) true ;; *) false ;; esac; then
    [ "$mode" = plan ] && { echo "plan   create $dst and link $item"; return 0; }
    mkdir -p "$dst" "$(dirname "$src")" && ln -s "$dst" "$src" && echo "created $item -> $dst"
  fi
  return 0
}

ms_layout() {   # mode: safe | plan | migrate
  ms_detect
  local mode="${1:-safe}" rc=0 r line pair
  [ "$MS_SITE" = local ] && { echo "local layout: runs/ and logs/ stay in the repository (nothing to do)"; return 0; }
  case "$mode" in plan|check) ;; *)
    ms_root_ok || return 2
    mkdir -p "$MS_DATA" "$MS_SCR" || return 1; ms_save ;; esac
  while IFS= read -r line; do
    for pair in $line; do
      ms_item "${pair%%:*}" "${pair#*:}" "$mode"; r=$?; [ $r -gt $rc ] && rc=$r
    done
  done <<EOF
$MS_ITEMS
EOF
  return $rc
}

ms_home_usage() {   # prints "<percent> <method>", or nothing when unknown. --quick skips du.
  local line pct dev mnt
  if command -v cindata >/dev/null 2>&1; then
    line=$(timeout 120 cindata 2>/dev/null | grep -E "$HOME|/home" | head -n 1)
    pct=$(echo "$line" | grep -oE '[0-9]+(\.[0-9]+)?%' | head -n 1 | tr -d %)
    [ -n "$pct" ] && { echo "${pct%.*} cindata"; return 0; }
  fi
  if command -v quota >/dev/null 2>&1; then
    read -r dev mnt <<<"$(df -P "$HOME" 2>/dev/null | awk 'NR==2{print $1, $6}')"
    pct=$(timeout 30 quota -w 2>/dev/null | awk -v d="$dev" -v m="$mnt" '
      ($1==d || $1==m) { b=$2; q=$3; l=$4; gsub(/\*/,"",b); if (q+0==0) q=l; if (q+0>0) { printf "%d", 100*b/q; exit } }')
    [ -n "$pct" ] && { echo "$pct quota"; return 0; }
  fi
  if [ "${1:-}" != "--quick" ] && [ -n "${METASURF_HOME_QUOTA_GB:-}" ]; then
    local kb; kb=$(timeout 300 du -sk "$HOME" 2>/dev/null | cut -f1)
    [ -n "$kb" ] && { echo "$((kb * 100 / (METASURF_HOME_QUOTA_GB * 1048576))) du/METASURF_HOME_QUOTA_GB"; return 0; }
  fi
  return 0
}

ms_home_warn() {   # warning on stderr when HOME is above the threshold
  local u; u=$(ms_home_usage "${1:-}")
  [ -z "$u" ] && return 0
  [ "${u%% *}" -gt "${METASURF_HOME_WARN:-80}" ] 2>/dev/null && \
    echo "[storage] WARNING: HOME is ${u%% *}% full (${u#* }). Move data to WORK: ./hpc/bridge.sh storage doctor" >&2
  return 0
}

ms_doctor() {
  ms_detect
  local err=0 warn=0 u l t r
  echo "== storage doctor ($MS_SITE)"
  echo "repo     $MS_REPO"
  if [ "$MS_SITE" = local ]; then
    echo "local layout: runs/ and logs/ are in the repository. Nothing to check."; return 0
  fi
  echo "WORK     ${METASURF_WORK}  -> data $MS_DATA"
  echo "SCRATCH  ${METASURF_SCRATCH:-<unset>}  -> logs/tmp $MS_SCR"
  [ -n "${FAST:-}" ] && echo "FAST     $FAST (fast project storage: optional for I/O-heavy runs, WORK stays the default)"
  # 1. tiers
  ms_root_ok 2>/dev/null || { ms_root_ok 2>&1; err=1; }
  if [ ! -d "$METASURF_WORK" ]; then echo "info   $METASURF_WORK does not exist yet: layout/migrate will create it"
  elif [ ! -w "$METASURF_WORK" ]; then echo "ERROR  WORK $METASURF_WORK not writable"; err=1; fi
  if [ "$MS_SITE" = cineca ] && command -v cindata >/dev/null 2>&1; then
    case "$(timeout 120 cindata 2>/dev/null)" in *"$(dirname "$METASURF_WORK")"*) ;;
      *) echo "WARN   $(dirname "$METASURF_WORK") is not listed by cindata (expired or not yet active project?): consider METASURF_WORK"; warn=1 ;;
    esac
  fi
  case "$(ms_realpath "$METASURF_WORK")/" in "$(ms_realpath "$HOME")"/*) echo "WARN   WORK is inside HOME: set METASURF_WORK"; warn=1 ;; esac
  ms_in_scratch "$(ms_realpath "$METASURF_WORK")" && { echo "ERROR  WORK is inside scratch: set METASURF_WORK"; err=1; }
  if [ -z "${METASURF_SCRATCH:-}" ]; then echo "WARN   no scratch variable found (CINECA_SCRATCH, SCRATCH, TMPDIR): set METASURF_SCRATCH"; warn=1
  elif [ "${METASURF_SCRATCH}" = "${TMPDIR:-}" ] && [ -z "${CINECA_SCRATCH:-}${SCRATCH:-}" ]; then
    echo "WARN   scratch falls back to TMPDIR ($TMPDIR), which may be node-local: set METASURF_SCRATCH to a shared scratch"; warn=1
  elif [ ! -w "$METASURF_SCRATCH" ]; then echo "ERROR  SCRATCH $METASURF_SCRATCH not writable"; err=1; fi
  # 2. HOME quota
  u=$(ms_home_usage)
  if [ -z "$u" ]; then echo "info   HOME usage unknown (no cindata/quota answer; set METASURF_HOME_QUOTA_GB to use du)"
  elif [ "${u%% *}" -gt "${METASURF_HOME_WARN:-80}" ]; then echo "WARN   HOME ${u%% *}% full (${u#* }), threshold ${METASURF_HOME_WARN:-80}%"; warn=1
  else echo "ok     HOME ${u%% *}% (${u#* })"; fi
  # 3. symlinks from HOME (and this checkout) into scratch
  while IFS= read -r l; do
    [ -z "$l" ] && continue
    t=$(ms_realpath "$l")
    ms_in_scratch "$t" && { echo "ERROR  symlink into scratch: $l -> $t  (data there is purged; move it to WORK and relink)"; err=1; }
  done <<EOF
$(find "$HOME" -maxdepth 2 -type l 2>/dev/null; find "$MS_REPO" -maxdepth 2 -type l 2>/dev/null)
EOF
  # 4. repository layout (read-only)
  ms_layout check; r=$?
  [ $r -eq 2 ] && err=1; [ $r -eq 1 ] && warn=1
  # 5. big caches still in HOME
  for l in .cache .conda .local .mamba .micromamba .nv; do
    [ -d "$HOME/$l" ] && [ ! -L "$HOME/$l" ] && echo "info   ~/$l is in HOME ($(ms_size "$HOME/$l")); the pipeline sends its caches to $MS_CACHE"
  done
  if [ $err -ne 0 ]; then echo "== RESULT: ERRORS"; return 2; fi
  if [ $warn -ne 0 ]; then echo "== RESULT: warnings"; return 1; fi
  echo "== RESULT: ok"; return 0
}

ms_migrate() {
  ms_detect
  [ "$MS_SITE" = local ] && { echo "local layout: nothing to migrate"; return 0; }
  echo "== migrate $MS_REPO -> $MS_DATA"
  if [ "${1:-}" != "--apply" ]; then
    ms_layout plan; echo "== dry run. Apply with: bash hpc/storage.sh migrate --apply"; return 0
  fi
  command -v rsync >/dev/null 2>&1 || { echo "rsync not found: load it (module load rsync) or install it first"; return 1; }
  if command -v squeue >/dev/null 2>&1 && [ -n "$(squeue --me -h 2>/dev/null)" ] && [ "${2:-}" != "--force" ]; then
    echo "You have queued or running jobs (squeue --me). Wait for them, or add --force if none uses this checkout."; return 1
  fi
  ms_layout migrate
}

ms_prejob() {   # $1 = run name. Prints the SLURM log folder (last line); warnings on stderr.
  ms_detect
  local rn="${1:-job}"
  if [ "$MS_SITE" = local ]; then mkdir -p "$MS_REPO/logs"; echo "$MS_REPO/logs"; return 0; fi
  ms_layout safe >/dev/null 2>&1 || ms_layout safe | grep -E '^(MOVE|ERROR)' | sed 's/^/[storage] /' >&2
  ms_home_warn --quick
  mkdir -p "$MS_SCR/$rn" || { echo "[storage] cannot create $MS_SCR/$rn" >&2; return 1; }
  echo "$MS_SCR/$rn"
}

ms_log() {   # $1 = job id, $2 = lines
  ms_detect
  local f
  f=$( { [ -d "$MS_SCR" ] && find "$MS_SCR" -maxdepth 2 -name "*_$1*.out" 2>/dev/null; \
         find -L "$MS_LOGS" -maxdepth 2 -name "*_$1*" 2>/dev/null; } | head -n 1)
  [ -n "$f" ] || { echo "no log found for $1"; return 1; }
  echo "== $f"; tail -n "${2:-40}" "$f"
}

# ---------------------------------------------------------------- inside SLURM jobs
ms_job_begin() {
  ms_detect
  ms_export_caches
  MS_JOB_ID="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"
  MS_RUN_NAME="${METASURF_RUN_NAME:-${SLURM_JOB_NAME:-job}}"
  if [ "$MS_SITE" != local ]; then
    MS_JOB_SCR="$MS_SCR/$MS_RUN_NAME"
    export TMPDIR="$MS_JOB_SCR/tmp_$MS_JOB_ID"                   # solver temporary files
    export METASURF_CKPT_DIR="$MS_JOB_SCR/ckpt_$MS_JOB_ID"       # intermediate checkpoints (run_topopt.py)
    export METASURF_JOB_OUT="$MS_JOB_SCR/out_$MS_JOB_ID"         # files written here are kept: copied to WORK at the end
    mkdir -p "$TMPDIR" "$METASURF_CKPT_DIR" "$METASURF_JOB_OUT"
  fi
  trap 'exit 143' TERM          # walltime / scancel: still run the end-of-job step
  trap ms_job_end EXIT
  echo "[storage] job $MS_JOB_ID run '$MS_RUN_NAME' site=$MS_SITE data=$MS_DATA scratch=$MS_SCR"
}

ms_job_end() {   # copies the finals to WORK, on success and on failure
  local rc=$? d f log dest
  trap - EXIT
  set +e
  if [ "$MS_SITE" != local ]; then
    # latest intermediate checkpoints of runs that did not finish
    for f in "$METASURF_CKPT_DIR"/*/checkpoint.pt; do
      [ -f "$f" ] || continue
      d="$MS_RUNS/$(basename "$(dirname "$f")")"
      if [ -d "$d" ] && { [ ! -f "$d/checkpoint.pt" ] || [ "$f" -nt "$d/checkpoint.pt" ]; }; then
        cp -p "$f" "$d/checkpoint.pt" && echo "[storage] checkpoint -> $d/checkpoint.pt"
      fi
    done
    if [ -n "$(ls -A "$METASURF_JOB_OUT" 2>/dev/null)" ]; then
      mkdir -p "$MS_DATA/results/$MS_RUN_NAME" && rsync -a "$METASURF_JOB_OUT"/ "$MS_DATA/results/$MS_RUN_NAME"/ \
        && echo "[storage] job outputs -> $MS_DATA/results/$MS_RUN_NAME"
    fi
    rm -rf "$TMPDIR"
    # last 200 lines of the SLURM log
    log=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | sed -n 's/^ *StdOut=//p' | head -n 1)
    [ -f "$log" ] || log=$(find "${METASURF_LOG_DIR:-$MS_JOB_SCR}" -maxdepth 1 -name "*_${MS_JOB_ID}.out" 2>/dev/null | head -n 1)
    if [ -f "$log" ]; then
      case "$(ms_realpath "$log")" in "$(ms_realpath "$MS_LOGS")"/*) ;; *)
        dest="$MS_LOGS/$MS_RUN_NAME"; mkdir -p "$dest"
        { tail -n 200 "$log"; echo "[storage] job $MS_JOB_ID ended rc=$rc $(date '+%F %T'); full log: $log"; } \
          > "$dest/$(basename "$log" .out).tail.out" ;;
      esac
    fi
  fi
  echo "[storage] end of job rc=$rc"
  exit $rc
}

# ---------------------------------------------------------------- setup scripts
ms_env_prefix() {   # $1 = .venv | .meep-env | .mamba. Prints the real folder to build the environment in.
  ms_detect
  local item="$1" name
  name=$(echo "$MS_ITEMS" | tr ' ' '\n' | grep "^$item:" | cut -d: -f2)
  if [ "$MS_SITE" = local ]; then echo "$MS_REPO/$item"; return 0; fi
  if [ -d "$MS_REPO/$item" ] && [ ! -L "$MS_REPO/$item" ] && [ -n "$(ls -A "$MS_REPO/$item")" ]; then
    echo "[storage] WARNING: $item is still in HOME; run  bash hpc/storage.sh migrate --apply  to move it to WORK" >&2
    echo "$MS_REPO/$item"; return 0
  fi
  [ -d "$MS_REPO/$item" ] && [ ! -L "$MS_REPO/$item" ] && rmdir "$MS_REPO/$item"
  mkdir -p "$(dirname "$MS_DATA/$name")"
  ln -sfn "$MS_DATA/$name" "$MS_REPO/$item"
  echo "$MS_DATA/$name"
}

# ---------------------------------------------------------------- command line
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  ms_detect
  cmd="${1:-paths}"; shift || true
  case "$cmd" in
    paths)
      echo "site     $MS_SITE"; echo "repo     $MS_REPO"; echo "WORK     $METASURF_WORK"; echo "SCRATCH  ${METASURF_SCRATCH:-}"
      echo "data     $MS_DATA"
      if [ "$MS_SITE" = local ]; then echo "logs     $MS_LOGS"
      else echo "logs     $MS_SCR/<run_name>/ (SLURM), last 200 lines kept in $MS_LOGS/<run_name>/"; fi
      echo "caches   ${MS_CACHE:-default (local)}"
      [ -n "${FAST:-}" ] && echo "FAST     $FAST" ; true ;;
    layout)     ms_layout safe ;;
    doctor)     ms_doctor ;;
    migrate)    ms_migrate "$@" ;;
    home-usage) u=$(ms_home_usage "$@"); echo "${u:-unknown}" ;;
    prejob)     ms_prejob "$@" ;;
    log)        ms_log "$@" ;;
    *) sed -n '/^# Use from/,/^# Sourced/p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
  esac
fi
