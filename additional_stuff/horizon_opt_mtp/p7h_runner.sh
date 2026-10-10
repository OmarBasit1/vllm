#!/usr/bin/env bash
# Phase 7H runner: serial run_cell cells, one vLLM server at a time, unattended.
#
#   setsid nohup bash p7h_runner.sh OUT CELLS_FILE > OUT/runner.out 2>&1 < /dev/null &
#
# CELLS_FILE: one cell per line, "<name> <run_cell args...>" (# = comment). Every cell gets
# --run-type L --phase6 fast --target-graphs --gpu $GPU before its args (which may override
# them) and --save-text --out OUT/<name> after.
# Fault handling as agents/paper_mlsys/compare_fresh50/grid_runner.sh: a cell is done when
# cell.json has 0 request and 0 warm-up errors (done cells are skipped, so re-running is
# safe); a failed cell is renamed <name>.failed.<n>, logged in failures.tsv, retried once
# after the pass; stall watchdog (no new output for STALL_MIN) and CELL_MAX_H limit kill
# every process group the cell spawned; each cell waits for an idle machine first.
set -u
OUT=${1:?OUT}
CELLS=${2:?CELLS_FILE}
GPU=${GPU:-1}
MAX_PASSES=${MAX_PASSES:-2}
STALL_MIN=20
CELL_MAX_H=4
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python}
mkdir -p "$OUT"
exec 9> "$OUT/.runner.lock"
flock -n 9 || { echo "another runner holds $OUT/.runner.lock"; exit 1; }
[ -f "$OUT/failures.tsv" ] || printf "time\tcell\tpass\treason\tlog_tail\n" > "$OUT/failures.tsv"

ts() { date -u +%FT%TZ; }
log() { echo "$(ts) $*"; }
status() { printf "%s\n" "$(ts) $*" > "$OUT/status.txt"; }

cell_ok() {
  [ -f "$1/cell.json" ] && "$PY" - "$1/cell.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
bad = sum("error" in r for r in d["requests"]) + (d.get("warmup_errors") or 0)
sys.exit(1 if bad or not d["requests"] else 0)
EOF
}

descendants() { local c; for c in $(pgrep -P "$1"); do echo "$c"; descendants "$c"; done; }

kill_groups() {
  local g
  for g in "$@"; do kill -TERM -- "-$g" 2>/dev/null; done
  sleep 60
  for g in "$@"; do kill -KILL -- "-$g" 2>/dev/null; done
}

wait_idle() {
  local n=0 apps avail
  while :; do
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
    avail=$(free -g | awk '/^Mem:/{print $7}')
    [ "$apps" -eq 0 ] && [ "$avail" -ge 150 ] && return
    [ $((n % 10)) -eq 0 ] && log "waiting for an idle machine: gpu_procs=$apps avail_gb=$avail"
    status "waiting for an idle machine (gpu_procs=$apps avail_gb=$avail) before $1"
    n=$((n + 1)); sleep 60
  done
}

fail() {  # name pass reason
  local name=$1 tail_
  tail_=$(tail -c 300 "$OUT/$name.log" 2>/dev/null | tr '\t\n' '  ')
  printf "%s\t%s\t%s\t%s\t%s\n" "$(ts)" "$name" "$2" "$3" "$tail_" >> "$OUT/failures.tsv"
  local k=1; while [ -e "$OUT/$name.failed.$k" ]; do k=$((k + 1)); done
  [ -d "$OUT/$name" ] && mv "$OUT/$name" "$OUT/$name.failed.$k"
  [ -f "$OUT/$name.log" ] && mv "$OUT/$name.log" "$OUT/$name.failed.$k.log"
  log "FAILED $name pass $2: $3 (kept as $name.failed.$k)"
}

run_one() {  # pass name args...
  local pass=$1 name=$2; shift 2
  local out="$OUT/$name"
  cell_ok "$out" && return 0
  if [ -d "$out" ]; then fail "$name" "$pass" "left over from an interrupted or bad run"; fi
  wait_idle "$name"
  log "start $name (pass $pass) load=$(cut -d' ' -f1-3 /proc/loadavg)"
  status "running $name (pass $pass) since $(ts)"
  # defaults first: a cell may override them (e.g. --run-type P --profile-iters N)
  setsid "$PY" "$HERE/run_cell.py" --run-type L --phase6 fast --target-graphs --gpu "$GPU" "$@" \
    --save-text --out "$out" > "$OUT/$name.log" 2>&1 < /dev/null &
  local pid=$! t0 groups reason="" last now d g
  t0=$(date +%s); groups=" $pid "
  while kill -0 "$pid" 2>/dev/null; do
    sleep 30
    for d in $(descendants "$pid"); do
      g=$(ps -o pgid= -p "$d" 2>/dev/null | tr -d ' ')
      [ -n "$g" ] && [[ "$groups" != *" $g "* ]] && groups="$groups$g "
    done
    now=$(date +%s)
    last=$(find "$out" "$OUT/$name.log" -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
    last=${last:-$t0}
    if [ $((now - last)) -gt $((STALL_MIN * 60)) ]; then reason="stalled: no output for ${STALL_MIN} min"; fi
    if [ $((now - t0)) -gt $((CELL_MAX_H * 3600)) ]; then reason="time limit ${CELL_MAX_H} h"; fi
    if [ -n "$reason" ]; then log "killing $name: $reason (groups:$groups)"; kill_groups $groups; break; fi
  done
  wait "$pid" 2>/dev/null; local rc=$?
  local alive=""
  for g in $groups; do pgrep -g "$g" > /dev/null 2>&1 && alive="$alive $g"; done
  [ -n "$alive" ] && { log "cleaning leftover process groups:$alive"; kill_groups $alive; }
  local mins=$(( ($(date +%s) - t0) / 60 ))
  if [ -n "$reason" ]; then fail "$name" "$pass" "$reason"
  elif ! [ -f "$out/cell.json" ]; then fail "$name" "$pass" "rc=$rc, no cell.json"
  elif ! cell_ok "$out"; then fail "$name" "$pass" "rc=$rc, request or warm-up errors in cell.json"
  else log "done  $name rc=$rc ${mins} min load=$(cut -d' ' -f1-3 /proc/loadavg)"
  fi
}

log "runner start: out=$OUT cells=$CELLS gpu=$GPU"
for pass in $(seq 1 "$MAX_PASSES"); do
  while read -r name rest; do
    [ -z "${name:-}" ] && continue
    [ "${name:0:1}" = "#" ] && continue
    # shellcheck disable=SC2086
    run_one "$pass" "$name" $rest
  done < "$CELLS"
done
missing=$(while read -r name rest; do [ -z "${name:-}" ] || [ "${name:0:1}" = "#" ] && continue
  cell_ok "$OUT/$name" || echo "$name"; done < "$CELLS" | tr '\n' ' ')
status "DONE; failed after $MAX_PASSES passes: ${missing:-none}"
log "DONE; failed after $MAX_PASSES passes: ${missing:-none}"
