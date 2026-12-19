#!/usr/bin/env bash
# MoE-Infinity PLAN Phase 8: 4-system comparison on nebius_1 (V4p, LRU, LRU + drafts, MI-L).
# One cell (one vLLM server) at a time on the machine's GPU. Safe to re-run: done cells are
# skipped. Fault handling as agents/paper_mlsys/compare_fresh50/grid_runner.sh:
#   - a cell is DONE when cell.json exists with 0 request and 0 warm-up errors;
#   - a failed cell (non-zero rc, no cell.json, errors, stall, time limit) is renamed
#     <cell>.failed.<n>, logged in failures.tsv, and retried once after the full pass;
#   - stall watchdog: no file in the cell folder changed for STALL_MIN minutes -> kill;
#     CELL_MAX_H hours per cell; kill = SIGTERM then SIGKILL to every process group the cell
#     spawned (run_cell and the server it starts in its own session);
#   - before each cell: wait until no GPU process and >= 150 GB available host memory.
# Steps: 0. bring-up (validation[0:6], batch 1): MI-L with Algorithm 1 prefill + self-check vs
# V1-lru K=2; stop unless text 6/6 and 0 self-check failures; 1. cells of CELLS_FILE;
# 2. phase8_report.py (summary.json, report.md, bars_30pct.png, bars_sweep_bs1.png).
#
#   source ~/mi_fc/env.sh   # PY, HOPT_ENV_BIN, HOST_ARGS, EXTRA_ARGS, HF_HOME
#   setsid nohup bash phase8_nebius.sh [OUT] [N_REQ] [CELLS_FILE] > OUT/runner.out 2>&1 < /dev/null &
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$HOME/phase8/grid}
NREQ=${2:-50}
CELLS=${3:-$HERE/phase8_cells.txt}
M=${M:-$HOME/phase8/fresh50.jsonl}
PY=${PY:?source ~/mi_fc/env.sh}
HOST_ARGS=${HOST_ARGS:-}
EXTRA_ARGS=${EXTRA_ARGS:-}
MAX_PASSES=2
STALL_MIN=20
CELL_MAX_H=4
RC="$HERE/../horizon_opt_mtp/run_cell.py"
mkdir -p "$OUT"
exec 9> "$OUT/.runner.lock"
flock -n 9 || { echo "another runner holds $OUT/.runner.lock"; exit 1; }
[ -f "$OUT/failures.tsv" ] || printf "time\tcell\tpass\treason\tlog_tail\n" > "$OUT/failures.tsv"

ts() { date -u +%FT%TZ; }
log() { echo "$(ts) $*"; }
status() { printf "%s\n" "$(ts) $*" > "$OUT/status.txt"; }

args() {  # system -> run_cell arm arguments (PLAN Phase 8)
  case $1 in
    lru)       echo "--arm A1-lru --prefill-policy mru" ;;
    lru-draft) echo "--arm V1-lru --k-draft 2 --prefill-policy mru" ;;
    v4p)       echo "--arm V4p --k-draft 6 --verify-k 2 --prefill-policy mru" ;;
    mil)       echo "--arm MI-L --prefill-policy same" ;;
    *)         return 1 ;;
  esac
}

cell_ok() {  # cell.json present with 0 request and 0 warm-up errors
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

fail() {  # dir name pass reason
  local dir=$1 name=$2 tail_
  tail_=$(tail -c 300 "$dir/$name.log" 2>/dev/null | tr '\t\n' '  ')
  printf "%s\t%s\t%s\t%s\t%s\n" "$(ts)" "$name" "$3" "$4" "$tail_" >> "$OUT/failures.tsv"
  local k=1; while [ -e "$dir/$name.failed.$k" ]; do k=$((k + 1)); done
  [ -d "$dir/$name" ] && mv "$dir/$name" "$dir/$name.failed.$k"
  [ -f "$dir/$name.log" ] && mv "$dir/$name.log" "$dir/$name.failed.$k.log"
  log "FAILED $name pass $3: $4 (kept as $name.failed.$k)"
}

run_cell() {  # dir name pass -- run_cell args
  local dir=$1 name=$2 pass=$3; shift 3
  local out="$dir/$name"
  cell_ok "$out" && return 0
  if [ -d "$out" ]; then fail "$dir" "$name" "$pass" "left over from an interrupted or bad run"; fi
  wait_idle "$name"
  log "start $name (pass $pass) load=$(cut -d' ' -f1-3 /proc/loadavg)"
  status "running $name (pass $pass) since $(ts)"
  local ex=()
  [ -n "$EXTRA_ARGS" ] && ex=(--extra-args "$EXTRA_ARGS")
  # shellcheck disable=SC2086
  setsid "$PY" "$RC" "$@" --run-type L --phase6 fast --target-graphs $HOST_ARGS ${ex[@]+"${ex[@]}"} \
    --save-text --out "$out" > "$dir/$name.log" 2>&1 < /dev/null &
  local pid=$! t0 groups reason="" last now d g
  t0=$(date +%s); groups=" $pid "
  while kill -0 "$pid" 2>/dev/null; do
    sleep 30
    for d in $(descendants "$pid"); do
      g=$(ps -o pgid= -p "$d" 2>/dev/null | tr -d ' ')
      [ -n "$g" ] && [[ "$groups" != *" $g "* ]] && groups="$groups$g "
    done
    now=$(date +%s)
    last=$(find "$out" "$dir/$name.log" -type f -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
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
  if [ -n "$reason" ]; then fail "$dir" "$name" "$pass" "$reason"
  elif ! [ -f "$out/cell.json" ]; then fail "$dir" "$name" "$pass" "rc=$rc, no cell.json"
  elif ! cell_ok "$out"; then fail "$dir" "$name" "$pass" "rc=$rc, request or warm-up errors in cell.json"
  else log "done  $name rc=$rc ${mins} min load=$(cut -d' ' -f1-3 /proc/loadavg)"
  fi
}

log "runner start: out=$OUT n_req=$NREQ cells=$CELLS manifest=$M host_args=$HOST_ARGS extra=$EXTRA_ARGS"
[ -f "$M" ] || { log "manifest $M missing"; exit 1; }

# 0. bring-up: MI-L with Algorithm 1 on prompt-including steps (new path) before any grid cell
B="$OUT/bringup"
mkdir -p "$B"
VAL=(--manifest "$HERE/../horizon_opt_mtp/manifests/validation.jsonl" --n-requests 6 --cap 3072 --batch 1)
run_cell "$B" V1-lru-k2-b1 1 --arm V1-lru --k-draft 2 --prefill-policy mru "${VAL[@]}"
run_cell "$B" MI-L-b1 1 --arm MI-L --prefill-policy same "${VAL[@]}" --env VLLM_EC_MI_FC_CHECK=1
"$PY" "$HERE/gate5b_check.py" "$B" --arm MI-L --json "$B/check.json" > /dev/null 2> "$B/check.err"
"$PY" - "$B" <<'EOF' || { status "STOPPED: bring-up failed (see $B)"; log "bring-up FAILED, grid not started"; exit 1; }
import json, sys
from pathlib import Path
b = Path(sys.argv[1])
d = json.loads((b / "check.json").read_text())
t, s = d["text_b1"], d["MI-L-b1"]["mi_fc"]["self_check"]
ev = json.loads((b / "MI-L-b1" / "basic_stats.json").read_text())["evictions_by_bucket"]
c = json.loads((b / "MI-L-b1" / "cell.json").read_text())
same = c["prefill_policy"] == "same" and "--expert-cache-eviction-policy-prefill" not in c["cmd"]
print("bring-up: text", t["identical"], "/", t["requests"], "| self-check", s, "| evictions", ev,
      "| no separate prefill policy", same)
ok = (t["identical"] == t["requests"] and not s.get("fail", 0) and s.get("calls")
      and ev.get("prefill", 0) > 0 and same)
sys.exit(0 if ok else 1)
EOF

# 1. grid
for pass in $(seq 1 $MAX_PASSES); do
  while read -r sys cap bs; do
    [ -z "${sys:-}" ] && continue
    [ "${sys:0:1}" = "#" ] && continue
    spec=$(args "$sys") || { log "unknown system $sys"; continue; }
    # shellcheck disable=SC2086
    run_cell "$OUT" "$sys-c$cap-b$bs" "$pass" $spec --cap "$cap" --batch "$bs" \
      --manifest "$M" --n-requests "$NREQ"
  done < "$CELLS"
done

# 2. report + charts
"$PY" "$HERE/phase8_report.py" "$OUT" > "$OUT/report.md" 2> "$OUT/report.err"
missing=$(while read -r sys cap bs; do [ -z "${sys:-}" ] || [ "${sys:0:1}" = "#" ] && continue
  cell_ok "$OUT/$sys-c$cap-b$bs" || echo "$sys-c$cap-b$bs"; done < "$CELLS" | tr '\n' ' ')
status "GRID_DONE; failed after $MAX_PASSES passes: ${missing:-none}; see report.md, failures.tsv"
log "GRID_DONE; failed after $MAX_PASSES passes: ${missing:-none}"
