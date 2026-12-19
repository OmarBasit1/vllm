#!/usr/bin/env bash
# fair-baselines PLAN Phase 5: timed Qwen3.5 grid on one A40, one server at a time, quiet machine.
# Systems: lru (A1-lru, native, MRU prompt steps), hopt-t32 (H-OPT as in arbd_campaign S26),
# mi-orig, fm-orig (paper arms, own prompt-step policy). 30% cache (3,072 experts), fresh50 (50
# requests), batch 1/2/4. Mirrored order: bs1 forward, bs2 reversed, bs4 forward. Skips cells
# whose cell.json exists; a failed cell is retried once at the end.
#   setsid nohup bash grid_qwen_a40.sh /export3/obasit/fair_baselines/grid_qwen_a40 > <out>/runner.out 2>&1 &
set -u
OUT=${1:?OUT}
CODE=${CODE:-/export2/obasit/ClusterMoE/vllm-MoE-fair}
PY=/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python
M=${M:-/export3/obasit/ClusterMoE/moe_infinity/fresh50.jsonl}
NREQ=${NREQ:-50}
GPU=${GPU:-1}
PORT=${PORT:-8011}
CAP=3072
CELL_MAX_S=$((4 * 3600))
MIN_AVAIL_GB=${MIN_AVAIL_GB:-60}
NAT="--env VLLM_EC_NATIVE=1"
mkdir -p "$OUT"
exec 9> "$OUT/.runner.lock"
flock -n 9 || { echo "another runner holds $OUT/.runner.lock"; exit 1; }
ts() { date -u +%FT%TZ; }
log() { echo "$(ts) $*" | tee -a "$OUT/runner.log"; }

args() {
  case $1 in
    lru) echo "--arm A1-lru --prefill-policy mru $NAT" ;;
    hopt-t32) echo "--arm V4pB --k-draft 6 --verify-k 2 --prefill-policy mru $NAT --env VLLM_MTP_DEPTH_CTRL= --env VLLM_EC_FC_SOFT_TOP=32 --env VLLM_EC_FC_PF_VICTIM=policy" ;;
    mi-orig) echo "--arm mi-orig" ;;
    fm-orig) echo "--arm fm-orig" ;;
    # Gate 4c: the paper policies with no predictor (MI: LRU order; FineMoE: p uniform)
    mi-off) echo "--arm mi-orig --env VLLM_MOE_INFINITY_OFF=1" ;;
    fm-off) echo "--arm fm-orig --env VLLM_FINEMOE_STORE=" ;;
    *) return 1 ;;
  esac
}

wait_idle() {
  local n=0 apps avail
  while :; do
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
    avail=$(free -g | awk '/^Mem:/{print $7}')
    [ "$apps" -eq 0 ] && [ "$avail" -ge "$MIN_AVAIL_GB" ] && return
    [ $((n % 20)) -eq 0 ] && log "waiting for an idle machine: gpu_procs=$apps avail_gb=$avail"
    n=$((n + 1)); sleep 30
  done
}

run() {  # system bs [repeat]
  local name="$1-c$CAP-b$2${3:+-r$3}" pid t0
  local out="$OUT/$name"
  [ -f "$out/cell.json" ] && return 0
  [ -d "$out" ] && mv "$out" "$out.failed.$(date +%s)"
  wait_idle
  log "start $name load=$(cut -d' ' -f1-3 /proc/loadavg) code=$(git -C "$CODE" log --oneline -1 | cut -c1-9)"
  # shellcheck disable=SC2046
  setsid "$PY" "$CODE/additional_stuff/horizon_opt_mtp/run_cell.py" $(args "$1") --cap $CAP --batch "$2" \
    --manifest "$M" --n-requests "$NREQ" --run-type L --phase6 fast --target-graphs --gpu "$GPU" \
    --port "$PORT" --extra-args=--kv-cache-memory-bytes=4294967296 --save-text --out "$out" \
    > "$OUT/$name.log" 2>&1 < /dev/null &
  pid=$!; t0=$(date +%s)
  while kill -0 "$pid" 2>/dev/null; do
    sleep 30
    if [ $(( $(date +%s) - t0 )) -gt $CELL_MAX_S ]; then
      log "TIMEOUT $name"; kill -TERM -- "-$pid" 2>/dev/null; sleep 60; kill -KILL -- "-$pid" 2>/dev/null
    fi
  done
  if [ -f "$out/cell.json" ]; then log "done $name ($(( $(date +%s) - t0 ))s)"; else log "FAILED $name"; fi
}

if [ "${GATE4C:-0}" = 1 ]; then
  # 10 longest fresh50 requests, batch 1, mirrored pairs
  M=/export3/obasit/ClusterMoE/moe_infinity/fresh50_ovh16_longest_first.jsonl NREQ=10
  run lru 1 1; run mi-off 1 1; run mi-off 1 2; run lru 1 2
  run fm-off 1 1; run lru 1 3; run lru 1 4; run fm-off 1 2
  log "GATE4C_DONE"; exit 0
fi
ORDER="lru hopt-t32 mi-orig fm-orig"
REV="fm-orig mi-orig hopt-t32 lru"
for pass in 1 2; do
  for s in $ORDER; do run "$s" 1; done
  for s in $REV; do run "$s" 2; done
  for s in $ORDER; do run "$s" 4; done
done
log "GRID_DONE missing: $(for s in $ORDER; do for b in 1 2 4; do [ -f "$OUT/$s-c$CAP-b$b/cell.json" ] || echo -n "$s-b$b "; done; done)"
