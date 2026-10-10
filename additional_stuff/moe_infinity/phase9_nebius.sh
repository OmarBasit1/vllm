#!/usr/bin/env bash
# MoE-Infinity PLAN Phase 9 on nebius_1: MI-L on the native cache core.
#   1. smoke (validation[0:4], 30%, bs1): LRU + 2 drafts native, then MI-L native with
#      VLLM_EC_NATIVE_CHECK=1 and VLLM_EC_MI_FC_CHECK=1 (prefill = its own Algorithm 1);
#      phase9_check.py: text == LRU + 2 drafts, 0 differences, else stop
#   2. timing (validation[0:16], 30%, bs1): MI-L Python path vs native, order py n n py
# One cell at a time; done cells (cell.json present) are skipped.
#
#   source ~/mi_fc/env.sh; setsid nohup bash phase9_nebius.sh [OUT] > OUT/runner.out 2>&1 &
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$HOME/phase9}
PY=${PY:?source ~/mi_fc/env.sh}
HOST_ARGS=${HOST_ARGS:-}
EXTRA_ARGS=${EXTRA_ARGS:-}
VAL="$HERE/../horizon_opt_mtp/manifests/validation.jsonl"
mkdir -p "$OUT"
log() { echo "$(date -u +%FT%TZ) $*"; }
cell() {  # dir name -- run_cell args
  local dir=$1 name=$2; shift 2
  mkdir -p "$dir"
  if [ -f "$dir/$name/cell.json" ]; then log "$name done, skipped"; return 0; fi
  log "start $name"
  local ex=()
  [ -n "$EXTRA_ARGS" ] && ex=(--extra-args "$EXTRA_ARGS")
  # shellcheck disable=SC2086
  "$PY" "$HERE/../horizon_opt_mtp/run_cell.py" "$@" --cap 3072 --batch 1 --run-type L \
    --phase6 fast --target-graphs $HOST_ARGS ${ex[@]+"${ex[@]}"} --manifest "$VAL" --save-text \
    --out "$dir/$name" > "$dir/$name.log" 2>&1
  log "done  $name"
}
NAT=(--env VLLM_EC_NATIVE=1)
MIL=(--arm MI-L --prefill-policy same)

cell "$OUT/smoke" l2n-b1 --arm V1-lru --k-draft 2 --n-requests 4 "${NAT[@]}"
cell "$OUT/smoke" MI-L-b1 "${MIL[@]}" --n-requests 4 "${NAT[@]}" \
  --env VLLM_EC_NATIVE_CHECK=1 --env VLLM_EC_MI_FC_CHECK=1
"$PY" "$HERE/phase9_check.py" "$OUT/smoke" --json "$OUT/smoke/check.json" || {
  log "smoke FAILED, timing not started"; exit 1; }

cell "$OUT/timing" mil-py-1 "${MIL[@]}" --n-requests 16
cell "$OUT/timing" mil-n-1 "${MIL[@]}" --n-requests 16 "${NAT[@]}"
cell "$OUT/timing" mil-n-2 "${MIL[@]}" --n-requests 16 "${NAT[@]}"
cell "$OUT/timing" mil-py-2 "${MIL[@]}" --n-requests 16
"$PY" "$HERE/phase9_check.py" "$OUT/timing" --timing --json "$OUT/timing/timing.json"
log "all done"
