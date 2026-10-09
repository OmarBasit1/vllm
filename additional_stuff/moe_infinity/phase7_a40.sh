#!/usr/bin/env bash
# MoE-Infinity PLAN Phase 7: the locked MoE-Infinity arm (MI-L) on the local A40.
#
#  0. waits until the machine is quiet: no GPU compute process on any GPU and no
#     run_cell.py anywhere, continuously for QUIET_MIN minutes (one server per
#     machine; CPU work beside a timed cell inflates its latency)
#  1. checks the MI-L model folder (weights present, sha256 as in model_card.json)
#  2. bring-up on the A40 (validation[0:6], bs=1): V1-lru K=2 vs MI-L output text,
#     MI-L with the Algorithm 1 self-check; stops unless text 6/6 and 0 failures
#  3. grid: test[0:24], 30% (3,072 experts), batch $BATCHES, arms $ARMS, V4p
#     final-grid settings (prefill LRU, phase-6 fast, target graphs), one cell
#     at a time; done cells (cell.json present) are skipped, so a rerun resumes
#  4. report: phase4_report.py over the grid
#
#   bash phase7_a40.sh                         # MI-L, batch 1 2 4, GPU 1
#   ARMS="MI-L V1-lru V4p" BATCHES="1 2 4" GPU=1 bash phase7_a40.sh
#   QUIET_MIN=0 bash phase7_a40.sh             # start now (no wait)
#
# Comparison arms: V1-lru runs with --k-draft 2 (LRU, draft 2 / verify 2, the
# matched LRU); V4p with --verify-k 2 (its locked draft 6 / verify 2); MI-fc and
# MI-L fix draft 2 / verify 2 themselves.
set -euo pipefail
OUT=${OUT:-/export3/obasit/ClusterMoE/moe_infinity/phase7}
GPU=${GPU:-1}
ARMS=${ARMS:-MI-L}
BATCHES=${BATCHES:-"1 2 4"}
QUIET_MIN=${QUIET_MIN:-10}
PY=${PY:-/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python}
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL="$HERE/../horizon_opt_mtp/assets/forecasters/H8-verify-peamhead"
log() { echo "[phase7] $(date -u +%FT%TZ) $*"; }
mkdir -p "$OUT"

# 0. wait for a quiet machine
busy() {
  [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && return 0
  pgrep -f "run_cell\.py" >/dev/null && return 0
  return 1
}
quiet=0
while [ "$quiet" -lt "$QUIET_MIN" ]; do
  if busy; then
    [ "$quiet" -gt 0 ] && log "machine busy again"
    quiet=0
    log "waiting: GPU compute process or run_cell.py present"
  else
    quiet=$((quiet + 1))
    [ "$quiet" -lt "$QUIET_MIN" ] && log "quiet for $quiet / $QUIET_MIN min"
  fi
  [ "$quiet" -lt "$QUIET_MIN" ] && sleep 60
done
log "machine quiet; starting"

# 1. model folder
"$PY" - "$MODEL" <<'EOF'
import hashlib, json, sys
from pathlib import Path
d = Path(sys.argv[1])
want = json.loads((d / "model_card.json").read_text())["peam_head"]["sha256"]
for name, sha in want.items():
    h = hashlib.sha256()
    with open(d / name, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    if h.hexdigest() != sha:
        sys.exit(f"{name}: sha256 {h.hexdigest()} != {sha}")
print("[phase7] model folder ok:", ", ".join(want))
EOF

cd "$HERE/../horizon_opt_mtp"
common=(--cap 3072 --run-type L --prefill-policy lru --phase6 fast --target-graphs --gpu "$GPU")
extra_for() {
  case "$1" in
    V1-lru) echo "--k-draft 2" ;;
    V4p) echo "--verify-k 2" ;;
    *) echo "" ;;
  esac
}
cell() {  # name, then run_cell args
  local name=$1; shift
  if [ -f "$OUT/$name/cell.json" ]; then log "$name done, skipped"; return 0; fi
  log "$name"
  "$PY" run_cell.py "${common[@]}" "$@" --out "$OUT/$name"
}

# 2. bring-up on the A40
B="$OUT/bringup"
OUT="$B" cell V1-lru-k2-b1 --arm V1-lru --k-draft 2 --batch 1 \
  --manifest manifests/validation.jsonl --n-requests 6 --save-text
OUT="$B" cell MI-L-b1 --arm MI-L --batch 1 --manifest manifests/validation.jsonl \
  --n-requests 6 --save-text --env VLLM_EC_MI_FC_CHECK=1
"$PY" "$HERE/gate5b_check.py" "$B" --arm MI-L --json "$B/check.json" > /dev/null
"$PY" - "$B/check.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
t, s = d["text_b1"], d["MI-L-b1"]["mi_fc"]["self_check"]
print("[phase7] bring-up: text", t["identical"], "/", t["requests"], "| self-check", s)
if t["identical"] != t["requests"] or s.get("fail", 0) or not s.get("calls"):
    sys.exit("[phase7] bring-up FAILED: not starting the grid")
EOF

# 3. grid
export HOPT_BEST_A3_LOCKED=1  # the V4p study's test-split guard; its lock is done
for b in $BATCHES; do
  for arm in $ARMS; do
    # shellcheck disable=SC2046
    cell "$arm-b$b" --arm "$arm" --batch "$b" $(extra_for "$arm") \
      --manifest manifests/test.jsonl --n-requests 24
  done
done

# 4. report
"$PY" "$HERE/phase4_report.py" "$OUT" --out "$OUT/report.json"
log "done: $OUT/report.json"
