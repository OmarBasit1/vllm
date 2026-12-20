#!/usr/bin/env bash
# FineMoE one-token pass (PLAN R5): the 1,050 train requests of the
# consolidated dataset served one token per step (plain LRU arm, no drafts),
# router distributions captured for the FineMoE Expert Map Store.
#
#   finemoe_pass.sh qwen  [gpu]   # run from the vllm-MoE-fair worktree
#   finemoe_pass.sh gemma [gpu]   # run from the vllm-MoE-fair-g4 worktree
#
# Refuses to start while the data session's capture server (port 9010) or
# another vllm server of this user is up.
# Overrides (Gilbreth A10, smoke runs): FM_PASS_ROOT, FM_PASS_DATASET, FM_PASS_PORT,
# FM_PASS_CAP, FM_PASS_NUMA, FM_PASS_NUMA_MEM, FM_PASS_N (first N manifest requests),
# FM_PASS_OUT.
set -euo pipefail
MODEL=${1:?qwen|gemma}
GPU=${2:-0}
PY=/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python3
DATASET=${FM_PASS_DATASET:-/export2/obasit/ClusterMoE/agents/paper_sigmetrics/agents_consolidated_data_collection/dataset}
ROOT=${FM_PASS_ROOT:-/export3/obasit/fair_baselines/finemoe_pass}
PORT=${FM_PASS_PORT:-8012}
MANIFEST=$ROOT/manifest.jsonl
case $MODEL in
  qwen)  PROFILE=(); CAP=5120 ;;
  gemma) PROFILE=(--model-profile gemma4); CAP=1152 ;;
  *) echo "model must be qwen or gemma" >&2; exit 2 ;;
esac
CAP=${FM_PASS_CAP:-$CAP}
EXTRA=()
[ -n "${FM_PASS_NUMA:-}" ] && EXTRA+=(--numa "$FM_PASS_NUMA")
[ -n "${FM_PASS_NUMA_MEM:-}" ] && EXTRA+=(--numa-mem "$FM_PASS_NUMA_MEM")
[ -n "${FM_PASS_N:-}" ] && EXTRA+=(--n-requests "$FM_PASS_N")
if ss -ltn | grep -q ':9010 '; then
  echo "port 9010 is serving (data-session capture): ask them first" >&2; exit 3
fi
if pgrep -u "$(id -u)" -f "vllm serve" >/dev/null; then
  echo "another vllm server is running: one server at a time" >&2; exit 3
fi
OUT=${FM_PASS_OUT:-$ROOT/$MODEL}
mkdir -p "$ROOT"
[ -f "$MANIFEST" ] || $PY additional_stuff/fair_baselines/make_pass_manifest.py \
  --dataset "$DATASET" --out "$MANIFEST"
if [ -e "$OUT/capture/rows.jsonl" ]; then
  echo "$OUT/capture already has rows: move it away first" >&2; exit 4
fi
mkdir -p "$OUT/capture"
$PY additional_stuff/horizon_opt_mtp/run_cell.py --arm A1-lru "${PROFILE[@]}" \
  --cap "$CAP" --batch 4 --prefill-policy lru --run-type L --phase6 fast --target-graphs \
  --manifest "$MANIFEST" --max-model-len 32768 --tag-uid --save-text \
  --gpu "$GPU" --port "$PORT" "${EXTRA[@]}" \
  --env "VLLM_FINEMOE_CAPTURE_DIR=$OUT/capture" \
  --out "$OUT/cell" 2>&1 | tee "$OUT/run.log"
$PY additional_stuff/finemoe/build_store.py --capture "$OUT/capture" \
  --requests "$DATASET/requests.jsonl" --model "$MODEL" \
  --out "$OUT/store_${MODEL}_d6_c1000" 2>&1 | tee -a "$OUT/run.log"
