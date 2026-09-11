#!/bin/bash
# Launches full-Stage5-dataset confirmation training for the 3 Stage 6
# finalists, using the winning hyperparameters from stage6_tuning_results.json
# (produced by stage6/tune.py's search). Uses both GPUs: mlp_kitchen_sink
# alone on GPU0 (heaviest feature dim), linear_drafter_hidden then
# mlp_drafter_hidden sequentially on GPU1 (both light, 2048-dim features).
set -e
cd /export2/obasit/ClusterMoE/vllm-MoE-gate-logging/additional_stuff/profiling_experts/qwen3_5_mtp

TRACES_ROOT=/export3/obasit/ClusterMoE/mtp_pred/traces/stage5
RESULTS=/export3/obasit/ClusterMoE/mtp_pred/stage6_tuning_results.json
OUTDIR=/export3/obasit/ClusterMoE/mtp_pred
LOGDIR=/export3/obasit/ClusterMoE/mtp_pred/logs
PY=/home/obasit/miniconda3/envs/vllm-moe/bin/python
mkdir -p "$LOGDIR"

CUDA_VISIBLE_DEVICES=0 $PY -m stage6.full_train \
  --traces-root "$TRACES_ROOT" --family mlp_kitchen_sink --tuning-results "$RESULTS" \
  --out "$OUTDIR/stage6_full_mlp_kitchen_sink.json" \
  --device cuda --max-epochs 40 --patience 5 --seed 0 \
  > "$LOGDIR/stage6_full_kitchen_sink.log" 2>&1 &
PID_A=$!

(
  CUDA_VISIBLE_DEVICES=1 $PY -m stage6.full_train \
    --traces-root "$TRACES_ROOT" --family linear_drafter_hidden --tuning-results "$RESULTS" \
    --out "$OUTDIR/stage6_full_linear_drafter_hidden.json" \
    --device cuda --max-epochs 40 --patience 5 --seed 0 \
    > "$LOGDIR/stage6_full_linear_drafter_hidden.log" 2>&1
  CUDA_VISIBLE_DEVICES=1 $PY -m stage6.full_train \
    --traces-root "$TRACES_ROOT" --family mlp_drafter_hidden --tuning-results "$RESULTS" \
    --out "$OUTDIR/stage6_full_mlp_drafter_hidden.json" \
    --device cuda --max-epochs 40 --patience 5 --seed 0 \
    > "$LOGDIR/stage6_full_mlp_drafter_hidden.log" 2>&1
) &
PID_B=$!

echo "launched: kitchen_sink(GPU0)=$PID_A  linear+mlp_drafter(GPU1)=$PID_B"
wait $PID_A $PID_B
echo "ALL FULL-DATA RUNS DONE"
