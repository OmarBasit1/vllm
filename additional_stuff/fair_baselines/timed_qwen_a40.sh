#!/usr/bin/env bash
# fair-baselines Phase 4c + 5 on the A40 (GPU 1): after the smoke cells, Gate 4c pairs, then the grid.
cd /export2/obasit/ClusterMoE/vllm-MoE-fair
while pgrep -f "smoke_chain_gpu0.sh|smoke_fm_after_gpu0.sh|smoke_mi_check2.sh" > /dev/null; do sleep 30; done
echo "$(date -u +%FT%TZ) timed start"
GATE4C=1 bash additional_stuff/fair_baselines/grid_qwen_a40.sh /export3/obasit/fair_baselines/gate4c_qwen_a40
bash additional_stuff/fair_baselines/grid_qwen_a40.sh /export3/obasit/fair_baselines/grid_qwen_a40
echo "$(date -u +%FT%TZ) timed end"
