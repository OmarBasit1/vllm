#!/usr/bin/env bash
# Phase 4e: fm-orig with the core-side queue and fused apply (868c2f60b+): check mode, then plain.
# After the other smoke scripts; one Qwen server at a time.
cd /export2/obasit/ClusterMoE/vllm-MoE-fair
while pgrep -f "smoke_chain_gpu0.sh|smoke_fm_after_gpu0.sh|smoke_mi_check2.sh|smoke_mi_eager.sh" > /dev/null; do sleep 30; done
S=/export3/obasit/fair_baselines/smoke
run(){ /home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python additional_stuff/horizon_opt_mtp/run_cell.py --arm fm-orig $2 --cap 3072 --batch 1 --manifest /export3/obasit/ClusterMoE/moe_infinity/fresh50_ovh16_longest_first.jsonl --n-requests 10 --run-type L --phase6 fast --target-graphs --gpu 0 --port 8012 --extra-args=--kv-cache-memory-bytes=4294967296 --save-text --out $S/$1 > $S/$1.log 2>&1; }
run fm-fast-check-c3072-b1-n10 "--env VLLM_EC_NATIVE_CHECK=1"
run fm-fast-c3072-b1-n10 ""
