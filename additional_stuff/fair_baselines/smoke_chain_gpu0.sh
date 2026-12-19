#!/usr/bin/env bash
# Correctness cells (not timed): old paper MI arm on the Python path, then mi-orig. GPU 0.
cd /export2/obasit/ClusterMoE/vllm-MoE-fair
run(){ /home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python additional_stuff/horizon_opt_mtp/run_cell.py --arm $1 $3 --cap 3072 --batch 1 --manifest /export3/obasit/ClusterMoE/moe_infinity/fresh50_ovh16_longest_first.jsonl --n-requests 10 --run-type L --phase6 fast --target-graphs --gpu 0 --port 8012 --extra-args=--kv-cache-memory-bytes=4294967296 --save-text --out /export3/obasit/fair_baselines/smoke/$2 > /export3/obasit/fair_baselines/smoke/$2.log 2>&1; }
run MI mi-py-oldeamc-lrupf-c3072-b1-n10 "--prefill-policy lru"
run mi-orig mi-orig-check-c3072-b1-n10 "--env VLLM_EC_NATIVE_CHECK=1"
run mi-orig mi-orig-c3072-b1-n10 ""
