#!/usr/bin/env bash
# fm-orig correctness repeat, started only after smoke_chain_gpu0.sh ends (one Qwen server at a
# time: two concurrent servers plus other jobs ran the host out of memory on 2026-12-19).
cd /export2/obasit/ClusterMoE/vllm-MoE-fair
while pgrep -f smoke_chain_gpu0.sh > /dev/null; do sleep 30; done
/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python additional_stuff/horizon_opt_mtp/run_cell.py --arm fm-orig --cap 3072 --batch 1 --manifest /export3/obasit/ClusterMoE/moe_infinity/fresh50_ovh16_longest_first.jsonl --n-requests 10 --run-type L --phase6 fast --target-graphs --gpu 1 --port 8011 --extra-args=--kv-cache-memory-bytes=4294967296 --save-text --out /export3/obasit/fair_baselines/smoke/fm-orig-c3072-b1-n10 > /export3/obasit/fair_baselines/smoke/fm-orig-c3072-b1-n10.log 2>&1
