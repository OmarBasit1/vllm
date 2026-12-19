#!/usr/bin/env bash
# mi-orig check-mode rerun (the first one's counters were not written: self_check was dumped for
# MI-fc only), after the GPU 0 chain and the fm-orig repeat (one Qwen server at a time).
cd /export2/obasit/ClusterMoE/vllm-MoE-fair
while pgrep -f "smoke_chain_gpu0.sh|smoke_fm_after_gpu0.sh" > /dev/null; do sleep 30; done
/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python additional_stuff/horizon_opt_mtp/run_cell.py --arm mi-orig --env VLLM_EC_NATIVE_CHECK=1 --cap 3072 --batch 1 --manifest /export3/obasit/ClusterMoE/moe_infinity/fresh50_ovh16_longest_first.jsonl --n-requests 10 --run-type L --phase6 fast --target-graphs --gpu 0 --port 8012 --extra-args=--kv-cache-memory-bytes=4294967296 --save-text --out /export3/obasit/fair_baselines/smoke/mi-orig-check2-c3072-b1-n10 > /export3/obasit/fair_baselines/smoke/mi-orig-check2-c3072-b1-n10.log 2>&1
