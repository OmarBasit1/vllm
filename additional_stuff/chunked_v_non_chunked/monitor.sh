#!/usr/bin/env bash
# Per-run side measurements for the vLLM arms: PCIe H2D/D2H throughput via
# nvidia-smi dmon. The whole expert_cache thesis is that batched contiguous
# H2D copies + transfer/compute overlap beat UVA's fault-driven paging, so
# PCIe bandwidth must be captured for the vLLM arms too (previously only the
# MoE-Infinity sweep had a monitor.sh, leaving the vLLM arms uninstrumented).
# Usage: monitor.sh <cfg> <tag> <outdir> <port>  (killed by the driver when
# the bench ends). Mirrors MoE-Infinity/benchmarks/chunk_vs_stream/monitor.sh.
cfg=$1 tag=$2 outdir=$3 port=$4

# -s ut => PCIe rx/tx (the "t" group) + SM/mem utilization. -o DT prefixes
# each row with date+time for post-hoc alignment with the bench timeline.
nvidia-smi dmon -i 0 -s ut -d 1 -o DT -f "$outdir/dmon_${cfg}_${tag}.csv" &
DMON_PID=$!
trap 'kill $DMON_PID 2>/dev/null' EXIT

# vLLM exposes generic engine metrics (no expert-cache counters); scrape them
# so throughput/queue state lines up with the PCIe trace.
while sleep 5; do
  metrics=$(env -u LD_LIBRARY_PATH curl -s "localhost:$port/metrics" \
    | grep -E '^vllm:' | tr '\n' ' ')
  echo "$(date +%s) $metrics" >> "$outdir/prom_${cfg}_${tag}.log"
done
