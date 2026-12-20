#!/bin/bash
#SBATCH --job-name=fm-pass
#SBATCH --account=ychu
#SBATCH --partition=a10
#SBATCH --qos=normal
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/gilbreth/obasit/fair_baselines/logs/%x-%j.out
# FineMoE one-token pass on ychu's Gilbreth A10 (user 2026-12-20).
#   sbatch --export=ALL,MODEL=qwen,CAP=1024 fm_pass_gilbreth.slurm        # full pass
#   sbatch --export=ALL,MODEL=gemma,CAP=768,N=6 fm_pass_gilbreth.slurm    # smoke: first N requests
# Trees, dataset and manifest are copies under $R (see CODE_REV in each tree).
source /etc/profile  # before set -u: it reads PS1
set -euo pipefail
R=/scratch/gilbreth/obasit/fair_baselines
: "${MODEL:?qwen|gemma}" "${CAP:?expert slots}"
case $MODEL in
  qwen)  T=$R/vllm-MoE-fair;    M=models--Qwen--Qwen3.5-35B-A3B ;;
  gemma) T=$R/vllm-MoE-fair-g4; M=models--google--gemma-4-26B-A4B-it ;;
  *) echo "MODEL must be qwen or gemma" >&2; exit 2 ;;
esac
P=/home/obasit/miniconda3/envs/vllm-moe-expert-cache/bin/python3
export PATH=$(dirname "$P"):$PATH  # ninja etc. (FlashInfer JIT; its sampling op is pre-copied to ~/.cache/flashinfer)
export LD_LIBRARY_PATH=/scratch/gilbreth/obasit/hopt/cuda12lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
C=$R/cache; mkdir -p "$C"
export XDG_CACHE_HOME=$C TRITON_CACHE_DIR=$C/triton VLLM_CACHE_ROOT=$C/vllm PYTHONUNBUFFERED=1
# FlashInfer's top-k/top-p sampler JIT-builds with ninja + nvcc on first use; all
# requests are greedy (temperature 0 -> argmax, the sampler is never called for them),
# so the PyTorch fallback changes no output token.
export VLLM_USE_FLASHINFER_SAMPLER=0
# model: read-only copy from the data session's cache to node-local disk
L=/tmp/fm_pass_hf_${SLURM_JOB_ID}
trap 'rm -rf "$L"' EXIT
mkdir -p "$L/hub"
t0=$(date +%s)
cp -a /scratch/gilbreth/obasit/consolidated_capture/hf_home/hub/$M "$L/hub/"
echo "model staged to $L in $(( $(date +%s) - t0 )) s ($(du -shL "$L/hub/$M" | cut -f1))"
export HF_HOME=$L HF_HUB_OFFLINE=1
# the GPU's NUMA node if this job may use CPUs there, else the first allowed node
BUS=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1 | tr "A-F" "a-f"); BUS=${BUS: -12}
GPU_NODE=$(cat /sys/bus/pci/devices/$BUS/numa_node 2>/dev/null || echo 0)
ALLOWED=$($P -c '
import glob, os
cpus = os.sched_getaffinity(0); out = []
for n in sorted(glob.glob("/sys/devices/system/node/node[0-9]*"), key=lambda p: int(p.rsplit("node", 1)[1])):
    ids = set()
    for part in open(n + "/cpulist").read().strip().split(","):
        lo, _, hi = part.partition("-"); ids |= set(range(int(lo), int(hi or lo) + 1))
    if ids & cpus: out.append(n.rsplit("node", 1)[1])
print(" ".join(out))')
NUMA=$(echo " $ALLOWED " | grep -q " $GPU_NODE " && echo "$GPU_NODE" || echo "${ALLOWED%% *}")
echo "host=$(hostname) job=$SLURM_JOB_ID gpu_numa=$GPU_NODE allowed=[$ALLOWED] -> numa $NUMA cpus=$(nproc) code=$(cat $T/CODE_REV)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version,pci.bus_id --format=csv,noheader
export FM_PASS_ROOT=$R/finemoe_pass FM_PASS_DATASET=$R/dataset FM_PASS_CAP=$CAP \
       FM_PASS_NUMA=$NUMA FM_PASS_NUMA_MEM=preferred FM_PASS_PORT=$(( 20000 + SLURM_JOB_ID % 10000 ))
if [ -n "${N:-}" ]; then
  export FM_PASS_N=$N FM_PASS_OUT=$R/finemoe_pass/${MODEL}_smoke${N}_c${CAP}_j${SLURM_JOB_ID}
fi
cd "$T"
bash additional_stuff/fair_baselines/finemoe_pass.sh "$MODEL" 0
echo FM_PASS_JOB_DONE
