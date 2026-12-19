#!/usr/bin/env bash
# Shared environment for the Qwen3.5-35B-A3B MTP expert-prediction study.
#
# NOTE: `conda activate` alone does not fix PATH on this machine, so every
# launcher must use $VENV_BIN/... explicitly rather than a bare `python`/`vllm`.

# Every value below can be overridden from the caller's environment (the
# defaults are this machine's; run_capture_v2.sh relies on that).
export CONDA_ENV=${CONDA_ENV:-vllm-moe}
export VENV_BIN=${VENV_BIN:-/home/obasit/miniconda3/envs/${CONDA_ENV}/bin}
export HF_HOME=${HF_HOME:-/export3/obasit/hf_home}
export MODEL=${MODEL:-Qwen/Qwen3.5-35B-A3B}

export STUDY_ROOT=${STUDY_ROOT:-/export3/obasit/ClusterMoE/mtp_pred}
export SERVER_LOG_DIR=${SERVER_LOG_DIR:-${STUDY_ROOT}/logs}

export VLLM_HOST=${VLLM_HOST:-127.0.0.1}
export VLLM_PORT=${VLLM_PORT:-9010}

# TP=2 across both A40s.
export TP_SIZE=${TP_SIZE:-2}

# This host exposes eno33/docker0/virbr0 in addition to lo. NCCL's bootstrap
# picks a routable interface and then hangs at ncclCommInitRank (both workers
# spinning at 100% CPU/GPU, no progress for 10-20+ min). Pin the single-node
# bootstrap to loopback.
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-lo}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}

# Known-working TP=2/2xA40 config for THIS host, taken from a prior
# successful capture run in this same repo
# (additional_stuff/road_to_opt/run_piece_a_capture.sh). vLLM's custom
# IPC-handle-based all-reduce fast path hangs during its own init handshake
# in this sandboxed environment even though `nvidia-smi topo -p2p` reports
# P2P as OK -- --disable-custom-all-reduce falls back to plain NCCL allreduce
# and avoids it. NCCL_P2P_LEVEL=PIX further restricts the P2P level NCCL
# itself will attempt.
export NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-PIX}
export VLLM_ENABLE_V1_MULTIPROCESSING=${VLLM_ENABLE_V1_MULTIPROCESSING:-1}

mkdir -p "${SERVER_LOG_DIR}"
