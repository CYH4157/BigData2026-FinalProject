#!/bin/bash
# Runs on the GPU server: serve Qwen3-8B for the demo page, reachable only through an SSH tunnel.
# Starts in tmux session demo_llm unless it is already running.
set -e
ROOT=${ROOT:-$HOME/bigdata_final}; GPU=${GPU:-1}; PORT=${PORT:-8010}
if tmux has-session -t demo_llm 2>/dev/null; then echo "already running"; exit 0; fi
tmux new-session -d -s demo_llm "export HF_HOME=$ROOT/hf HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU PATH=$ROOT/env/bin:\$PATH; \
$ROOT/env/bin/vllm serve Qwen/Qwen3-8B --host 127.0.0.1 --port $PORT --max-model-len 8192 --gpu-memory-utilization 0.5 --seed 42 2>&1 | tee $ROOT/demo_llm.log"
echo "started on GPU $GPU, port $PORT"
