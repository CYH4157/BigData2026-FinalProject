#!/bin/bash
# Reranking test; starts once retrieval is done. GPU 1 only.
cd ~/bigdata_final/code
export HF_HOME=$HOME/bigdata_final/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
while tmux has-session -t task3 2>/dev/null; do sleep 5; done
../env/bin/python 08_rerank.py ../processed bge qwen
echo "== rerank finished exit=$? $(date)"
