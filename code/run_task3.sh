#!/bin/bash
# Task 3 on GPUs 1-3 (GPU 0 is broken). Safe to disconnect while it runs.
cd ~/bigdata_final/code
export HF_HOME=$HOME/bigdata_final/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2,3
P=../env/bin/python; D=../processed
set -e
[ -f $D/emb_reviews_bge.npy ] || $P 06_embed.py $D BAAI/bge-m3 bge
[ -f $D/emb_reviews_qwen.npy ] || $P 06_embed.py $D Qwen/Qwen3-Embedding-0.6B qwen
CUDA_VISIBLE_DEVICES=1 $P 07_retrieval.py $D bge qwen
echo "== task3 retrieval finished $(date)"
