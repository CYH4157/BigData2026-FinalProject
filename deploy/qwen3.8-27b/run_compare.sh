#!/bin/bash
# Qwen3.8-27B-FP8 on the 253 labelled reviews (GPU 1).
ROOT=${ROOT:-$HOME/bigdata_final}
GPU=${GPU:-1}
cd "$ROOT/code"
export HF_HOME=$ROOT/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
export VLLM_USE_DEEP_GEMM=0 VLLM_USE_FLASHINFER_SAMPLER=0
../env3/bin/python 03_absa_llm.py ../processed --model Qwen/Qwen3.8-27B-FP8 --text-only --max-num-seqs 512 \
  --prompt v1 --ids ../processed/ids_253.txt --out absa_llm_qwen38_27b_tune
