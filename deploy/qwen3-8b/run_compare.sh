#!/bin/bash
# Qwen3-8B on the 10,719-review comparison set and on the 253 labelled reviews (GPU 1).
ROOT=${ROOT:-$HOME/bigdata_final}
GPU=${GPU:-1}
cd "$ROOT/code"
export HF_HOME=$ROOT/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
P=../env/bin/python
$P 03_absa_llm.py ../processed --prompt v1 --out absa_llm
$P 03_absa_llm.py ../processed --prompt v1 --ids ../processed/ids_253.txt --out absa_llm_v1_tune
