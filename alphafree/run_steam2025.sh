#!/bin/bash
# Preprocessing (Llama-3.1-8B title representations, ~26 min on one H100), a 1-epoch
# smoke test, then the main run (seed 42). Run inside the folder made by setup.sh.
#
# Usage: GPU=1 bash run_steam2025.sh > run_steam2025.log 2>&1
#   GPU         which GPU to use (default 0)
#   ALPHAFREE_LM  model for the title representations (default: unsloth/Meta-Llama-3.1-8B,
#               the same weights as meta-llama/Llama-3.1-8B without the gated-access request)
set -e
cd "$(dirname "$0")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
export ALPHAFREE_LM=${ALPHAFREE_LM:-unsloth/Meta-Llama-3.1-8B}
PY=${PY:-./env_alphafree/bin/python}

echo "== preprocessing $(date)"
$PY main.py --phase preprocessing --dataset steam2025 --cuda 0 --min_train_positives 2 --K_c 3
echo "== smoke $(date)"
$PY main.py --phase train --dataset steam2025 --cuda 0 --hidden_size 64 --batch_size 128 --neg_sample 32 \
    --min_train_positives 2 --max_epoch 1 --verbose 1 --Ks 100 --seed 42 --saveID smoke_test
echo "== train $(date)"
$PY main.py --phase train --dataset steam2025 --cuda 0 --hidden_size 64 --batch_size 512 --neg_sample 256 \
    --min_train_positives 2 --max_epoch 50 --verbose 1 --patience 5 --lr 0.0005 --Ks 100 --seed 42 \
    --saveID exp1_dim64_min2
echo "== ALL DONE $(date)"
