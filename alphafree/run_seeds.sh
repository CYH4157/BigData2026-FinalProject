#!/bin/bash
# Extra seeds with the main-run settings. Needs run_steam2025.sh to have finished preprocessing.
# Usage: bash run_seeds.sh GPU SEED [SEED ...]     e.g. bash run_seeds.sh 1 1 4 > seeds_gpu1.log 2>&1
# We ran seeds 1 and 4 on one GPU, 2 and 5 on another, 3 on a third (about 6-17 min per seed on an H100).
cd "$(dirname "$0")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; shift
PY=${PY:-./env_alphafree/bin/python}
for s in "$@"; do
  echo "== seed $s $(date)"
  $PY main.py --phase train --dataset steam2025 --cuda 0 --hidden_size 64 --batch_size 512 --neg_sample 256 \
      --min_train_positives 2 --max_epoch 50 --verbose 1 --patience 5 --lr 0.0005 --Ks 100 --seed "$s" \
      --saveID "seed${s}_dim64_min2"
  echo "== seed $s exit $?"
done
echo ALL_DONE
