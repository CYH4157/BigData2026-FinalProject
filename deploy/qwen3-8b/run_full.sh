#!/bin/bash
# Full extraction with Qwen3-8B: one shard per GPU, then the long-review rerun, profiles and rerank.
ROOT=${ROOT:-$HOME/bigdata_final}
GPUS=${GPUS:-"1 2 3"}
N=$(echo $GPUS | wc -w)
cd "$ROOT/code"
ENV="export HF_HOME=$ROOT/hf CUDA_DEVICE_ORDER=PCI_BUS_ID"
DEPLOY=$(cd "$(dirname "$0")" && pwd)

i=1
for g in $GPUS; do
  tmux new-session -d -s absa_full_$i "$ENV CUDA_VISIBLE_DEVICES=$g; ../env/bin/python 03_absa_llm.py ../processed --prompt v1 --input full --shard $i/$N --out absa_llm_full > ../absa_full_$i.log 2>&1"
  i=$((i + 1))
done

FIRST=$(echo $GPUS | cut -d' ' -f1)
WAIT="while [ \$(ls ../processed/absa_llm_full_part?of$N.parquet 2>/dev/null | wc -l) -lt $N ] || tmux ls 2>/dev/null | grep -q '^absa_full_'; do sleep 60; done"
tmux new-session -d -s absa_post "$ENV CUDA_VISIBLE_DEVICES=$FIRST; $WAIT; \
  ../env/bin/python $DEPLOY/make_long_ids.py ../processed --out absa_llm_full && \
  ../env/bin/python 03_absa_llm.py ../processed --prompt v1 --input full --ids ../processed/absa_llm_full_long_ids.txt --max-len 20480 --max-tokens 3000 --out absa_llm_full_long > ../absa_long.log 2>&1 && \
  ../env/bin/python 11_profiles_full.py ../processed > ../absa_post.log 2>&1 && \
  ../env/bin/python 12_aspect_rerank.py ../processed >> ../absa_post.log 2>&1; echo EXIT \$? >> ../absa_post.log"
tmux ls
