#!/bin/bash
# Full extraction with Qwen3.8-27B-FP8: one shard per GPU, then the long-review rerun, profiles and rerank.
ROOT=${ROOT:-$HOME/bigdata_final}
GPUS=${GPUS:-"1 2 3"}
N=$(echo $GPUS | wc -w)
cd "$ROOT/code"
ENV="export HF_HOME=$ROOT/hf CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_USE_DEEP_GEMM=0 VLLM_USE_FLASHINFER_SAMPLER=0"
M="--model Qwen/Qwen3.8-27B-FP8 --text-only --prompt v1 --input full"
# we reused the Qwen3-8B list of long reviews (see README to build one with this tokenizer)
[ -f ../processed/absa_llm_q38_full_long_ids.txt ] || cp ../processed/absa_llm_full_long_ids.txt ../processed/absa_llm_q38_full_long_ids.txt

i=1
for g in $GPUS; do
  tmux new-session -d -s q38_full_$i "$ENV CUDA_VISIBLE_DEVICES=$g; ../env3/bin/python 03_absa_llm.py ../processed $M --max-num-seqs 512 --shard $i/$N --out absa_llm_q38_full > ../q38_full_$i.log 2>&1"
  i=$((i + 1))
done

FIRST=$(echo $GPUS | cut -d' ' -f1)
WAIT="while [ \$(ls ../processed/absa_llm_q38_full_part?of$N.parquet 2>/dev/null | wc -l) -lt $N ] || tmux ls 2>/dev/null | grep -q '^q38_full_'; do sleep 60; done"
tmux new-session -d -s q38_post "$ENV CUDA_VISIBLE_DEVICES=$FIRST; $WAIT; \
  ../env3/bin/python 03_absa_llm.py ../processed $M --max-num-seqs 128 --ids ../processed/absa_llm_q38_full_long_ids.txt --max-len 20480 --max-tokens 3000 --out absa_llm_q38_full_long > ../q38_long.log 2>&1 && \
  ../env/bin/python 11_profiles_full.py ../processed --prefix absa_llm_q38_full --tag q38 > ../q38_post.log 2>&1 && \
  ../env/bin/python 12_aspect_rerank.py ../processed q38 >> ../q38_post.log 2>&1; echo EXIT \$? >> ../q38_post.log"
tmux ls
