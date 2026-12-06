#!/bin/bash
# Kimi-K3 (and gemma-4-31B-it) on the 253 labelled reviews, through the NCHC API.
ROOT=${ROOT:-$HOME/bigdata_final}
cd "$ROOT/code"
tmux new-session -d -s api_tune "../env/bin/python 03b_absa_api.py ../processed --model Kimi-K3 --max-tokens 8000 --ids ../processed/ids_253.txt --workers 16 --out absa_api_kimik3_tune > ../api_kimi.log 2>&1; \
  ../env/bin/python 03b_absa_api.py ../processed --model gemma-4-31B-it --ids ../processed/ids_253.txt --workers 16 --out absa_api_gemma4_31b_tune > ../api_gemma.log 2>&1; echo DONE >> ../api_kimi.log"
tmux ls
