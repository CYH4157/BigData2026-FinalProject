#!/bin/bash
# Kimi-K3 on every training review of the val/test players, player by player, 500 reviews per saved chunk.
ROOT=${ROOT:-$HOME/bigdata_final}
cd "$ROOT/code"
tmux new-session -d -s kimi_players "../env/bin/python 03b_absa_api.py ../processed --model Kimi-K3 --max-tokens 8000 --input full --eval-players --chunk 500 --workers 32 --out absa_api_kimik3_players > ../kimi_players.log 2>&1; echo EXIT \$? >> ../kimi_players.log"
tmux ls
