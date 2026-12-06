#!/bin/bash
# Runs after the LLM job so the two timings do not disturb each other. CPU only.
cd ~/bigdata_final/code; export HF_HOME=$HOME/bigdata_final/hf
while tmux has-session -t absa 2>/dev/null; do sleep 5; done
../env/bin/python 04_absa_traditional.py ../processed
echo "== reader finished exit=$? $(date)"
