#!/bin/bash
# Runs tasks 1 and 2 to the end on the server, without needing the laptop. GPU 1 only.
cd ~/bigdata_final/code
export HF_HOME=$HOME/bigdata_final/hf CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
P=../env/bin/python
while pgrep -f "[0]3_absa_llm.py|[0]4_absa_traditional.py" >/dev/null; do sleep 5; done
[ -f ../processed/absa_reader_stats.json ] || { echo "== traditional $(date)"; $P 04_absa_traditional.py ../processed; }
echo "== llm full $(date)"; $P 03_absa_llm.py ../processed
echo "== finished $(date)"
