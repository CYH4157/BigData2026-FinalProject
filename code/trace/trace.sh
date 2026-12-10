#!/usr/bin/env bash
# Run a trace on the server:  ./trace.sh t1          (t1 ... t7)
#                             ./trace.sh t5 | less   (page through long output; q to quit)
#                             ./trace.sh py          (Python prompt with grab/step/find ready)
set -e
cd "$(dirname "$0")"
PY="${PY:-../../env/bin/python}"
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=""   # CPU only, never touches a GPU
case "$1" in
  py) exec "$PY" -W ignore -i -c 'import re, numpy as np, pandas as pd
from grab import grab, step, find, ROOT
from absa_schema import ASPECTS, AXIS, POLARITY
print("ready: grab, step, find, ROOT, np, pd, re, ASPECTS, AXIS, POLARITY  (exit with Ctrl-D)")' ;;
  t[1-7]) f=$(ls "$1"_*.py); shift; exec "$PY" -W ignore "$f" "$@" ;;
  *) echo "usage: ./trace.sh t1..t7 | py"; ls t[1-7]_*.py; exit 1 ;;
esac
