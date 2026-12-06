"""List the reviews that the 4,096-token run had to cut, so they can be redone with a 20k context.

A review is cut when it is longer than 4,000 characters or longer than
max_len - max_tokens - 500 = 4096 - 1200 - 500 = 2,396 tokens (the same rule as 03_absa_llm.py).

Usage (from code/): python ../deploy/qwen3-8b/make_long_ids.py ../processed [--model Qwen/Qwen3-8B] [--out absa_llm_full]
Writes <processed>/<out>_long_ids.txt
"""
import argparse
import importlib
import sys
from pathlib import Path

from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("dir", type=Path)
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--out", default="absa_llm_full")
a = ap.parse_args()
sys.path.insert(0, ".")
base = importlib.import_module("03_absa_llm")          # same loader as the extraction run
df = base.load(argparse.Namespace(dir=a.dir, input="full"))
tok = AutoTokenizer.from_pretrained(a.model)
cap = 4096 - 1200 - 500
long_ = df.text.str.len() > 4000
short = df[~long_]
n_tok = [len(x) for x in tok(short.text.tolist(), add_special_tokens=False)["input_ids"]]
ids = sorted(set(df.recommendationid[long_]) | set(short.recommendationid[[n > cap for n in n_tok]]))
(a.dir / f"{a.out}_long_ids.txt").write_text("\n".join(map(str, ids)))
print(f"{len(ids):,} of {len(df):,} reviews need the long run")
