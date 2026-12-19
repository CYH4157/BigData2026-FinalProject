"""Compare extraction models on the same labelled reviews (prompt v1 for every LLM).

Reference 1: human labels (the main test: 50 reviews, plus 50 new ones once labelled; absa_annotation_human_final.xlsx). Reference 2: AI-labelled 200 (labelled by an LLM
that is not among the compared models; those labels are stricter than the human ones).
Each model is compared with Qwen3-8B by a paired bootstrap over reviews.

Usage: python 13_compare_models.py <results_dir> <human.xlsx> <ai_labels.xlsx> [output.csv]
  human.xlsx can also be the consensus sheet from 15_annotator_agreement.py; give an output name then,
  e.g. model_comparison_consensus.csv, so model_comparison.csv is kept.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from absa_schema import ASPECTS, AXIS

d, human_path, ai_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
SIGN = {"easy": -1, "short": -1, "balanced": 0, "hard": 1, "long": 1}
MODELS = {  # name -> (predictions file, stats file, where it runs)
    "Qwen3-8B (local)": "absa_llm_v1_tune",
    "Qwen3.8-27B (local)": "absa_llm_qwen38_27b_tune",
    "gemma-4-31B-it (API)": "absa_api_gemma4_31b_tune",
    "Kimi-K3 (API, reasoning)": "absa_api_kimik3_tune",
    "reader-small + rules": "absa_reader",
    "Keywords + VADER": "absa_vader",
}


def load_gold(path, sheet):
    g = pd.read_excel(path, sheet_name=sheet, dtype=str)
    g = g[g.done.notna()]
    g["recommendationid"] = g.recommendationid.astype("int64")
    return {x["recommendationid"]: {a: (x[a], SIGN.get(x.get(f"{a}_axis"))) for a in ASPECTS if isinstance(x[a], str)}
            for x in g.to_dict("records")}


def counts(gold, df):
    pred = {i: {} for i in gold}
    for x in df[df.recommendationid.isin(pred)].itertuples():
        pred[x.recommendationid][x.aspect] = (x.polarity, int(np.sign(x.feature)))
    rows = []
    for i, g in gold.items():
        p = pred[i]
        both = g.keys() & p.keys()
        axis = [a for a in both if a in AXIS and g[a][1] is not None]
        rows.append([len(g), len(p), len(both), sum(g[a][0] == p[a][0] for a in both),
                     len(axis), sum(g[a][1] == p[a][1] for a in axis)])
    return np.array(rows, dtype=float)


def metrics(c):
    G, P, M, S, A, C = c.sum(0)
    return {"precision": M / P if P else np.nan, "recall": M / G, "aspect_f1": 2 * M / (G + P),
            "polarity_acc": S / M if M else np.nan, "joint_f1": 2 * S / (G + P),
            "axis_acc": C / A if A else np.nan, "axis_n": A}


ai = load_gold(ai_path, "AI labels")
human = load_gold(human_path, "annotate")
for rid in [41116883, 102246933, *ai]:   # advised by an AI assistant, or copied from the AI sheet
    human.pop(rid, None)

# Reviews added to the human sheet later, run separately with the same settings: the 3 "new3" reviews,
# and the 50 new reviews (ids_new50.txt). reader-small and VADER already cover the whole sample.
EXTRA = {"absa_llm_v1_tune": ["absa_llm_v1_new3", "absa_llm_v1_new50"],
         "absa_llm_qwen38_27b_tune": ["absa_llm_qwen38_27b_new50"],
         "absa_api_gemma4_31b_tune": ["absa_api_gemma4_31b_new3", "absa_api_gemma4_31b_new50"],
         "absa_api_kimik3_tune": ["absa_api_kimik3_new3", "absa_api_kimik3_new50"]}
preds = {}
for k, v in MODELS.items():
    if (d / f"{v}.parquet").exists():
        parts = [pd.read_parquet(d / f"{v}.parquet")]
        parts += [pd.read_parquet(d / f"{e}.parquet") for e in EXTRA.get(v, []) if (d / f"{e}.parquet").exists()]
        preds[k] = pd.concat(parts, ignore_index=True)
missing = [k for k in MODELS if k not in preds]
if missing:
    print("not run yet:", ", ".join(missing))
# A review with no model output would silently count as "no aspects found", so refuse to score
# labelled new-50 reviews until every LLM has been run on them.
ids50 = d / "ids_new50.txt"
if ids50.exists() and human.keys() & {int(x) for x in ids50.read_text().split()}:
    absent = [e for v in MODELS.values() for e in EXTRA.get(v, []) if e.endswith("_new50") and not (d / f"{e}.parquet").exists()]
    if absent:
        sys.exit(f"the human sheet has new-50 reviews but these runs are missing: {', '.join(absent)}")

rows = []
for label, gold in ((f"human (n={len(human)})", human), (f"AI-labelled (n={len(ai)})", ai)):
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(gold), (2000, len(gold)))
    C = {k: counts(gold, v) for k, v in preds.items()}
    ref = C["Qwen3-8B (local)"]
    for k, c in C.items():
        r = {"reference": label, "model": k, **metrics(c)}
        b = np.array([metrics(c[i])["joint_f1"] for i in boot])
        r["joint_f1_95ci"] = f"{np.percentile(b, 2.5):.3f}-{np.percentile(b, 97.5):.3f}"
        if k != "Qwen3-8B (local)":
            q = b - np.array([metrics(ref[i])["joint_f1"] for i in boot])
            r["vs_qwen3_8b_95ci"] = f"{np.percentile(q, 2.5):+.3f} to {np.percentile(q, 97.5):+.3f}"
        rows.append(r)
res = pd.DataFrame(rows).round(3)

speed = []
for k, v in MODELS.items():
    f = d / f"{v}_stats.json"
    if k in preds and f.exists():
        s = json.loads(f.read_text())
        speed.append({"model": k, "reviews_per_sec": s.get("reviews_per_sec"), "hardware": s.get("hardware"),
                      "failed": s.get("failed", s.get("json_failed"))})
print(res.drop(columns=["axis_n"]).to_string(index=False))
print(pd.DataFrame(speed).to_string(index=False))
res.to_csv(d / (sys.argv[4] if len(sys.argv) > 4 else "model_comparison.csv"), index=False)
