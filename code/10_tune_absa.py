"""Compare LLM prompt variants. Dev = AI-labelled 200; the human set is scored only with --test.

Usage: python 10_tune_absa.py <results_dir> <ai_labels.xlsx> [<human.xlsx> --test VARIANT]
Variants: v1, v1+grounded, v2, v2+grounded (from absa_llm_{v1,v2}_tune.parquet).
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from absa_schema import ASPECTS, AXIS

d = Path(sys.argv[1])
SIGN = {"easy": -1, "short": -1, "balanced": 0, "hard": 1, "long": 1}


def load_gold(path, sheet):
    g = pd.read_excel(path, sheet_name=sheet, dtype=str)
    g = g[g.done.notna()]
    g["recommendationid"] = g.recommendationid.astype("int64")
    return {x["recommendationid"]: {a: (x[a], SIGN.get(x.get(f"{a}_axis"))) for a in ASPECTS if isinstance(x[a], str)}
            for x in g.to_dict("records")}


def as_dict(df, ids):
    out = {i: {} for i in ids}
    for x in df[df.recommendationid.isin(out)].itertuples():
        out[x.recommendationid][x.aspect] = (x.polarity, int(np.sign(x.feature)))
    return out


def counts(gold, pred):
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
    return {"precision": M / P, "recall": M / G, "aspect_f1": 2 * M / (G + P), "polarity_acc": S / M,
            "joint_f1": 2 * S / (G + P), "axis_acc": C / A if A else np.nan, "axis_n": A, "predicted": P, "gold": G}


def table(gold, variants, label):
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(gold), len(gold)) for _ in range(2000)]
    rows = []
    for name, df in variants.items():
        c = counts(gold, as_dict(df, gold))
        b = [metrics(c[i])["joint_f1"] for i in boot]
        rows.append({"reference": label, "variant": name, **metrics(c),
                     "joint_f1_95ci": f"{np.percentile(b, 2.5):.3f}-{np.percentile(b, 97.5):.3f}"})
    return pd.DataFrame(rows).round(3)


V = {}
for v in ("v1", "v2"):
    df = pd.read_parquet(d / f"absa_llm_{v}_tune.parquet")
    V[v], V[f"{v}+grounded"] = df, df[df.grounded]
V["v1 (original run)"] = pd.read_parquet(d / "absa_llm.parquet")

ai = load_gold(sys.argv[2], "AI labels")
dev = table(ai, V, f"AI-labelled dev (n={len(ai)})")
print(dev.to_string(index=False))

for name in ("v1", "v2"):  # false positives by aspect, dev only
    p = as_dict(V[name], ai)
    fp = Counter(a for i in ai for a in p[i].keys() - ai[i].keys())
    fn = Counter(a for i in ai for a in ai[i].keys() - p[i].keys())
    print(f"{name}: FP {sum(fp.values())} {dict(fp.most_common(6))} | FN {sum(fn.values())} {dict(fn.most_common(6))}")

out = [dev]
if "--test" in sys.argv:
    pick = sys.argv[sys.argv.index("--test") + 1]
    human = load_gold(sys.argv[3], "annotate")
    for rid in [41116883, 102246933, *ai]:
        human.pop(rid, None)
    test = table(human, {k: V[k] for k in ("v1", pick)}, f"human test (n={len(human)})")
    print(test.to_string(index=False))
    out.append(test)
pd.concat(out).to_csv(d / "prompt_tuning.csv", index=False)
