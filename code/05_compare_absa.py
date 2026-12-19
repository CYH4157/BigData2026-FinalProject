"""Compare the ABSA methods and build small-scale player/game profiles.

Usage: python 05_compare_absa.py <results_dir> <human.xlsx> <ai_labels.xlsx>
<results_dir> holds absa_sample.parquet and absa_{llm,reader,vader}.parquet + *_stats.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from absa_schema import ASPECTS, AXIS, POLARITY

d, human_path, ai_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
METHODS = ["llm", "reader", "vader"]
SIGN = {"easy": -1, "short": -1, "balanced": 0, "hard": 1, "long": 1}


def load_gold(path, sheet):
    g = pd.read_excel(path, sheet_name=sheet, dtype=str)
    g = g[g.done.notna()]
    g["recommendationid"] = g.recommendationid.astype("int64")
    out = {}
    for x in g.to_dict("records"):
        out[x["recommendationid"]] = {
            a: (x[a], SIGN.get(x.get(f"{a}_axis"))) for a in ASPECTS if isinstance(x[a], str)}
    return out


def as_dict(df, ids):
    out = {i: {} for i in ids}
    for x in df[df.recommendationid.isin(out)].itertuples():
        out[x.recommendationid][x.aspect] = (x.polarity, int(np.sign(x.feature)))
    return out


def counts(gold, pred):
    """Per-review counts: gold, predicted, matched aspect, matched polarity, axis total, axis correct."""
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
    f1 = lambda m: 2 * m / (G + P) if G + P else np.nan
    return {"aspect_precision": M / P if P else np.nan, "aspect_recall": M / G if G else np.nan,
            "aspect_f1": f1(M), "polarity_accuracy": S / M if M else np.nan,
            "aspect+polarity_f1": f1(S), "axis_accuracy": C / A if A else np.nan, "axis_n": A}


def evaluate(gold, preds, label):
    rng = np.random.default_rng(0)
    C = {m: counts(gold, as_dict(preds[m], gold)) for m in preds}
    n = len(gold)
    boot = [rng.integers(0, n, n) for _ in range(2000)]
    rows = []
    for m, c in C.items():
        r = {"reference": label, "method": m, **metrics(c)}
        b = [metrics(c[i])["aspect+polarity_f1"] for i in boot]
        r["joint_f1_95ci"] = f"{np.percentile(b, 2.5):.3f}-{np.percentile(b, 97.5):.3f}"
        rows.append(r)
    return pd.DataFrame(rows).round(3)


preds = {m: pd.read_parquet(d / f"absa_{m}.parquet") for m in METHODS}
stats = pd.DataFrame([{"method_id": m, **json.loads((d / f"absa_{m}_stats.json").read_text())} for m in METHODS])
print("=== Efficiency (note: different hardware)")
print(stats[["method_id", "reviews", "seconds", "reviews_per_sec", "hardware", "opinions", "reviews_with_aspect"]].to_string(index=False))
stats.to_csv(d / "efficiency.csv", index=False)

ai = load_gold(ai_path, "AI labels")
tables = [evaluate(ai, preds, f"AI-labelled (n={len(ai)})")]
human = load_gold(human_path, "annotate")
for rid in (41116883, 102246933):  # an AI assistant advised on these, so they are not independent labels
    human.pop(rid, None)
copied = human.keys() & ai.keys()
if copied:  # the human sheet was drawn to share no reviews with the AI sheet
    print(f"Ignoring {len(copied)} rows that come from the AI-labelled sheet: not human labels")
    human = {i: v for i, v in human.items() if i not in copied}
if len(human) >= 20:
    tables.append(evaluate(human, preds, f"human (n={len(human)})"))
    both = {i: human[i] for i in human.keys() & ai.keys()}
    if both:
        agree = metrics(counts(both, ai))
        print(f"\n=== AI vs human labels (n={len(both)}):", {k: round(float(v), 3) for k, v in agree.items()})
else:
    print(f"\n(human labels so far: {len(human)}; need at least 20 to report)")
acc = pd.concat(tables)
print("\n=== Accuracy"); print(acc.to_string(index=False))
acc.to_csv(d / "accuracy.csv", index=False)

# ------------------------------------------------------------------ profiles
sample = pd.read_parquet(d / "absa_sample.parquet")[["recommendationid", "user", "appid", "game", "is_sampled_player"]]
rows = []
for m, p in preds.items():
    x = p.merge(sample, on="recommendationid")
    x["preference"] = x.polarity.map(POLARITY) * x.feature
    game = x.groupby(["appid", "game", "aspect"]).feature.agg(score="mean", n="size").reset_index()
    player = x[x.is_sampled_player].groupby(["user", "aspect"]).preference.agg(score="mean", n="size").reset_index()
    game.to_parquet(d / f"profile_game_{m}.parquet", index=False)
    player.to_parquet(d / f"profile_player_{m}.parquet", index=False)
    rows.append({"method": m,
                 "games_with_profile": game.appid.nunique() / sample.appid.nunique(),
                 "aspects_per_game": len(game) / game.appid.nunique(),
                 "players_with_profile": player.user.nunique() / sample[sample.is_sampled_player].user.nunique(),
                 "aspects_per_player": len(player) / player.user.nunique(),
                 "player_aspects_from_1_review": (player.n == 1).mean()})
prof = pd.DataFrame(rows).round(3)
print("\n=== Profiles"); print(prof.to_string(index=False))
prof.to_csv(d / "profile_coverage.csv", index=False)
