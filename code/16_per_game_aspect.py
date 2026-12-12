"""Aspect match from the whole history (method 1) vs per history game (method 2), same evaluation as 12.

method 1, whole-history mean (as in 12_aspect_rerank.py):
  player[u, a] = mean polarity x feature over all of u's training reviews
  score(u, g)  = sum_a player[u, a] * game[g, a]
method 2, best history game:
  pref[u, h, a] = mean polarity x feature over u's training reviews of history game h (one vector per game)
  score(u, g)   = max(0, max_h sum_a pref[u, h, a] * game[g, a])
Both use the same game profiles (mean feature, shrunk by n / (n + K)) and the same count-matched sampled
evaluation (1 positive + 99 negatives, NDCG@10 / HR@10 averaged per player, weights chosen on validation NDCG,
paired bootstrap over test players). A player or game without aspect data gives NaN, which z-scoring turns into 0.

Usage: python 16_per_game_aspect.py <processed_dir>   (needs absa_llm_full.parquet from 11, sampled_*_matched.npz from 09)
Writes <processed_dir>/per_game_aspect_results.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from absa_schema import ASPECTS, POLARITY

d, K = Path(sys.argv[1]), 3

game = pd.read_parquet(d / "profile_game_full.parquet")
game["score"] *= game.n / (game.n + K)
G = game.pivot(index="appid", columns="aspect", values="score").reindex(columns=ASPECTS).fillna(0)

eval_users = pd.concat([pd.read_parquet(d / f"{s}.parquet").user for s in ("val", "test")]).unique()
x = pd.read_parquet(d / "absa_llm_full.parquet", columns=["recommendationid", "aspect", "polarity", "feature"])
r = pd.read_parquet(d / "reviews.parquet", columns=["recommendationid", "user", "appid"])
x = x.merge(r[r.user.isin(eval_users)], on="recommendationid")          # training reviews of val/test players
x["preference"] = x.polarity.map(POLARITY) * x.feature

# method 1: one vector per player (identical to profile_player_full, source = all)
P1 = x.groupby(["user", "aspect"]).preference.mean().unstack().reindex(columns=ASPECTS).fillna(0)
# method 2: one vector per (player, history game)
P2 = x.groupby(["user", "appid", "aspect"]).preference.mean().unstack().reindex(columns=ASPECTS).fillna(0)
hist = {u: g.values for u, g in P2.groupby(level="user")}
n_hist = pd.Series({u: len(v) for u, v in hist.items()})
print(f"players with aspect data: {len(P1):,}; history games with aspect data per player: "
      f"mean {n_hist.mean():.2f}, median {n_hist.median():.0f}, one game only {(n_hist == 1).mean():.2f}")

F, users = {}, {}
for s in ("val", "test"):
    z = np.load(d / f"sampled_{s}_matched.npz")
    F[s] = {k: z[k].astype(float) for k in ("hybrid", "review_qwen", "cross")}
    users[s] = z["user"]
    rows, cols = z["appid"].shape
    gi = G.index.get_indexer(z["appid"].ravel())
    gv = np.where(gi[:, None] >= 0, G.values[gi], np.nan).reshape(rows, cols, len(ASPECTS))
    no_game = np.isnan(gv[..., 0])
    m1 = np.full((rows, cols), np.nan)
    m2 = np.full((rows, cols), np.nan)
    m2_raw = np.full((rows, cols), np.nan)
    for i, u in enumerate(z["user"]):
        if u not in hist:
            continue
        g = np.nan_to_num(gv[i])
        m1[i] = g @ P1.loc[u].values
        best = (g @ hist[u].T).max(1)                                       # best-matching history game
        m2_raw[i], m2[i] = best, np.maximum(best, 0)
    for m in (m1, m2, m2_raw):
        m[no_game] = np.nan
    F[s]["aspect_mean"], F[s]["aspect_pergame"], F[s]["aspect_pergame_noclip"] = m1, m2, m2_raw
    print(f"{s}: rows {rows:,}; pairs with a score {np.isfinite(m1).mean():.3f}; "
          f"method 2 max below 0 (set to 0): {(m2_raw < 0).sum() / np.isfinite(m2_raw).sum():.3f}")

# sanity: method 1 must reproduce 12_aspect_rerank.py's aspect_all
pp = pd.read_parquet(d / "profile_player_full.parquet").query("source == 'all'")
ref = pp.pivot(index="user", columns="aspect", values="score").reindex(columns=ASPECTS).fillna(0)
common = P1.index.intersection(ref.index)
assert len(common) == len(ref) and np.allclose(P1.loc[common].values, ref.loc[common].values), "method 1 differs from 12"


def zl(v):
    m = np.nanmean(v, 1, keepdims=True)
    return np.nan_to_num((v - m) / (np.nanstd(v, 1, keepdims=True) + 1e-9))


Z = {s: {k: zl(v) for k, v in f.items()} for s, f in F.items()}


def evaluate(s, score):
    v = score + np.random.default_rng(1).uniform(0, 1e-6, score.shape)
    rank = (v[:, 1:] > v[:, :1]).sum(1)
    hr, nd = (rank < 10).astype(float), np.where(rank < 10, 1 / np.log2(rank + 2), 0)
    g = pd.DataFrame({"u": users[s], "hr": hr, "nd": nd}).groupby("u").mean()
    return g.hr.values, g.nd.values


grid = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5]
options = {
    "Aspect only, method 1 (whole-history mean)": ("aspect_mean",),
    "Aspect only, method 2 (best history game)": ("aspect_pergame",),
    "Base (hybrid)": ("hybrid",),
    "Base + aspect, method 1": ("hybrid", "aspect_mean"),
    "Base + aspect, method 2": ("hybrid", "aspect_pergame"),
    "Base + aspect, method 2 without the 0 floor": ("hybrid", "aspect_pergame_noclip"),
    "Base + review embedding + cross-encoder": ("hybrid", "review_qwen", "cross"),
    "Base + review embedding + cross-encoder + aspect, method 1": ("hybrid", "review_qwen", "cross", "aspect_mean"),
    "Base + review embedding + cross-encoder + aspect, method 2": ("hybrid", "review_qwen", "cross", "aspect_pergame"),
}
rows, per = [], {}
for name, c in options.items():
    top = (-1,)
    for ws in (np.array(np.meshgrid(*[grid] * (len(c) - 1))).T.reshape(-1, len(c) - 1) if len(c) > 1 else [[]]):
        v = evaluate("val", Z["val"][c[0]] + sum(a * Z["val"][k] for a, k in zip(ws, c[1:])))[1].mean()
        if v > top[0]:
            top = (v, list(ws))
    hr, nd = evaluate("test", Z["test"][c[0]] + sum(a * Z["test"][k] for a, k in zip(top[1], c[1:])))
    per[name] = (hr, nd)
    rows.append({"method": name, "weights": " ".join(f"{k}*{a:g}" for a, k in zip(top[1], c[1:])),
                 "val_ndcg@10": top[0], "test_ndcg@10": nd.mean(), "test_hr@10": hr.mean()})
res = pd.DataFrame(rows).round(4)

n = len(per["Base (hybrid)"][1])
b = np.random.default_rng(0).integers(0, n, (2000, n))


def ci(a, ref, j):
    q = (per[a][j] - per[ref][j])[b].mean(1)
    return f"{np.percentile(q, 2.5):+.4f} to {np.percentile(q, 97.5):+.4f}"


for a, ref in (("Base + aspect, method 1", "Base (hybrid)"), ("Base + aspect, method 2", "Base (hybrid)"),
               ("Base + aspect, method 2 without the 0 floor", "Base (hybrid)"),
               ("Base + review embedding + cross-encoder + aspect, method 1", "Base + review embedding + cross-encoder"),
               ("Base + review embedding + cross-encoder + aspect, method 2", "Base + review embedding + cross-encoder")):
    res.loc[res.method == a, "ndcg_gain_vs_no_aspect_95ci"] = ci(a, ref, 1)
for a, ref in (("Aspect only, method 2 (best history game)", "Aspect only, method 1 (whole-history mean)"),
               ("Base + aspect, method 2", "Base + aspect, method 1"),
               ("Base + review embedding + cross-encoder + aspect, method 2",
                "Base + review embedding + cross-encoder + aspect, method 1")):
    res.loc[res.method == a, "method2_minus_method1_ndcg_95ci"] = ci(a, ref, 1)
    res.loc[res.method == a, "method2_minus_method1_hr_95ci"] = ci(a, ref, 0)
pd.set_option("display.width", 250)
print(res.to_string(index=False))
res.to_csv(d / "per_game_aspect_results.csv", index=False)
