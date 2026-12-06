"""Simple aspect-profile reranking on the count-matched sampled evaluation (a first check for task 5).

aspect score(u, g) = sum over aspects of player[u, a] * game[g, a]
  player[u, a]: mean polarity x feature over u's training reviews (profile_player_full)
  game[g, a]:   mean feature over g's training reviews, shrunk toward 0 by n / (n + K)
For difficulty and content both are directions (easy-hard, short-long), so the product rewards a match.
For other aspects the player value is how much u cares, so the product rewards good games on aspects u cares about.
Missing profiles give NaN, which the z-scoring turns into 0 (no effect).

Usage: python 12_aspect_rerank.py <processed_dir> [tag]   (needs sampled_{val,test}_matched.npz from 09 --matched)
  tag: which profiles, profile_{game,player}_<tag>.parquet; default full (Qwen3-8B), q38 for Qwen3.8-27B
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from absa_schema import ASPECTS

d, K = Path(sys.argv[1]), 3
TAG = sys.argv[2] if len(sys.argv) > 2 else "full"
SUF = "" if TAG == "full" else f"_{TAG}"
game = pd.read_parquet(d / f"profile_game_{TAG}.parquet")
game["score"] *= game.n / (game.n + K)
G = game.pivot(index="appid", columns="aspect", values="score").reindex(columns=ASPECTS).fillna(0)
player = pd.read_parquet(d / f"profile_player_{TAG}.parquet")

F, users = {}, {}
for s in ("val", "test"):
    z = np.load(d / f"sampled_{s}_matched.npz")
    F[s] = {k: z[k].astype(float) for k in z.files if k not in ("user", "appid")}
    users[s] = z["user"]
    gi = G.index.get_indexer(z["appid"].ravel())
    gv = np.where(gi[:, None] >= 0, G.values[gi], np.nan)                       # (rows*100, 11)
    for src in ("all", "recommended", "not_recommended"):
        P = player[player.source == src].pivot(index="user", columns="aspect", values="score").reindex(columns=ASPECTS).fillna(0)
        pi = P.index.get_indexer(np.repeat(z["user"], z["appid"].shape[1]))
        pv = np.where(pi[:, None] >= 0, P.values[pi], np.nan)
        F[s][f"aspect_{src}"] = np.where(
            np.isnan(pv[:, 0]) | np.isnan(gv[:, 0]), np.nan, np.nansum(pv * gv, 1))
        F[s][f"aspect_{src}"] = F[s][f"aspect_{src}"].reshape(z["appid"].shape)
    cov = {k: float(np.isfinite(F[s][k]).mean()) for k in F[s] if k.startswith("aspect")}
    has = np.isfinite(F[s]["aspect_all"]).any(1).mean()
    print(s, "share of (player, game) pairs with an aspect score:", {k: round(v, 3) for k, v in cov.items()},
          f"| positives whose player has a profile: {has:.3f}")


def zl(x):
    m = np.nanmean(x, 1, keepdims=True)
    return np.nan_to_num((x - m) / (np.nanstd(x, 1, keepdims=True) + 1e-9))


Z = {s: {k: zl(v) for k, v in f.items()} for s, f in F.items()}


def evaluate(s, score):
    x = score + np.random.default_rng(1).uniform(0, 1e-6, score.shape)
    rank = (x[:, 1:] > x[:, :1]).sum(1)
    hr, nd = (rank < 10).astype(float), np.where(rank < 10, 1 / np.log2(rank + 2), 0)
    g = pd.DataFrame({"u": users[s], "hr": hr, "nd": nd}).groupby("u").mean()
    return g.hr.values, g.nd.values


grid = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5]
options = {
    "Aspect only (all reviews)": ("aspect_all",),
    "Base (hybrid)": ("hybrid",),
    "Base + aspect (all reviews)": ("hybrid", "aspect_all"),
    "Base + aspect (Recommended reviews)": ("hybrid", "aspect_recommended"),
    "Base + aspect (Not Recommended reviews)": ("hybrid", "aspect_not_recommended"),
    "Base + review embedding": ("hybrid", "review_qwen"),
    "Base + review embedding + aspect": ("hybrid", "review_qwen", "aspect_all"),
    "Base + review embedding + cross-encoder": ("hybrid", "review_qwen", "cross"),
    "Base + review embedding + cross-encoder + aspect": ("hybrid", "review_qwen", "cross", "aspect_all"),
}
rows, per = [], {}
for name, c in options.items():
    top = (-1,)
    for ws in (np.array(np.meshgrid(*[grid] * (len(c) - 1))).T.reshape(-1, len(c) - 1) if len(c) > 1 else [[]]):
        v = evaluate("val", Z["val"][c[0]] + sum(a * Z["val"][k] for a, k in zip(ws, c[1:])))[1].mean()
        if v > top[0]:
            top = (v, list(ws))
    ws = top[1]
    hr, nd = evaluate("test", Z["test"][c[0]] + sum(a * Z["test"][k] for a, k in zip(ws, c[1:])))
    per[name] = nd
    rows.append({"method": name, "weights": " ".join(f"{k}*{a:g}" for a, k in zip(ws, c[1:])),
                 "val_ndcg@10": top[0], "test_ndcg@10": nd.mean(), "test_hr@10": hr.mean()})
res = pd.DataFrame(rows).round(4)
b = np.random.default_rng(0).integers(0, len(per["Base (hybrid)"]), (2000, len(per["Base (hybrid)"])))
pairs = {"Base + aspect (all reviews)": "Base (hybrid)",
         "Base + aspect (Recommended reviews)": "Base (hybrid)",
         "Base + aspect (Not Recommended reviews)": "Base (hybrid)",
         "Base + review embedding + aspect": "Base + review embedding",
         "Base + review embedding + cross-encoder + aspect": "Base + review embedding + cross-encoder"}
for k, ref in pairs.items():
    q = (per[k] - per[ref])[b].mean(1)
    res.loc[res.method == k, "ndcg_gain_from_aspect_95ci"] = f"{np.percentile(q, 2.5):+.4f} to {np.percentile(q, 97.5):+.4f}"
q = (per["Base + aspect (Recommended reviews)"] - per["Base + aspect (Not Recommended reviews)"])[b].mean(1)
rq2 = f"{np.percentile(q, 2.5):+.4f} to {np.percentile(q, 97.5):+.4f}"
res.loc[res.method == "Base + aspect (Recommended reviews)", "recommended_minus_not_95ci"] = rq2
print(res.to_string(index=False))
print("RQ2, NDCG@10 of Recommended-source minus Not-Recommended-source profiles:", rq2)
res.to_csv(d / f"aspect_rerank_results{SUF}.csv", index=False)
