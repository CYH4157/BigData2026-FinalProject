"""Does a more accurate extractor give better player profiles? Kimi-K3 vs Qwen3.8-27B vs Qwen3-8B.

The game profiles stay fixed (default: Qwen3.8-27B, profile_game_q38); only the player profile changes.
Same count-matched sampled evaluation, aspect score and weight grid as 12_aspect_rerank.py.
Kimi-K3 was run on every training review of the val/test players only (03b_absa_api.py --eval-players),
so it can give player profiles but not game profiles.

Usage: python 14_player_profile_compare.py <processed_dir> [--game q38]
Builds profile_player_kimi.parquet from absa_api_kimik3_players.parquet (+ _retry) when missing.
Writes player_profile_comparison.csv and player_profile_comparison_ci.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from absa_schema import ASPECTS, POLARITY

ap = argparse.ArgumentParser()
ap.add_argument("dir", type=Path)
ap.add_argument("--game", default="q38", help="tag of the fixed game profile")
a = ap.parse_args()
d, K = a.dir, 3
VERSIONS = {"Qwen3-8B": "full", "Qwen3.8-27B": "q38", "Kimi-K3": "kimi"}
SOURCES = ("all", "recommended", "not_recommended")


def build_kimi():
    x = pd.read_parquet(d / "absa_api_kimik3_players.parquet")
    retry = d / "absa_api_kimik3_players_retry.parquet"
    if retry.exists():  # reviews that failed in the main run and succeeded on retry
        r = pd.read_parquet(retry)
        x = pd.concat([x[~x.recommendationid.isin(r.recommendationid)], r], ignore_index=True)
    rv = pd.read_parquet(d / "reviews.parquet", columns=["recommendationid", "user", "voted_up"])
    x = x.merge(rv, on="recommendationid", validate="many_to_one")
    x["preference"] = x.polarity.map(POLARITY) * x.feature
    users = pd.concat([pd.read_parquet(d / f"{s}.parquet").user for s in ("val", "test")]).unique()
    u = x[x.user.isin(users)]
    p = pd.concat([sub.groupby(["user", "aspect"]).preference.agg(score="mean", n="size").reset_index().assign(source=src)
                   for src, sub in (("all", u), ("recommended", u[u.voted_up]), ("not_recommended", u[~u.voted_up]))])
    p.to_parquet(d / "profile_player_kimi.parquet", index=False)
    print(f"Kimi-K3: {len(x):,} opinions from {x.recommendationid.nunique():,} reviews")


if not (d / "profile_player_kimi.parquet").exists():
    build_kimi()

game = pd.read_parquet(d / f"profile_game_{a.game}.parquet")
game["score"] *= game.n / (game.n + K)
G = game.pivot(index="appid", columns="aspect", values="score").reindex(columns=ASPECTS).fillna(0)

players = {v: pd.read_parquet(d / f"profile_player_{t}.parquet") for v, t in VERSIONS.items()}
cov = []
for v, p in players.items():
    for src, g in p.groupby("source"):
        cov.append({"version": v, "source": src, "players": g.user.nunique(),
                    "aspects_per_player": round(len(g) / g.user.nunique(), 2), "from_one_review": round((g.n == 1).mean(), 3)})
print(pd.DataFrame(cov).to_string(index=False))

F, users = {}, {}
for s in ("val", "test"):
    z = np.load(d / f"sampled_{s}_matched.npz")
    F[s] = {k: z[k].astype(float) for k in ("hybrid", "review_qwen", "cross")}
    users[s] = z["user"]
    gi = G.index.get_indexer(z["appid"].ravel())
    gv = np.where(gi[:, None] >= 0, G.values[gi], np.nan)
    rep = np.repeat(z["user"], z["appid"].shape[1])
    for v, p in players.items():
        for src in SOURCES:
            P = p[p.source == src].pivot(index="user", columns="aspect", values="score").reindex(columns=ASPECTS).fillna(0)
            pi = P.index.get_indexer(rep)
            pv = np.where(pi[:, None] >= 0, P.values[pi], np.nan)
            F[s][f"{v}|{src}"] = np.where(np.isnan(pv[:, 0]) | np.isnan(gv[:, 0]), np.nan,
                                          np.nansum(pv * gv, 1)).reshape(z["appid"].shape)
# lists whose player has an all-review profile in every version: the fair comparison set
both = {s: np.all([np.isfinite(F[s][f"{v}|all"]).any(1) for v in VERSIONS], 0) for s in F}
print("lists whose player has a profile in all three versions:",
      {s: f"{m.mean():.3f} ({len(np.unique(users[s][m])):,} players)" for s, m in both.items()})


def zl(x):
    m = np.nanmean(x, 1, keepdims=True)
    with np.errstate(invalid="ignore"):
        return np.nan_to_num((x - m) / (np.nanstd(x, 1, keepdims=True) + 1e-9))


Z = {s: {k: zl(v) for k, v in f.items()} for s, f in F.items()}


def evaluate(s, score, mask=None):
    x = score + np.random.default_rng(1).uniform(0, 1e-6, score.shape)
    rank = (x[:, 1:] > x[:, :1]).sum(1)
    hr, nd = (rank < 10).astype(float), np.where(rank < 10, 1 / np.log2(rank + 2), 0)
    m = np.ones(len(rank), bool) if mask is None else mask
    g = pd.DataFrame({"u": users[s][m], "hr": hr[m], "nd": nd[m]}).groupby("u").mean()
    return g.hr.values, g.nd.values


GRID = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5]


def fit(cols):
    """weights for cols[1:] chosen on validation NDCG@10 (cols[0] has weight 1)."""
    best = (-1, [])
    grids = np.array(np.meshgrid(*[GRID] * (len(cols) - 1))).T.reshape(-1, len(cols) - 1) if len(cols) > 1 else [[]]
    for ws in grids:
        v = evaluate("val", Z["val"][cols[0]] + sum(w * Z["val"][k] for w, k in zip(ws, cols[1:])))[1].mean()
        if v > best[0]:
            best = (v, list(ws))
    return best


rows, per = [], {}
for v in VERSIONS:
    for name, cols in {"Aspect only": (f"{v}|all",),
                       "Base + aspect": ("hybrid", f"{v}|all"),
                       "Base + aspect (Recommended)": ("hybrid", f"{v}|recommended"),
                       "Base + aspect (Not Recommended)": ("hybrid", f"{v}|not_recommended"),
                       "Base + review + cross + aspect": ("hybrid", "review_qwen", "cross", f"{v}|all")}.items():
        vbest, ws = fit(cols)
        score = Z["test"][cols[0]] + sum(w * Z["test"][k] for w, k in zip(ws, cols[1:]))
        hr, nd = evaluate("test", score)
        hr_b, nd_b = evaluate("test", score, both["test"])
        per[(v, name)] = nd_b
        rows.append({"player_profile": v, "method": name, "weights": " ".join(f"{w:g}" for w in ws),
                     "val_ndcg@10": vbest, "test_ndcg@10": nd.mean(), "test_hr@10": hr.mean(),
                     "test_ndcg@10_common_players": nd_b.mean(), "test_hr@10_common_players": hr_b.mean()})
# references without aspects, on the same players
for name, cols in {"Base": ("hybrid",), "Base + review + cross": ("hybrid", "review_qwen", "cross")}.items():
    vbest, ws = fit(cols)
    score = Z["test"][cols[0]] + sum(w * Z["test"][k] for w, k in zip(ws, cols[1:]))
    hr, nd = evaluate("test", score)
    hr_b, nd_b = evaluate("test", score, both["test"])
    per[("none", name)] = nd_b
    rows.append({"player_profile": "none", "method": name, "weights": " ".join(f"{w:g}" for w in ws), "val_ndcg@10": vbest,
                 "test_ndcg@10": nd.mean(), "test_hr@10": hr.mean(),
                 "test_ndcg@10_common_players": nd_b.mean(), "test_hr@10_common_players": hr_b.mean()})
res = pd.DataFrame(rows).round(4)

n = len(next(iter(per.values())))
b = np.random.default_rng(0).integers(0, n, (2000, n))


def ci(x, y):
    q = (per[x] - per[y])[b].mean(1)
    return f"{(per[x] - per[y]).mean():+.4f} ({np.percentile(q, 2.5):+.4f} to {np.percentile(q, 97.5):+.4f})"


cis = []
for m, ref in (("Base + aspect", "Base"), ("Base + review + cross + aspect", "Base + review + cross")):
    for v in VERSIONS:
        cis.append({"comparison": f"{v}: {m} − {ref}", "ndcg@10_diff_95ci": ci((v, m), ("none", ref))})
    for x, y in (("Kimi-K3", "Qwen3.8-27B"), ("Kimi-K3", "Qwen3-8B"), ("Qwen3.8-27B", "Qwen3-8B")):
        cis.append({"comparison": f"{m}: {x} − {y}", "ndcg@10_diff_95ci": ci((x, m), (y, m))})
for v in VERSIONS:
    cis.append({"comparison": f"{v}: RQ2 Recommended − Not Recommended",
                "ndcg@10_diff_95ci": ci((v, "Base + aspect (Recommended)"), (v, "Base + aspect (Not Recommended)"))})
cis = pd.DataFrame(cis)
pd.set_option("display.width", 250)
print(f"game profile: {a.game}; test, common players = {n:,}")
print(res.to_string(index=False))
print(cis.to_string(index=False))
res.to_csv(d / "player_profile_comparison.csv", index=False)
cis.to_csv(d / "player_profile_comparison_ci.csv", index=False)
