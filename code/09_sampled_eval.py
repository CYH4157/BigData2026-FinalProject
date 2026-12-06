"""Sampled reranking evaluation: each held-out positive against 99 random unseen games.

Used because only ~6% of test players have any positive inside the retrieved Top-100.
Report it as "sampled evaluation": the numbers are NOT comparable with full-ranking metrics.
Random guessing gives HR@10 = 0.10.

With --matched, the 99 games have about as many training reviews as the positive, so a method
cannot score by simply preferring games with more sampled reviews.

Usage: CUDA_VISIBLE_DEVICES=1 python 09_sampled_eval.py <processed_dir> [--matched]
"""
import re
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import CrossEncoder

d = Path(sys.argv[1])
TAGS, NEG = ["bge", "qwen"], 99
MATCHED = "--matched" in sys.argv
SUF = "_matched" if MATCHED else ""
norm = torch.nn.functional.normalize
items = pd.read_parquet(d / "items.parquet").reset_index(drop=True)
iid = pd.Series(items.index, index=items.appid)
r = pd.read_parquet(d / "reviews.parquet", columns=["user", "appid", "voted_up", "split", "timestamp_updated"])
r = r[r.appid.isin(items.appid)]
r["i"] = iid[r.appid].values
pos = r[(r.split == "train") & r.voted_up]
count = np.bincount(pos.i, minlength=len(items))

# ------------------------------------------------------------ sampled lists (column 0 = positive)
rng = np.random.default_rng(42)
by_count = np.argsort(count + rng.random(len(count)), kind="stable")   # random order within equal counts
place = np.argsort(by_count)


def pool(a):
    """Every game, or the 600 games closest in review count to game a."""
    if not MATCHED:
        return len(items)
    lo = min(max(place[a] - 300, 0), len(items) - 601)
    q = by_count[lo:lo + 601]
    return q[q != a]


L = {}
for s in ("val", "test"):
    t = pd.read_parquet(d / f"{s}.parquet").sort_values(["user", "appid"])
    known = r[r.user.isin(t.user)].groupby("user").i.agg(set)          # anything the player ever reviewed
    rows = np.empty((len(t), NEG + 1), np.int64)
    for k, (u, a) in enumerate(zip(t.user, iid[t.appid].values)):
        neg = [x for x in rng.choice(pool(a), NEG + 60, replace=False) if x not in known[u]][:NEG]
        assert len(neg) == NEG
        rows[k] = [a, *neg]
    L[s] = (t.user.values, rows)

# ------------------------------------------------------------ scores
best = json.loads((d / "retrieval_best.json").read_text())
w = float(re.fullmatch(r"z-score, CF weight ([\d.]+)", best["Hybrid"])[1])
stag, mode = best["Semantic"].split()
assert best["CF"].startswith("ALS") and mode == "max", best
I = torch.tensor(np.load(d / "cf_item_embeddings.npy"), device="cuda")
cu = np.load(d / "cf_user_embeddings.npz")
urow = pd.Series(np.arange(len(cu["user"])), index=cu["user"])
Uf = torch.tensor(cu["emb"], device="cuda")
E = norm(torch.tensor(np.load(d / f"emb_items_{stag}.npy"), device="cuda").float(), dim=1)
hist = pos[pos.user.isin(cu["user"])].groupby("user").i.agg(list)
z1 = lambda v: (v - v.mean()) / (v.std() + 1e-9)

F = {s: {} for s in L}
for s, (us, rows) in L.items():
    out = {k: np.empty(rows.shape) for k in ("cf", "semantic", "hybrid")}
    for u in np.unique(us):
        m = np.flatnonzero(us == u)
        c = z1(I @ Uf[urow[u]])
        q = z1((E[torch.tensor(hist[u], device="cuda")] @ E.T).max(0).values)
        ix = torch.tensor(rows[m], device="cuda")
        for k, v in (("cf", c), ("semantic", q), ("hybrid", w * c + (1 - w) * q)):
            out[k][m] = v[ix].cpu().numpy()
    F[s].update(out, count=count[rows].astype(float))

idx = pd.read_parquet(d / "emb_reviews_index.parquet")
keep = np.flatnonzero(idx.voted_up.values)
for tag in TAGS:
    R = torch.tensor(np.load(d / f"emb_reviews_{tag}.npy")[keep], device="cuda").float()

    def profile(keys):
        code, uniq = pd.factorize(keys)
        P = torch.zeros(len(uniq), R.shape[1], device="cuda").index_add_(0, torch.tensor(code, device="cuda"), R)
        return pd.Index(uniq), norm(P, dim=1)

    gi, G = profile(iid[idx.appid.values[keep]].values)
    ui, U = profile(idx.user.values[keep])
    for s, (us, rows) in L.items():
        a, b = gi.get_indexer(rows.ravel()), ui.get_indexer(np.repeat(us, NEG + 1))
        ok = (a >= 0) & (b >= 0)
        v = np.full(rows.size, np.nan)
        for q in np.array_split(np.flatnonzero(ok), 20):
            v[q] = (G[torch.tensor(a[q], device="cuda")] * U[torch.tensor(b[q], device="cuda")]).sum(1).cpu().numpy()
        F[s][f"review_{tag}"] = v.reshape(rows.shape)
    del R, G, U

recent = pos.sort_values("timestamp_updated", ascending=False)
recent = recent[recent.user.isin(cu["user"])].groupby("user").head(5)
query = ("A player who likes: " + recent.i.map(items.text).str.slice(0, 200)).groupby(recent.user).agg(" | ".join)
doc = items.text.str.slice(0, 400).values
ce = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512, model_kwargs={"dtype": torch.float16})
for s, (us, rows) in L.items():
    pairs = list(zip(np.repeat(query[us].values, NEG + 1), doc[rows.ravel()]))
    F[s]["cross"] = np.asarray(ce.predict(pairs, batch_size=256, show_progress_bar=False), dtype=float).reshape(rows.shape)
    print("cross-encoder", s, len(pairs), flush=True)
for s, (us, rows) in L.items():
    np.savez_compressed(d / f"sampled_{s}{SUF}.npz", user=us, appid=items.appid.values[rows], **F[s])

# ------------------------------------------------------------ evaluation


def zl(x):
    m = np.nanmean(x, 1, keepdims=True)
    return np.nan_to_num((x - m) / (np.nanstd(x, 1, keepdims=True) + 1e-9))


Z = {s: {k: zl(v) for k, v in f.items()} for s, f in F.items()}


def evaluate(s, score):
    """Ties broken at random; averaged per player first, so heavy reviewers do not dominate."""
    x = score + np.random.default_rng(1).uniform(0, 1e-6, score.shape)
    rank = (x[:, 1:] > x[:, :1]).sum(1)
    hr = (rank < 10).astype(float)
    nd = np.where(rank < 10, 1 / np.log2(rank + 2), 0)
    g = pd.DataFrame({"u": L[s][0], "hr": hr, "nd": nd}).groupby("u").mean()
    return g.hr.values, g.nd.values


grid = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8]
rev = [f"review_{t}" for t in TAGS]
options = {"Review count only (sanity check)": [("count",)], "CF": [("cf",)], "Semantic": [("semantic",)],
           "Base (hybrid)": [("hybrid",)], "Base + review embedding": [("hybrid", v) for v in rev],
           "Base + cross-encoder": [("hybrid", "cross")], "Base + both": [("hybrid", v, "cross") for v in rev]}
rows, per = [], {}
for name, combos in options.items():
    top = (-1,)
    for c in combos:
        for ws in np.array(np.meshgrid(*[grid] * (len(c) - 1))).T.reshape(-1, len(c) - 1) if len(c) > 1 else [[]]:
            sc = Z["val"][c[0]] + sum(a * Z["val"][k] for a, k in zip(ws, c[1:]))
            v = evaluate("val", sc)[1].mean()
            if v > top[0]:
                top = (v, c, list(ws))
    _, c, ws = top
    hr, nd = evaluate("test", Z["test"][c[0]] + sum(a * Z["test"][k] for a, k in zip(ws, c[1:])))
    per[name] = nd
    rows.append({"method": name, "weights": " ".join(f"{k}*{a:g}" for a, k in zip(ws, c[1:])),
                 "val_ndcg@10": top[0], "test_ndcg@10": nd.mean(), "test_hr@10": hr.mean()})
res = pd.DataFrame(rows).round(4)
b = np.random.default_rng(0).integers(0, len(per["CF"]), (2000, len(per["CF"])))
for k in per:
    q = (per[k] - per["Base (hybrid)"])[b].mean(1)
    res.loc[res.method == k, "ndcg_diff_vs_base_95ci"] = f"{np.percentile(q, 2.5):+.4f} to {np.percentile(q, 97.5):+.4f}"
print(f"positives: val {len(L['val'][0])}, test {len(L['test'][0])}; players in test {len(per['CF'])}")
print(res.to_string(index=False))
res.to_csv(d / f"sampled_results{SUF}.csv", index=False)
