"""Task 3: first reranking test on the hybrid Top-100 candidates.

Signals: hybrid score (Base), review-embedding match, off-the-shelf cross-encoder.
Weights are chosen on validation NDCG@10; test is scored once.

Usage: CUDA_VISIBLE_DEVICES=1 python 08_rerank.py <processed_dir> <tag> [<tag> ...]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import CrossEncoder

d, tags = Path(sys.argv[1]), sys.argv[2:]
RERANKER = "BAAI/bge-reranker-v2-m3"
items = pd.read_parquet(d / "items.parquet").set_index("appid")
cand = {s: pd.read_parquet(d / f"candidates_{s}.parquet") for s in ("val", "test")}
n_true = {s: pd.read_parquet(d / f"{s}.parquet").groupby("user").size() for s in cand}

# --- review-embedding match: player's own Recommended reviews vs the game's Recommended reviews
idx = pd.read_parquet(d / "emb_reviews_index.parquet")
keep = np.flatnonzero(idx.voted_up.values)
for tag in tags:
    E = torch.tensor(np.load(d / f"emb_reviews_{tag}.npy")[keep], device="cuda").float()

    def profile(keys):
        code, uniq = pd.factorize(keys)
        P = torch.zeros(len(uniq), E.shape[1], device="cuda").index_add_(0, torch.tensor(code, device="cuda"), E)
        return pd.Index(uniq), torch.nn.functional.normalize(P, dim=1)

    gi, G = profile(idx.appid.values[keep])
    ui, U = profile(idx.user.values[keep])
    for c in cand.values():
        a, b = gi.get_indexer(c.appid), ui.get_indexer(c.user)
        ok = (a >= 0) & (b >= 0)
        s = np.full(len(c), np.nan, np.float32)
        s[ok] = (G[torch.tensor(a[ok], device="cuda")] * U[torch.tensor(b[ok], device="cuda")]).sum(1).cpu().numpy()
        c[f"review_{tag}"] = s
        print(f"review_{tag} coverage {ok.mean():.3f}")
    del E, G, U

# --- cross-encoder: text of the player's most recent liked games vs the candidate's description
r = pd.read_parquet(d / "reviews.parquet", columns=["user", "appid", "voted_up", "split", "timestamp_updated"])
r = r[(r.split == "train") & r.voted_up & r.appid.isin(items.index)].sort_values("timestamp_updated", ascending=False)
wanted = set().union(*(c.user for c in cand.values()))
r = r[r.user.isin(wanted)].groupby("user").head(5)
query = ("A player who likes: " + r.appid.map(items.text).str.slice(0, 200)).groupby(r.user).agg(" | ".join)
ce = CrossEncoder(RERANKER, max_length=512, model_kwargs={"dtype": torch.float16})
for s, c in cand.items():
    t0 = time.time()
    pairs = list(zip(c.user.map(query), c.appid.map(items.text).str.slice(0, 400)))
    c["cross"] = ce.predict(pairs, batch_size=256, show_progress_bar=False)
    print(f"cross-encoder {s}: {len(c)} pairs, {1000 * (time.time() - t0) / c.user.nunique():.0f} ms per player", flush=True)


def z(c, col):
    g = c.groupby("user")[col]
    return ((c[col] - g.transform("mean")) / (g.transform("std") + 1e-9)).fillna(0).values


DISC = 1 / np.log2(np.arange(2, 12))


def evaluate(split, score):
    """Per-player NDCG@10 and Recall@10. Positives missed by stage 1 still count in the denominator."""
    c = cand[split]
    n = len(c) // 100
    top = np.argsort(-score.reshape(n, 100), axis=1, kind="stable")[:, :10]
    hit = np.take_along_axis(c.relevant.values.reshape(n, 100), top, 1)
    total = n_true[split][c.user.values[::100]].values
    ideal = np.array([DISC[:min(t, 10)].sum() for t in total])
    return (hit * DISC).sum(1) / ideal, hit.sum(1) / total


Z = {s: {k: z(c, k) for k in ["hybrid", "cross"] + [f"review_{t}" for t in tags]} for s, c in cand.items()}
grid = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3]
options = {"Base (hybrid order)": [(None, None)],
           "+ Review embedding": [(f"review_{t}", None) for t in tags],
           "+ Cross-encoder": [(None, "cross")],
           "+ Both": [(f"review_{t}", "cross") for t in tags]}


def score(split, rv, cr, a, b):
    q = Z[split]
    return q["hybrid"] + (a * q[rv] if rv else 0) + (b * q[cr] if cr else 0)


rows, per = [], {}
for name, combos in options.items():
    best = max(((evaluate("val", score("val", rv, cr, a, b))[0].mean(), rv, cr, a, b)
                for rv, cr in combos for a in (grid if rv else [0]) for b in (grid if cr else [0])), key=lambda x: x[0])
    nd, rc = evaluate("test", score("test", *best[1:]))
    per[name] = nd
    rows.append({"method": name, "setting": f"{best[1] or '-'}*{best[3]} {best[2] or '-'}*{best[4]}",
                 "val_ndcg@10": best[0], "test_ndcg@10": nd.mean(), "test_recall@10": rc.mean()})
nd, rc = evaluate("test", Z["test"]["cross"])
rows.append({"method": "Cross-encoder alone", "setting": "", "val_ndcg@10": evaluate("val", Z["val"]["cross"])[0].mean(),
             "test_ndcg@10": nd.mean(), "test_recall@10": rc.mean()})
res = pd.DataFrame(rows).round(4)
print(res.to_string(index=False))
res.to_csv(d / "rerank_results.csv", index=False)
rng = np.random.default_rng(0)
base = per["Base (hybrid order)"]
B = rng.integers(0, len(base), (2000, len(base)))
for k, v in per.items():
    if v is not base:
        q = (v - base)[B].mean(1)
        print(f"{k} - Base: {np.mean(v - base):+.4f}  95% CI [{np.percentile(q, 2.5):+.4f}, {np.percentile(q, 97.5):+.4f}]")
for s, c in cand.items():
    c.to_parquet(d / f"candidates_{s}_scored.parquet", index=False)
