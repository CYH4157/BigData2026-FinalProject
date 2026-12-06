"""Task 3: Basic CF, semantic retrieval and their hybrid (slide 9, Exp. 3).

Every choice (hyperparameters, embedding model, fusion weight) is made on validation
Recall@100; the test set is scored once with the chosen settings.

Usage: CUDA_VISIBLE_DEVICES=1 python 07_retrieval.py <processed_dir> <tag> [<tag> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

d, tags = Path(sys.argv[1]), sys.argv[2:]
K = 100
dev = "cuda"
torch.manual_seed(0)

items = pd.read_parquet(d / "items.parquet")
iid = pd.Series(np.arange(len(items)), index=items.appid)
r = pd.read_parquet(d / "reviews.parquet", columns=["user", "appid", "voted_up", "split"])
r = r[r.appid.isin(items.appid)]
r["i"] = iid[r.appid].values
pos = r[(r.split == "train") & r.voted_up]
users = pd.Index(pos.user.unique())
X = sp.csr_matrix((np.ones(len(pos), np.float32), (users.get_indexer(pos.user), pos.i)), (len(users), len(items)))


class Split:
    def __init__(self, name, seen_splits):
        t = pd.read_parquet(d / f"{name}.parquet")
        self.users = np.sort(t.user.unique())
        self.H = X[users.get_indexer(self.users)]
        row = pd.Series(np.arange(len(self.users)), index=self.users)
        self.truth = [set() for _ in self.users]
        for u, a in zip(row[t.user].values, iid[t.appid].values):
            self.truth[u].add(int(a))
        s = r[r.split.isin(seen_splits) & r.user.isin(self.users)]
        self.seen = (torch.tensor(row[s.user].values), torch.tensor(s.i.values))

    def top(self, S, k=K):
        S = S.clone()
        S[self.seen[0].to(dev), self.seen[1].to(dev)] = -torch.inf
        return S.topk(k, dim=1)

    def recall(self, S):
        idx = self.top(S).indices.cpu().numpy()
        return float(np.mean([len(t & set(x)) / len(t) for t, x in zip(self.truth, idx.tolist())]))


val, test = Split("val", ["train"]), Split("test", ["train", "val"])
D = lambda m: torch.tensor(m.toarray(), device=dev)


# ------------------------------------------------------------ CF 1: item-item cosine
def itemknn(beta):
    """Users with long histories count less (weight n^-beta)."""
    n = np.asarray(X.sum(1)).ravel()
    W = sp.diags(n ** (-beta / 2)) @ X
    norm = np.sqrt(np.asarray(W.multiply(W).sum(0)).ravel()) + 1e-9
    W = (W @ sp.diags(1 / norm)).tocsr()
    S = (W.T @ W).tocsr()
    S.setdiag(0)
    return S


# ------------------------------------------------------------ CF 2: implicit ALS
def als_side(Y, indptr, indices, reg, alpha):
    f = Y.shape[1]
    G = Y.T @ Y + reg * torch.eye(f, device=dev)
    n = np.diff(indptr)
    out = torch.zeros(len(n), f, device=dev)
    order = np.argsort(n)
    order = order[n[order] > 0]
    b = 0
    while b < len(order):
        size = 8192
        while size > 1 and size * n[order[min(b + size, len(order)) - 1]] > 400_000:
            size //= 2
        rows = order[b:b + size]
        b += size
        L = n[rows].max()
        pad = np.zeros((len(rows), L), np.int64)
        mask = np.arange(L)[None] < n[rows][:, None]
        pad[mask] = np.concatenate([indices[indptr[q]:indptr[q + 1]] for q in rows])
        V = Y[torch.tensor(pad, device=dev)] * torch.tensor(mask, device=dev)[..., None]
        A = G + alpha * V.transpose(1, 2) @ V
        out[torch.tensor(rows, device=dev)] = torch.linalg.solve(A, (1 + alpha) * V.sum(1))
    return out


def als(f, reg, alpha, iters=12):
    keep = np.diff(X.indptr) >= 2                       # single-review users carry no co-preference
    U, T = X[keep].tocsr(), X[keep].T.tocsr()
    I = torch.randn(X.shape[1], f, device=dev) * 0.01
    for _ in range(iters):
        P = als_side(I, U.indptr, U.indices, reg, alpha)
        I = als_side(P, T.indptr, T.indices, reg, alpha)
    return I


def als_users(I, H, reg, alpha):
    return als_side(I, H.indptr, H.indices, reg, alpha)


# ------------------------------------------------------------ semantic
def semantic(E, H, mode):
    Hd = D(H)
    if mode == "mean":
        return torch.nn.functional.normalize(Hd @ E, dim=1) @ E.T
    out = []
    for q in range(H.shape[0]):                          # closest liked game
        out.append((E[torch.tensor(H[q].indices, device=dev).long()] @ E.T).max(0).values)
    return torch.stack(out)


z = lambda S: (S - S.mean(1, keepdim=True)) / (S.std(1, keepdim=True) + 1e-9)


def rrf(S, sp_, k=60):
    """Reciprocal-rank score over each user's top 1000."""
    t = sp_.top(S, 1000)
    out = torch.zeros_like(S)
    rank = torch.arange(1000, device=dev, dtype=S.dtype).expand(len(S), -1)
    ok = torch.isfinite(t.values) & (t.values > S.min(1, keepdim=True).values)
    return out.scatter(1, t.indices, ok / (k + rank + 1))


log, best = [], {}


def consider(group, name, val_scores, build_test):
    v = val.recall(val_scores)
    log.append({"group": group, "setting": name, "val_recall@100": round(v, 4)})
    print(group, name, round(v, 4), flush=True)
    if v > best.get(group, (-1,))[0]:
        best[group] = (v, name, val_scores.cpu(), build_test)


pop = torch.tensor(np.asarray(X.sum(0)).ravel(), device=dev)
consider("Popularity", "count", pop.expand(len(val.users), -1), lambda: pop.expand(len(test.users), -1))
for beta in (0, 0.5, 1):
    S = itemknn(beta)
    consider("CF", f"ItemKNN beta={beta}", D(val.H @ S), lambda S=S: D(test.H @ S))
als_best = -1
for f, reg, alpha in ((64, 1, 10), (128, 1, 10), (128, 10, 10), (128, 1, 40), (256, 10, 40)):
    I = als(f, reg, alpha)
    sv = als_users(I, val.H, reg, alpha) @ I.T
    if val.recall(sv) > als_best:
        als_best = val.recall(sv)
        np.save(d / "cf_item_embeddings.npy", I.cpu().numpy())
        eu = np.sort(np.union1d(val.users, test.users))
        np.savez(d / "cf_user_embeddings.npz", user=eu,
                 emb=als_users(I, X[users.get_indexer(eu)], reg, alpha).cpu().numpy())
    consider("CF", f"ALS f={f} reg={reg} alpha={alpha}", sv,
             lambda I=I, reg=reg, alpha=alpha: als_users(I, test.H, reg, alpha) @ I.T)
for tag in tags:
    E = torch.nn.functional.normalize(torch.tensor(np.load(d / f"emb_items_{tag}.npy"), device=dev).float(), dim=1)
    for mode in ("mean", "max"):
        consider("Semantic", f"{tag} {mode}", semantic(E, val.H, mode), lambda E=E, mode=mode: semantic(E, test.H, mode))

cv, sv = best["CF"][2].to(dev), best["Semantic"][2].to(dev)
ct, st = best["CF"][3](), best["Semantic"][3]()
for w in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
    consider("Hybrid", f"z-score, CF weight {w}", w * z(cv) + (1 - w) * z(sv), lambda w=w: w * z(ct) + (1 - w) * z(st))
    consider("Hybrid", f"RRF, CF weight {w}", w * rrf(cv, val) + (1 - w) * rrf(sv, val) + 1e-6 * z(sv),
             lambda w=w: w * rrf(ct, test) + (1 - w) * rrf(st, test) + 1e-6 * z(st))

rows, per_user = [], {}
for g in ("Popularity", "CF", "Semantic", "Hybrid"):
    S = best[g][3]()
    idx = test.top(S).indices.cpu().numpy()
    per_user[g] = np.array([len(t & set(x)) / len(t) for t, x in zip(test.truth, idx.tolist())])
    rows.append({"method": g, "chosen_on_val": best[g][1], "val_recall@100": round(best[g][0], 4),
                 "test_recall@100": round(per_user[g].mean(), 4)})
res = pd.DataFrame(rows)
rng = np.random.default_rng(0)
B = rng.integers(0, len(test.users), (2000, len(test.users)))
for g in ("CF", "Semantic"):
    diff = (per_user["Hybrid"] - per_user[g])[B].mean(1)
    print(f"Hybrid - {g}: {per_user['Hybrid'].mean() - per_user[g].mean():+.4f}  95% CI [{np.percentile(diff, 2.5):+.4f}, {np.percentile(diff, 97.5):+.4f}]")
print(res.to_string(index=False))
res.to_csv(d / "retrieval_results.csv", index=False)
pd.DataFrame(log).to_csv(d / "retrieval_val_search.csv", index=False)

for name, sp_, S, c, s in (("val", val, best["Hybrid"][2].to(dev), cv, sv), ("test", test, best["Hybrid"][3](), ct, st)):
    t = sp_.top(S)
    ix = t.indices
    u = np.repeat(sp_.users, K)
    flat = ix.cpu().numpy().ravel()
    pd.DataFrame({"user": u, "appid": items.appid.values[flat], "rank": np.tile(np.arange(1, K + 1), len(sp_.users)),
                  "hybrid": t.values.cpu().numpy().ravel(), "cf": z(c).gather(1, ix).cpu().numpy().ravel(),
                  "semantic": z(s).gather(1, ix).cpu().numpy().ravel(),
                  "relevant": [int(a) in sp_.truth[q // K] for q, a in enumerate(flat)]}
                 ).to_parquet(d / f"candidates_{name}.parquet", index=False)
(d / "retrieval_best.json").write_text(json.dumps({g: best[g][1] for g in best}, indent=2))
