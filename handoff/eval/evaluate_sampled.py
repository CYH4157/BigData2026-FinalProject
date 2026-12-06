"""Shared evaluation for Group 02: count-matched sampled reranking evaluation.

Every held-out positive (val 2,359 / test 4,249) is ranked against 99 unseen games with about the
same number of training reviews. Metrics: HR@10 and NDCG@10, averaged per player first.
Random guessing gives HR@10 = 0.10. Report it as "sampled evaluation"; it is not comparable with
full-ranking numbers.

1) Export the (user, appid) pairs your method must score:
     python evaluate_sampled.py export
   -> pairs_val.parquet, pairs_test.parquet (columns user, appid)

2) Score every pair with your method, save parquet files with columns user, appid, score
   (higher = more likely to be liked). Pairs you cannot score may be left out: they count as average.

3) Evaluate:
     python evaluate_sampled.py score --val my_val.parquet --test my_test.parquet
   Prints your method alone, your method fused with Base, and fused with the current best.
   --aspect full (default, Qwen3-8B profiles) or --aspect q38 (Qwen3.8-27B profiles) picks which
   aspect feature the "current best" uses; both versions are always printed for reference.
   Fusion weights are chosen on validation NDCG@10 only, then applied once to test.
   The 95% CI is a paired bootstrap over test players.

Needs numpy and pandas. Files: sampled_val_matched.npz, sampled_test_matched.npz (same folder).
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)  # lists where a feature is all missing
HERE = Path(__file__).resolve().parent
GRID = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5]
# current best from the team's experiments (weights chosen on validation), one per aspect-profile version
BESTS = {"full": {"hybrid": 1.0, "review_qwen": 1.5, "cross": 0.5, "aspect": 0.5},          # Qwen3-8B
         "q38": {"hybrid": 1.0, "review_qwen": 1.0, "cross": 0.3, "aspect_q38": 0.75}}   # Qwen3.8-27B
BEST_NAME = "Current best (Base + review emb + cross-encoder + aspect)"


def load(split):
    z = np.load(HERE / f"sampled_{split}_matched.npz")
    return z["user"], z["appid"], {k: z[k].astype(float) for k in z.files if k not in ("user", "appid")}


def zl(x):
    """z-score within each list; missing values become 0 (the list average)."""
    m = np.nanmean(x, 1, keepdims=True)
    with np.errstate(invalid="ignore"):
        return np.nan_to_num((x - m) / (np.nanstd(x, 1, keepdims=True) + 1e-9))


def evaluate(users, score):
    """Column 0 is the positive. Ties broken at random; averaged per player first."""
    x = score + np.random.default_rng(1).uniform(0, 1e-6, score.shape)
    rank = (x[:, 1:] > x[:, :1]).sum(1)
    hr = (rank < 10).astype(float)
    nd = np.where(rank < 10, 1 / np.log2(rank + 2), 0)
    g = pd.DataFrame({"u": users, "hr": hr, "nd": nd}).groupby("u").mean()
    return g.hr.values, g.nd.values


def attach(users, apps, path):
    s = pd.read_parquet(path)[["user", "appid", "score"]].drop_duplicates(["user", "appid"])
    key = pd.MultiIndex.from_arrays([np.repeat(users, apps.shape[1]), apps.ravel()])
    v = s.set_index(["user", "appid"]).score.reindex(key).to_numpy(float).reshape(apps.shape)
    print(f"  {Path(path).name}: {np.isfinite(v).mean():.1%} of pairs scored")
    return v


def combo(Z, weights):
    return sum(w * Z[k] for k, w in weights.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["export", "score", "baselines"])
    ap.add_argument("--val")
    ap.add_argument("--test")
    ap.add_argument("--aspect", choices=["full", "q38"], default="full",
                    help="aspect profiles behind the current best: full = Qwen3-8B, q38 = Qwen3.8-27B")
    a = ap.parse_args()

    data = {s: load(s) for s in ("val", "test")}
    if a.mode == "export":
        for s, (u, apps, _) in data.items():
            pairs = pd.DataFrame({"user": np.repeat(u, apps.shape[1]), "appid": apps.ravel()}).drop_duplicates()
            pairs.to_parquet(f"pairs_{s}.parquet", index=False)
            print(f"pairs_{s}.parquet: {len(pairs):,} pairs")
        return

    Z = {s: {k: zl(v) for k, v in f.items()} for s, (_, _, f) in data.items()}
    rows, per = [], {}

    def add(name, wv, wt=None):
        hr, nd = evaluate(data["test"][0], combo(Z["test"], wt or wv))
        vnd = evaluate(data["val"][0], combo(Z["val"], wv))[1].mean()
        per[name] = nd
        rows.append({"method": name, "val_ndcg@10": vnd, "test_ndcg@10": nd.mean(), "test_hr@10": hr.mean()})

    add("Base (hybrid CF + semantic)", {"hybrid": 1})
    other = "q38" if a.aspect == "full" else "full"
    label = {"full": "Qwen3-8B", "q38": "Qwen3.8-27B"}
    add(f"Best with {label[other]} aspect (reference)", BESTS[other])
    BEST = BESTS[a.aspect]
    add(BEST_NAME, BEST)

    if a.mode == "score":
        assert a.val and a.test, "give both --val and --test score files"
        for s, path in (("val", a.val), ("test", a.test)):
            Z[s]["yours"] = zl(attach(data[s][0], data[s][1], path))
        add("Yours alone", {"yours": 1})
        for name, base in (("Base + yours", {"hybrid": 1}), ("Current best + yours", BEST)):
            top = max(GRID, key=lambda w: evaluate(data["val"][0], combo(Z["val"], {**base, "yours": w}))[1].mean())
            add(f"{name} (weight {top:g})", {**base, "yours": top})

    res = pd.DataFrame(rows)
    b = np.random.default_rng(0).integers(0, len(per["Base (hybrid CF + semantic)"]), (2000, len(per["Base (hybrid CF + semantic)"])))
    for ref in ("Base (hybrid CF + semantic)", BEST_NAME):
        short = "base" if ref.startswith("Base") else "best"
        res[f"ndcg_vs_{short}_95ci"] = [
            "" if k == ref else f"{np.percentile((per[k] - per[ref])[b].mean(1), 2.5):+.4f} to "
                                f"{np.percentile((per[k] - per[ref])[b].mean(1), 97.5):+.4f}" for k in res.method]
    pd.set_option("display.width", 200)
    print(f"aspect profiles in the current best: {label[a.aspect]}")
    print(f"test: {len(data['test'][0]):,} positives, {len(per['Base (hybrid CF + semantic)']):,} players; random HR@10 = 0.10")
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
