"""Compare AlphaFree (several seeds) with CF / Semantic / Hybrid on test Recall@100.

Needs retrieval_per_user_test.npz from 07b_retrieval_per_user.py, and AlphaFree run
folders that contain alphafree_candidates_test.parquet and alphafree_results.csv.
Bootstrap is the same as in 07_retrieval.py: 2,000 resamples of test players, rng seed 0.

Usage: python 17_alphafree_compare.py <processed_dir> <alphafree_weights_dir> <out_csv>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

d, wdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ref = np.load(d / "retrieval_per_user_test.npz")
users, n_truth = ref["users"], ref["n_truth"]
base = {g: ref[g] for g in ("CF", "Semantic", "Hybrid")}

runs, info = {}, {}
for run in sorted(wdir.glob("*")):
    f = run / "alphafree_candidates_test.parquet"
    if "smoke" in run.name or not f.exists():
        continue
    seed = run.name.split("seed=")[1].split("_")[0]
    c = pd.read_parquet(f)
    hits = c.groupby("user").relevant.sum().reindex(users)
    assert hits.notna().all(), f"{run.name}: candidate users differ from the test players"
    runs[f"seed {seed}"] = hits.values / n_truth
    r = pd.read_csv(run / "alphafree_results.csv").iloc[-1]
    info[f"seed {seed}"] = {"best_epoch": int(r.best_epoch), "val_recall@100": round(r["val_recall@100"], 4)}

rng = np.random.default_rng(0)
B = rng.integers(0, len(users), (2000, len(users)))


def ci(a, b):
    diff = (a - b)[B].mean(1)
    return f"{a.mean() - b.mean():+.4f} [{np.percentile(diff, 2.5):+.4f}, {np.percentile(diff, 97.5):+.4f}]"


rows = []
for name, pu in list(runs.items()) + [("AlphaFree, mean of seeds", np.mean(list(runs.values()), axis=0))]:
    rows.append({"run": name, **info.get(name, {}), "test_recall@100": round(pu.mean(), 4),
                 **{f"minus {g} (95% CI)": ci(pu, base[g]) for g in base}})
for g in base:
    rows.append({"run": g, "test_recall@100": round(base[g].mean(), 4)})
res = pd.DataFrame(rows)
print(res.to_string(index=False))
vals = np.array([pu.mean() for pu in runs.values()])
print(f"\nAlphaFree over {len(vals)} seeds: mean {vals.mean():.4f}, sd {vals.std(ddof=1):.4f}, "
      f"min {vals.min():.4f}, max {vals.max():.4f}")
res.to_csv(out, index=False)
