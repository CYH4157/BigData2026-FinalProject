"""Trace one test list by hand: print the inputs of the aspect score and recompute it.
Run from code/:  python trace_example.py   (needs ../handoff/absa and ../handoff/eval)"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
H = Path("../handoff")
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 60)
ASP = ["story","gameplay","difficulty","graphics","audio","controls","content","performance","price","multiplayer","atmosphere"]
x = pd.read_parquet(H/"absa/absa_llm_full.parquet")
print("== absa_llm_full:", x.shape, list(x.columns))
rid = x[(x.aspect=="difficulty")].groupby("recommendationid").size().index[0]
ex = x[x.recommendationid.isin(x[x.aspect=="difficulty"].recommendationid.unique()[:400])]
ex = ex.groupby("recommendationid").filter(lambda g: len(g) >= 3).head(4)
print(ex.to_string(index=False))
z = np.load(H/"eval/sampled_test_matched.npz"); print("== npz keys", z.files, z["appid"].shape)
def zl(v):
    m=np.nanmean(v,1,keepdims=True); return np.nan_to_num((v-m)/(np.nanstd(v,1,keepdims=True)+1e-9))
hyb, asp = z["hybrid"].astype(float), z["aspect"].astype(float)
Zh, Za = zl(hyb), zl(asp)
def rank(s): return (s[:,1:] > s[:,:1]).sum(1)
r0, r1 = rank(Zh), rank(Zh + 0.5*Za)
k = np.flatnonzero((r0 >= 15) & (r1 < 5) & np.isfinite(asp[:,0]))[0]
u, g = z["user"][k], z["appid"][k,0]
print(f"== row {k}: user {u}, positive appid {g}; rank Base {r0[k]} -> Base+0.5*aspect {r1[k]}")
print(f"positive: hybrid raw {hyb[k,0]:.3f} z {Zh[k,0]:+.2f} | aspect raw {asp[k,0]:.3f} z {Za[k,0]:+.2f}")
print(f"list means: hybrid {hyb[k].mean():.3f} sd {hyb[k].std():.3f} | aspect {np.nanmean(asp[k]):.3f} sd {np.nanstd(asp[k]):.3f}, missing {np.isnan(asp[k]).sum()}")
P = pd.read_parquet(H/"absa/profile_player_full.parquet"); P = P[(P.user==u)&(P.source=="all")]
G = pd.read_parquet(H/"absa/profile_game_full.parquet"); G = G[G.appid==g].copy()
G["shrunk"] = G.score*G.n/(G.n+3)
m = P.merge(G[["aspect","score","n","shrunk"]], on="aspect", how="outer", suffixes=("_player","_game")).fillna(0)
m["product"] = m.score_player*m.shrunk
print(m.round(3).to_string(index=False)); print("sum =", round(m["product"].sum(),4), " (npz value", round(asp[k,0],4), ")")
