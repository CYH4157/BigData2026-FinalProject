"""Step through 12_aspect_rerank.py on the real sampled lists, then follow one validation row.

Run:  python code/trace/t5_rank.py      (about a minute: 12 runs its full weight search)
"""
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from grab import ROOT, find, step, title  # noqa: E402
from absa_schema import ASPECTS

pd.set_option("display.width", 220)
USER, BAD = 76561197966499953, 76561198037932769       # aspect helps / aspect hurts
d = Path(tempfile.mkdtemp())
for f in ["absa/profile_game_full.parquet", "absa/profile_player_full.parquet",
          "eval/sampled_val_matched.npz", "eval/sampled_test_matched.npz"]:
    shutil.copy(find(f.split("/")[1]), d)

title("12_aspect_rerank.py")
e = step("12_aspect_rerank.py", [d], {
    25: lambda e: print("game score after shrinking: n=1 keeps 25%, n=3 50%, n=12 80%; rows", len(e["game"])),
    26: lambda e: print("G = game x aspect matrix:", e["G"].shape, "(missing aspect -> 0)"),
    27: lambda e: print("player rows:", len(e["player"]), "sources", e["player"].source.unique().tolist()),
    46: lambda e: print("F['val'] keys:", list(e["F"]["val"].keys()), "\nshape of each:", e["F"]["val"]["hybrid"].shape),
    54: lambda e: print("Z = per-list z-scores of every feature"),
    89: lambda e: print("weight search done"),
})
F, Z, G, player, users, evaluate, zl = (e[k] for k in ("F", "Z", "G", "player", "users", "evaluate", "zl"))
z = np.load(d / "sampled_val_matched.npz")

for who, label in ((USER, "aspect helps"), (BAD, "aspect hurts")):
    k = int(np.flatnonzero(users["val"] == who)[0])
    pos = z["appid"][k, 0]
    title(f"val row {k}: player {who} ({label}); column 0 = held-out game {pos}")
    print("line 34:  gi = G.index.get_indexer(appids)  -> row of each game in G (-1 = no profile)")
    gi = G.index.get_indexer(z["appid"][k])
    print(f"          this list: {np.sum(gi >= 0)} of 100 games have a profile")
    print("line 35:  gv = G.values[gi]  (100 x 11)")
    print("line 37: P = player profile pivot (source 'all')")
    P = player[player.source == "all"].pivot(index="user", columns="aspect", values="score").reindex(columns=ASPECTS).fillna(0)
    pv = P.loc[who].values
    gv = G.values[gi[0]]
    t = pd.DataFrame({"player pv": pv, "game gv (shrunk)": gv, "pv*gv": pv * gv}, index=ASPECTS)
    print("line 40-41 for column 0:  np.nansum(pv * gv)")
    print(t.round(3).to_string())
    print(f"          sum = {np.nansum(pv * gv):.4f}   F['val']['aspect_all'][{k},0] = {F['val']['aspect_all'][k, 0]:.4f}")
    raw = G.loc[pos] if pos in G.index else None
    gp = pd.read_parquet(d / "profile_game_full.parquet").query("appid == @pos")[["aspect", "score", "n"]]
    print(f"          (the game's unshrunk scores and n: {dict(zip(gp.aspect, zip(gp.score.round(2), gp.n)))})")

    print(f"\nline 49-51 zl(): z-score inside this list of 100")
    for f in ("hybrid", "aspect_all"):
        v = F["val"][f][k]
        print(f"   {f:<10} raw[0] {v[0]:+.3f}  list mean {np.nanmean(v):+.3f}  sd {np.nanstd(v):.3f}  -> z[0] {Z['val'][f][k, 0]:+.3f}"
              f"   (missing {np.isnan(v).sum()})")
    for w in (0, 0.5):
        sc = Z["val"]["hybrid"][k] + w * Z["val"]["aspect_all"][k]
        x = sc + np.random.default_rng(1).uniform(0, 1e-6, Z["val"]["hybrid"].shape)[k]
        rank = int((x[1:] > x[0]).sum())
        nd = 1 / np.log2(rank + 2) if rank < 10 else 0
        print(f"\nline 57-62 with weight {w}: score[0] = {sc[0]:+.3f}; games scoring higher = {rank} -> "
              f"HR@10 {int(rank < 10)}, NDCG@10 = {'1/log2(%d+2) = %.3f' % (rank, nd) if rank < 10 else 0}")
        top = np.argsort(-x)[:10]
        print("   top 10 (column: hybrid z, aspect z):", ", ".join(f"{c}{'*' if c == 0 else ''}({Z['val']['hybrid'][k, c]:+.1f},{Z['val']['aspect_all'][k, c]:+.1f})" for c in top))

title("line 57-62: averaging per player first")
multi = pd.Series(users["val"]).value_counts()
x = Z["val"]["hybrid"] + np.random.default_rng(1).uniform(0, 1e-6, Z["val"]["hybrid"].shape)
for u3 in multi.index[multi == 3]:                   # first player with 3 held-out games and a mix of hits and misses
    rows = np.flatnonzero(users["val"] == u3)
    r = (x[:, 1:] > x[:, :1]).sum(1)[rows]
    nd = np.where(r < 10, 1 / np.log2(r + 2), 0)
    if 0 < (r < 10).sum() < 3:
        break
print(f"player {u3} has 3 held-out games; Base ranks {r.tolist()} -> NDCG {np.round(nd, 3).tolist()} -> player NDCG {nd.mean():.3f}")
print(f"{len(users['val'])} val rows, {multi.size} val players: each player counts once")

title("line 78-83: the weight for Base + aspect is chosen on validation only")
for w in e["grid"]:
    v = evaluate("val", Z["val"]["hybrid"] + w * Z["val"]["aspect_all"])[1].mean()
    print(f"   w = {w:<4}  val NDCG@10 = {v:.4f}" + ("   <- best" if w == float(e["res"].set_index("method").loc["Base + aspect (all reviews)", "weights"].split("*")[1]) else ""))
print("\nresult table (test is scored once with the chosen weights):")
print(e["res"].to_string(index=False))
