"""Trace the stage-1 retrieval functions of 07_retrieval.py on a 5-player x 6-game toy matrix (CPU).

Run:  python code/trace/t6_retrieval.py
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from grab import grab, title  # noqa: E402

np.set_printoptions(precision=3, suppress=True, linewidth=160)
torch.set_printoptions(precision=3, sci_mode=False, linewidth=160)
torch.manual_seed(0)
games = ["Hades", "Dead Cells", "Celeste", "Stardew", "Terraria", "Portal"]
#               Had DC  Cel Std Ter Por
like = np.array([[1, 1, 0, 0, 0, 0],      # p0 action roguelikes
                 [1, 1, 1, 0, 0, 0],      # p1 + platformer
                 [0, 0, 1, 0, 0, 1],      # p2 puzzle/platform
                 [0, 0, 0, 1, 1, 0],      # p3 cosy sandbox
                 [1, 0, 0, 1, 1, 1]],     # p4 likes a lot of things
                np.float32)
X = sp.csr_matrix(like)
env = dict(np=np, sp=sp, torch=torch, X=X, dev="cpu", K=3)
grab("07_retrieval.py", ["itemknn", "als_side", "als", "als_users", "z", "D"], env)
print("\nX (player x game, 1 = Recommended in train):\n", pd.DataFrame(like.astype(int), columns=games).to_string())

title("itemknn (line 59-67)")
n = like.sum(1)
for beta in (0, 1):
    print(f"\nbeta = {beta}: line 61 n = {n}, line 62 weight per player n^(-beta/2) = {n ** (-beta / 2)}")
    S = env["itemknn"](beta).toarray()
    print(" S = item-item cosine, diagonal set to 0 (line 66):")
    print(pd.DataFrame(S, index=games, columns=games).round(3).to_string())
print("\nwith beta = 1, p4 (5 likes) counts less, so Hades-Terraria and Hades-Portal (only p4 links them) shrink")

title("scoring a player and masking what they have seen (line 147 and line 44-47)")
S = env["itemknn"](0.5)
h = X[1]
score = env["D"](h @ S)
print("player p1 history:", [g for g, v in zip(games, like[1]) if v])
print("line 147  scores = history @ S :", dict(zip(games, score[0].numpy().round(3))))
score[0, torch.tensor(np.flatnonzero(like[1]))] = -torch.inf
print("line 46   seen games -> -inf     :", dict(zip(games, score[0].numpy().round(3))))
t = score.topk(3, dim=1)
print("line 47   topk(3)                :", [(games[i], round(float(v), 3)) for i, v in zip(t.indices[0], t.values[0])])

title("ALS (line 70-106): factorise X into player and game vectors")
I = env["als"](f=2, reg=0.1, alpha=10, iters=12)
print("line 96: players with >= 2 likes are used:", (np.diff(X.indptr) >= 2).tolist())
print("game vectors I (6 x 2):\n", pd.DataFrame(I.numpy(), index=games).round(3).to_string())
U = env["als_users"](I, X, 0.1, 10)
print("player vectors (line 105-106 solves each player against fixed I):\n", pd.DataFrame(U.numpy()).round(3).to_string())
print("scores U @ I.T:\n", pd.DataFrame((U @ I.T).numpy(), columns=games).round(2).to_string())
print("Stardew and Terraria get identical vectors: exactly the same players like them.")
print("p2 (likes Celeste, Portal) scores Hades highest (1.08): p1 likes Hades + Celeste and p4 likes Hades + Portal,")
print("so Hades is what p2's look-alike players also like. The liked games are masked before topk anyway.")

title("semantic 'max' (line 110-117) and hybrid (line 120, 167-168)")
E = torch.nn.functional.normalize(torch.tensor([[1, .9, .3, 0, .1, .2], [.1, .3, 1, 0, 0, .8], [0, 0, .1, 1, .9, 0.]]).T, dim=1)
sim = E @ E.T
print("toy game embeddings E (6 x 3), cosine E @ E.T:\n", pd.DataFrame(sim.numpy(), index=games, columns=games).round(2).to_string())
liked = np.flatnonzero(like[2])
sem = (E[torch.tensor(liked)] @ E.T).max(0).values
print(f"\np2 liked {[games[i] for i in liked]}: line 116 max over liked games ->", dict(zip(games, sem.numpy().round(2))))
cf = (U @ I.T)[2]
zf = env["z"]
print("line 120 z(): CF z      ", dict(zip(games, zf(cf[None])[0].numpy().round(2))))
print("             semantic z", dict(zip(games, zf(sem[None])[0].numpy().round(2))))
w = 0.6
print(f"line 168 hybrid = {w}*z(CF) + {1 - w:.1f}*z(sem):", dict(zip(games, (w * zf(cf[None]) + (1 - w) * zf(sem[None]))[0].numpy().round(2))))
print("z-scoring first puts both scores on the same scale before the weighted sum")
