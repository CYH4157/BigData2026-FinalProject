"""Trace how 09_sampled_eval.py draws the 99 negatives (with --matched) and ranks the positive.

Run:  python code/trace/t7_sampling.py
"""
import numpy as np
import pandas as pd

from grab import grab, title  # noqa: E402

np.set_printoptions(linewidth=160)
title("count-matched pool (09_sampled_eval.py:36-47), with 2,000 toy games")
rng = np.random.default_rng(42)
count = np.r_[rng.integers(1, 5, 1500), rng.integers(5, 50, 450), rng.integers(50, 5000, 50)]   # long tail
items = pd.DataFrame(index=range(len(count)))
by_count = np.argsort(count + rng.random(len(count)), kind="stable")
place = np.argsort(by_count)
env = dict(np=np, MATCHED=True, items=items, by_count=by_count, place=place)
grab("09_sampled_eval.py", ["pool"], env)
print("line 37 by_count: games sorted by review count (random order within ties)")
print("line 38 place[a]: position of game a in that order")
for a in (int(np.argmax(count)), 1600, 5):
    q = env["pool"](a)
    print(f"\ngame {a}: {count[a]} train reviews, place {place[a]}")
    print(f"   pool = 600 neighbours by count (line 45-47): counts {count[q].min()}-{count[q].max()}, median {int(np.median(count[q]))}")
    neg = rng.choice(q, 99, replace=False)
    print(f"   99 matched negatives: median count {int(np.median(count[neg]))}")
    allneg = rng.choice(len(count), 99, replace=False)
    print(f"   99 unmatched negatives: median count {int(np.median(count[allneg]))}")
print("\nunmatched, a popular positive faces mostly 1-4-review games, so 'prefer popular' already wins;")
print("matched, the negatives are close in popularity, so a method must know the player.")
print("limit: for the very top games the window is clamped at the end of the list (line 45), so their")
print("negatives are still much less popular (game 1997 above). The real data has the same edge effect.")

title("line 56: drop negatives the player has already reviewed")
known = {7, 11, 19}
draw = [3, 7, 15, 11, 22, 19, 30, 41]
print(f"drawn {draw}, player reviewed {sorted(known)} -> kept {[x for x in draw if x not in known]}")
print("(it draws NEG + 60 = 159 so that 99 always survive; line 57 asserts it)")

title("evaluate (line 130-137) on one toy list of 6")
score = np.array([[0.7, 0.9, 0.1, 0.7, 0.3, 0.8]])
x = score + np.random.default_rng(1).uniform(0, 1e-6, score.shape)
print("scores (column 0 = positive):", score[0], "-> +tiny noise breaks the tie with column 3")
rank = (x[:, 1:] > x[:, :1]).sum(1)
print("after noise: column 0 =", f"{x[0, 0]:.9f}", " column 3 =", f"{x[0, 3]:.9f}", "->", "column 3 wins the tie" if x[0, 3] > x[0, 0] else "column 0 wins the tie")
print("rank = number of negatives above the positive =", int(rank[0]), "->", [f"col {j}" for j in range(1, 6) if x[0, j] > x[0, 0]])
print("HR@10 =", int(rank[0] < 10), "; NDCG@10 = 1/log2(rank+2) =", round(float(1 / np.log2(rank[0] + 2)), 3))
print("rank 0 -> 1.000, 1 -> 0.631, 4 -> 0.387, 9 -> 0.289, 10+ -> 0")
