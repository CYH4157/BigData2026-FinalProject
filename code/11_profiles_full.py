"""Merge the full LLM extraction and build game and player aspect profiles (for task 5).

Usage: python 11_profiles_full.py <processed_dir> [--prefix absa_llm_full] [--tag full] [--grounded]
Writes <prefix>.parquet (all parts, long reviews replaced by <prefix>_long) and profile_{game,player}_<tag>.parquet.
Qwen3-8B: the defaults. Qwen3.8-27B: --prefix absa_llm_q38_full --tag q38.

game profile: mean feature per (appid, aspect) over all training reviews, plus n.
player profile: mean preference = polarity x feature per (user, aspect), for val/test players,
  separately for source = all / recommended / not_recommended (RQ2).
  For difficulty and content the score is a direction (easy-hard, short-long);
  for other aspects it says how much the player cares, not which way.
"""
import argparse
from pathlib import Path

import pandas as pd

from absa_schema import POLARITY

ap = argparse.ArgumentParser()
ap.add_argument("dir", type=Path)
ap.add_argument("--prefix", default="absa_llm_full")
ap.add_argument("--tag", default="full")
ap.add_argument("--grounded", action="store_true")
args = ap.parse_args()
d, P = args.dir, args.prefix
parts = sorted(d.glob(f"{P}_part*of*.parquet"))
assert len(parts) == 3, parts
x = pd.concat(map(pd.read_parquet, parts), ignore_index=True)
long_ids = d / f"{P}_long_ids.txt"
if long_ids.exists():  # reviews that were cut in the main run, redone in full with a 16k window
    redo = {int(v) for v in long_ids.read_text().split()}
    bad = d / f"{P}_long_failed_ids.txt"
    if bad.exists():  # no valid JSON in the long run: keep the truncated result
        redo -= {int(v) for v in bad.read_text().split()}
    long = pd.read_parquet(d / f"{P}_long.parquet")
    x = pd.concat([x[~x.recommendationid.isin(redo)], long], ignore_index=True)
    print(f"replaced the results of {len(redo):,} long reviews with untruncated runs")
x.to_parquet(d / f"{P}.parquet", index=False)
tag = args.tag
if args.grounded:
    x, tag = x[x.grounded], f"{tag}_grounded"

r = pd.read_parquet(d / "reviews.parquet", columns=["recommendationid", "user", "appid", "voted_up"])
x = x.merge(r, on="recommendationid", validate="many_to_one")
x["preference"] = x.polarity.map(POLARITY) * x.feature

game = x.groupby(["appid", "aspect"]).agg(score=("feature", "mean"), n=("feature", "size"),
                                         praise_share=("polarity", lambda s: (s == "praise").mean())).reset_index()
game.to_parquet(d / f"profile_game_{tag}.parquet", index=False)

eval_users = pd.concat([pd.read_parquet(d / f"{s}.parquet").user for s in ("val", "test")]).unique()
u = x[x.user.isin(eval_users)]
player = pd.concat([
    sub.groupby(["user", "aspect"]).preference.agg(score="mean", n="size").reset_index().assign(source=src)
    for src, sub in (("all", u), ("recommended", u[u.voted_up]), ("not_recommended", u[~u.voted_up]))])
player.to_parquet(d / f"profile_player_{tag}.parquet", index=False)

items = pd.read_parquet(d / "items.parquet", columns=["appid"])
print(f"opinions {len(x):,}; reviews with any aspect {x.recommendationid.nunique():,}")
print(f"games with a profile: {game.appid.nunique():,} / {len(items):,} candidates; aspects per game {len(game) / game.appid.nunique():.2f}")
for src, g in player.groupby("source"):
    print(f"players ({src}): {g.user.nunique():,} / {len(eval_users):,}; aspects per player {len(g) / g.user.nunique():.2f}; "
          f"from one review {(g.n == 1).mean():.2f}")
