"""Step through 11_profiles_full.py on a mini folder: the traced player plus every sampled review
of the three games they reviewed (real rows from absa_sample + absa_llm_full).

Run:  python code/trace/t4_profile.py
"""
import tempfile
from pathlib import Path

import pandas as pd

from grab import ROOT, find, step, title  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 50)
USER = 76561197966499953
s = pd.read_parquet(find("absa_sample.parquet"))
apps = s[s.user == USER].appid.unique()
rv = s[s.appid.isin(apps)]
full = pd.read_parquet(find("absa_llm_full.parquet"))
x = full[full.recommendationid.isin(rv.recommendationid)].reset_index(drop=True)

d = Path(tempfile.mkdtemp())
for i in range(3):                                    # 11 expects the three GPU shards
    x.iloc[i::3].to_parquet(d / f"absa_llm_full_part{i + 1}of3.parquet", index=False)
rv[["recommendationid", "user", "appid", "voted_up"]].to_parquet(d / "reviews.parquet", index=False)
pd.DataFrame({"user": [USER], "appid": [0]}).to_parquet(d / "val.parquet", index=False)
pd.DataFrame({"user": pd.Series([], dtype="int64"), "appid": pd.Series([], dtype="int64")}).to_parquet(d / "test.parquet", index=False)
pd.DataFrame({"appid": apps}).to_parquet(d / "items.parquet", index=False)
print(f"mini folder: {len(rv)} reviews of {len(apps)} games ({(rv.user == USER).sum()} by the player), {len(x)} opinions")

C = ["recommendationid", "user", "appid", "voted_up", "aspect", "polarity", "feature", "preference"]
show = lambda df: print(df.to_string(index=False))
title("11_profiles_full.py")
e = step("11_profiles_full.py", [d], {
    29: lambda e: print(f"x = concat of {len(e['parts'])} shards: {len(e['x'])} rows; columns {list(e['x'].columns)}"),
    45: lambda e: print(f"merge with reviews.parquet (validate='many_to_one': each opinion has exactly one review) -> {len(e['x'])} rows"),
    46: lambda e: (print("preference = POLARITY[polarity] * feature   (the player's own rows)"),
                   show(e["x"][e["x"].user == USER][C].sort_values("recommendationid"))),
    50: lambda e: (print("game profile = mean feature per (appid, aspect)"), show(e["game"].round(3))),
    52: lambda e: print("eval_users =", list(e["eval_users"])),
    57: lambda e: (print("player profile (three sources):"), show(e["player"].round(3))),
})

title("by hand, the player's price score")
p = e["x"][(e["x"].user == USER) & (e["x"].aspect == "price")]
for r in p.itertuples():
    print(f"   review {r.recommendationid}: {r.polarity:<9} feature {r.feature:+.1f} -> preference {r.preference:+.1f}")
print(f"   mean = {p.preference.mean():+.4f}")

title("compare with the stored full-data profiles")
P = pd.read_parquet(find("profile_player_full.parquet"))
show(P[(P.user == USER) & (P.source == "all")].round(3))
G = pd.read_parquet(find("profile_game_full.parquet"))
mine = e["game"].set_index(["appid", "aspect"])
g = G[G.appid.isin(apps)].set_index(["appid", "aspect"])[["score", "n"]].join(mine[["score", "n"]], rsuffix="_mini")
print("\ngame profiles: stored (all languages, all train reviews) vs mini (English sample only)")
print(g.round(3).to_string())
