"""Clean the raw Steam Dataset 2025 CSVs and build the temporal split used on slide 6.

Usage: python 01_prepare.py <raw_csv_dir> <out_dir>

Split rule (reproduces the slide numbers exactly):
  * games and DLC only; one row per (player, app), keeping the latest edit
  * time = timestamp_updated (UTC): train < Aug 12 <= val < Aug 19 <= test
  * val/test positives must also have been *created* inside their window, so an old
    review that was merely edited later is not counted as a future interaction
  * val/test players have >= 3 Recommended reviews in training
  * candidates have >= 1 Recommended review in training
"""
import json
import sys
from pathlib import Path

import pandas as pd

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def ts(s):
    return int(pd.Timestamp(s, tz="UTC").timestamp())


VAL, TEST = ts("2025-08-12"), ts("2025-08-19")

apps = pd.read_csv(raw / "applications.csv", low_memory=False,
                   usecols=["appid", "name", "type", "short_description"])
reviews = pd.read_csv(raw / "reviews.csv", low_memory=False, usecols=[
    "recommendationid", "appid", "author_steamid", "language", "review_text",
    "timestamp_created", "timestamp_updated", "voted_up"])

apps = apps[apps.type.isin(["game", "dlc"])]
reviews = reviews[reviews.appid.isin(apps.appid)]
reviews = (reviews.sort_values("timestamp_updated", kind="stable")
           .drop_duplicates(["author_steamid", "appid"], keep="last")
           .rename(columns={"author_steamid": "user"}))
reviews["review_text"] = reviews.review_text.fillna("")

t = reviews.timestamp_updated
reviews["split"] = "train"
reviews.loc[t >= VAL, "split"] = "val"
reviews.loc[t >= TEST, "split"] = "test"

pos = reviews[(reviews.split == "train") & reviews.voted_up]
n_pos = pos.groupby("user").size()
eligible = set(n_pos[n_pos >= 3].index)
candidates = set(pos.appid)


def targets(split, start):
    x = reviews[(reviews.split == split) & reviews.voted_up
                & (reviews.timestamp_created >= start)]
    return x[x.user.isin(eligible) & x.appid.isin(candidates)][["user", "appid"]]


val, test = targets("val", VAL), targets("test", TEST)

# Item text for semantic retrieval: title + genres + short description.
genres = pd.read_csv(raw / "genres.csv")
app_genres = pd.read_csv(raw / "application_genres.csv")
name_col = next(c for c in genres.columns if c in ("name", "description", "genre"))
id_col = next(c for c in genres.columns if c in ("id", "genre_id"))
g = app_genres.merge(genres, left_on="genre_id", right_on=id_col)
g = g.groupby("appid")[name_col].agg(lambda s: ", ".join(sorted(set(map(str, s)))))
items = apps[apps.appid.isin(candidates)].copy()
items["genres"] = items.appid.map(g).fillna("")
items["text"] = (items.name.fillna("") + ". " + items.genres + ". "
                 + items.short_description.fillna("")).str.strip()

reviews.to_parquet(out / "reviews.parquet", index=False)
items.to_parquet(out / "items.parquet", index=False)
val.to_parquet(out / "val.parquet", index=False)
test.to_parquet(out / "test.parquet", index=False)

train = reviews[reviews.split == "train"]
stats = {
    "interactions": len(reviews),
    "players": int(reviews.user.nunique()),
    "apps": int(reviews.appid.nunique()),
    "train_recommended": int(train.voted_up.sum()),
    "train_not_recommended": int((~train.voted_up).sum()),
    "candidates": len(items),
    "val_players": int(val.user.nunique()), "val_positives": len(val),
    "test_players": int(test.user.nunique()), "test_positives": len(test),
}
(out / "split_stats.json").write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))

expected = {"interactions": 1027808, "players": 690075, "apps": 112641,
            "train_recommended": 558040, "train_not_recommended": 198009,
            "candidates": 86360, "test_players": 2126, "test_positives": 4249}
diff = {k: (stats[k], v) for k, v in expected.items() if stats[k] != v}
print("Matches slide 6:", "YES" if not diff else f"NO {diff}")
