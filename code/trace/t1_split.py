"""Trace 01_prepare.py on a 6-game, 3-player toy dataset (each row exercises one rule).

Run from anywhere:  python code/trace/t1_split.py
"""
import tempfile
from pathlib import Path

import pandas as pd

from grab import step, title

pd.set_option("display.width", 200)
raw = Path(tempfile.mkdtemp()) / "raw"
out = raw.parent / "processed"
raw.mkdir()

pd.DataFrame([
    (10, "Hades", "game", "roguelike"), (20, "Celeste", "game", "platformer"),
    (30, "Celeste OST", "music", "soundtrack"), (40, "Hades DLC", "dlc", "new weapons"),
    (50, "Stardew", "game", "farming"), (60, "Hollow Knight", "game", "metroidvania"),
], columns=["appid", "name", "type", "short_description"]).to_csv(raw / "applications.csv", index=False)

R = [  # id, app, player, created, updated, voted_up, note
    (1, 10, "A", "2025-07-01", "2025-07-01", True, "train +"),
    (2, 20, "A", "2025-07-05", "2025-07-05", True, "train +"),
    (3, 40, "A", "2025-07-10", "2025-07-10", True, "train + (DLC counts)"),
    (4, 30, "A", "2025-07-11", "2025-07-11", True, "music: dropped"),
    (5, 50, "A", "2025-08-14", "2025-08-14", True, "val positive"),
    (6, 60, "A", "2025-08-25", "2025-08-25", True, "test positive"),
    (7, 10, "B", "2025-07-02", "2025-07-02", True, "train +"),
    (8, 50, "B", "2025-07-03", "2025-07-03", True, "train +"),
    (9, 40, "B", "2025-07-04", "2025-07-04", False, "train -"),
    (10, 20, "B", "2025-08-20", "2025-08-20", True, "B has only 2 train + -> not a target"),
    (11, 10, "C", "2025-06-01", "2025-06-01", False, "older version of the same (C, 10)"),
    (12, 10, "C", "2025-06-01", "2025-08-21", True, "edited in test window, created in June"),
    (13, 20, "C", "2025-07-06", "2025-07-06", True, "train +"),
    (14, 50, "C", "2025-07-07", "2025-07-07", True, "train +"),
    (15, 60, "C", "2025-07-08", "2025-07-08", True, "train + (makes 60 a candidate)"),
]
ts = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())
pd.DataFrame([dict(recommendationid=i, appid=a, author_steamid=u, language="english", review_text=n,
                   timestamp_created=ts(c), timestamp_updated=ts(t), voted_up=v)
              for i, a, u, c, t, v, n in R]).to_csv(raw / "reviews.csv", index=False)
pd.DataFrame({"id": [1, 2], "name": ["Action", "Indie"]}).to_csv(raw / "genres.csv", index=False)
pd.DataFrame({"appid": [10, 10, 20, 60], "genre_id": [1, 2, 2, 1]}).to_csv(raw / "application_genres.csv", index=False)

COLS = ["recommendationid", "user", "appid", "voted_up", "review_text"]
show = lambda df, cols=None: print(df[cols or df.columns].to_string(index=False))
title("01_prepare.py on toy data")
step("01_prepare.py", [raw, out], {
    27: lambda e: print("VAL =", e["VAL"], "(2025-08-12 UTC)  TEST =", e["TEST"]),
    33: lambda e: print(f"{len(e['reviews'])} raw reviews, {len(e['apps'])} apps"),
    35: lambda e: print("apps kept:", e["apps"].appid.tolist(), "(music 30 dropped)"),
    36: lambda e: print(f"{len(e['reviews'])} reviews left; review 4 gone:", 4 not in e["reviews"].recommendationid.values),
    39: lambda e: (print("after keeping the latest (player, app):"), show(e["reviews"].sort_values("recommendationid"), COLS)),
    45: lambda e: show(e["reviews"].sort_values("recommendationid"), ["recommendationid", "user", "appid", "split", "voted_up", "review_text"]),
    49: lambda e: (print("train positives per player:", e["n_pos"].to_dict()), print("eligible:", sorted(e["eligible"]))),
    50: lambda e: print("candidates (>=1 train positive):", sorted(e["candidates"]), "-> 40 is a candidate, 30 never was"),
    59: lambda e: (print("val targets:"), show(e["val"]), print("test targets:"), show(e["test"]),
                   print("review 10 (B) missing: B not eligible; review 12 (C) missing: created before Aug 19")),
    71: lambda e: show(e["items"], ["appid", "genres", "text"]),
})
