"""Draw the shared ABSA test sample and the sheet for human annotation.

Usage: python 02_sample_absa.py <processed_dir> <annotation.xlsx>

Sample = 100 validation players (never test players) with 3-20 usable English training
reviews, plus the other English training reviews of the games they reviewed.
"""
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from absa_schema import ASPECTS

SEED, N_PLAYERS, N_GOLD = 42, 100, 200
d, sheet_path = Path(sys.argv[1]), Path(sys.argv[2])

r = pd.read_parquet(d / "reviews.parquet")
names = pd.read_parquet(d / "items.parquet").set_index("appid").name
val_users = set(pd.read_parquet(d / "val.parquet").user)

r = r[(r.split == "train") & (r.language == "english")].copy()
r["text"] = r.review_text.str.replace(r"\[/?[a-z0-9*=\"':/._ -]+\]", " ", regex=True, case=False)
r["text"] = r.text.str.replace(r"\s+", " ", regex=True).str.strip()
letters = r.text.str.count(r"[A-Za-z]")
r = r[(r.text.str.len() >= 20) & (letters / r.text.str.len().clip(lower=1) > 0.6)]

n = r[r.user.isin(val_users)].groupby("user").size()
pool = n[(n >= 3) & (n <= 20)].index.to_series()
players = set(pool.sample(min(N_PLAYERS, len(pool)), random_state=SEED))

mine = r[r.user.isin(players)]
s = r[r.appid.isin(mine.appid)].copy()
s["is_sampled_player"] = s.user.isin(players)
s["game"] = s.appid.map(names)
s = s[["recommendationid", "user", "appid", "game", "voted_up", "is_sampled_player", "text"]]
s.to_parquet(d / "absa_sample.parquet", index=False)
print(f"eligible players {len(pool)}, sampled {len(players)}; "
      f"reviews {len(s)} ({int(s.is_sampled_player.sum())} by sampled players), games {s.appid.nunique()}")

if sheet_path.exists():
    sys.exit(f"{sheet_path} already exists - not overwriting human annotations")

gold = s[s.text.str.len().between(40, 600)].sample(N_GOLD, random_state=SEED)
wb = Workbook()
ws = wb.active
ws.title = "annotate"
head = ["recommendationid", "game", "recommended", "review"] + ASPECTS + ["difficulty_axis", "content_axis", "done"]
ws.append(head)
for x in gold.itertuples():
    text = "'" + x.text if x.text[0] in "=+-@" else x.text
    ws.append([str(x.recommendationid), x.game, "Yes" if x.voted_up else "No", text])
for c in ws[1]:
    c.font = Font(bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor="1C2F45")
    c.alignment = Alignment(wrap_text=True, vertical="center")
for i, h in enumerate(head, 1):
    ws.column_dimensions[get_column_letter(i)].width = {"review": 80, "game": 24}.get(h, 13)
for row in ws.iter_rows(min_row=2, max_col=4):
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical="top")
ws.freeze_panes = "E2"


def dropdown(col, options):
    v = DataValidation(type="list", formula1=f'"{",".join(options)}"', allow_blank=True)
    ws.add_data_validation(v)
    letter = get_column_letter(head.index(col) + 1)
    v.add(f"{letter}2:{letter}{N_GOLD + 1}")


for a in ASPECTS:
    dropdown(a, ["praise", "complaint", "neutral"])
dropdown("difficulty_axis", ["easy", "balanced", "hard"])
dropdown("content_axis", ["short", "balanced", "long"])
dropdown("done", ["x"])

h = wb.create_sheet("說明")
for line in [
    "每列是一則評論。評論有提到的面向才選，沒提到就留空。",
    "praise = 喜歡；complaint = 抱怨；neutral = 有提到但沒有好惡，或好壞參半。",
    "difficulty_axis：評論說遊戲偏 easy 還是 hard（和喜不喜歡無關）。例：'too easy' → difficulty=complaint, difficulty_axis=easy。",
    "content_axis：評論說內容/時數偏 short 還是 long。",
    "performance 包含 bug、當機、優化；content 包含長度、關卡量、重玩性；controls 包含手感與介面操作。",
    "整體評價（'great game'）不算任何面向。看完一則就在 done 選 x，即使沒有任何面向。",
    "請先標完再看模型結果。如果有兩個人能標，各自獨立標同樣的前 50 則，可以算標註者一致性。",
]:
    h.append([line])
h.column_dimensions["A"].width = 120
wb.save(sheet_path)
print("annotation sheet:", sheet_path, len(gold), "reviews")
