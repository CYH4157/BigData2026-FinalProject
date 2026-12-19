"""Inter-annotator agreement on the 50 human-labelled reviews, and a consensus sheet to resolve disagreements.

Usage:
  python 15_annotator_agreement.py <annotator1.xlsx> <annotator2.xlsx> [--out agreement.xlsx]

Both files use the "annotate" sheet layout of absa_annotation_human50.xlsx. Only reviews marked done by both
annotators are compared (the two reviews that an AI assistant advised on, 41116883 and 102246933, are always left out).

Prints and writes to <out>:
  summary       Cohen's kappa per aspect (mentioned or not), overall kappa on the 4-way label
                (none / praise / complaint / neutral), aspect F1 and aspect + polarity F1 between the two annotators
                (the same F1 used to score the models, so the numbers are comparable), polarity and axis agreement,
                with bootstrap 95% CIs over reviews.
  per_aspect    the same, aspect by aspect.
  disagreements one row per review with at least one differing cell, showing both labels side by side.
  annotate      a consensus sheet: agreed cells filled in, differing cells left empty and highlighted, with
                both labels in a cell comment. Fill the highlighted cells after discussion (empty = aspect not
                mentioned), mark done with x, then score every model against it:
                  python 13_compare_models.py <results/absa> agreement.xlsx absa_annotation.xlsx model_comparison_consensus.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import PatternFill

from absa_schema import ASPECTS, AXIS

EXCLUDE = {"41116883", "102246933"}   # advised by an AI assistant: never part of the human labels
AXES = [f"{a}_axis" for a in AXIS]
LABEL_COLS = ASPECTS + AXES

ap = argparse.ArgumentParser()
ap.add_argument("a", type=Path)
ap.add_argument("b", type=Path)
ap.add_argument("--out", type=Path, default=Path("agreement.xlsx"))
args = ap.parse_args()


def load(path):
    g = pd.read_excel(path, sheet_name="annotate", dtype=str)
    g = g[g.done.notna() & ~g.recommendationid.isin(EXCLUDE)].set_index("recommendationid")
    for c in LABEL_COLS:
        g[c] = g[c].str.strip().str.lower().where(g[c].notna(), None)
    return g


A, B = load(args.a), load(args.b)
ids = sorted(set(A.index) & set(B.index), key=list(A.index).index)
only = sorted(set(A.index) ^ set(B.index))
A, B = A.loc[ids], B.loc[ids]
print(f"reviews done by both: {len(ids)}" + (f" (done by only one, skipped: {len(only)})" if only else ""))


def kappa(x, y):
    """Cohen's kappa for two label lists (None counts as its own category)."""
    x, y = np.array(x, dtype=object), np.array(y, dtype=object)
    if len(x) == 0:
        return np.nan
    cats = sorted({str(v) for v in np.concatenate([x, y])})
    po = np.mean([str(i) == str(j) for i, j in zip(x, y)])
    pe = sum(np.mean([str(v) == c for v in x]) * np.mean([str(v) == c for v in y]) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def stats(rows, aspects=ASPECTS):
    """Agreement numbers over a list of review positions."""
    a, b = A.iloc[rows], B.iloc[rows]
    out = {}
    na = nb = match = same_pol = 0
    pol_a, pol_b, ax_hit, ax_n = [], [], 0, 0
    for (_, x), (_, y) in zip(a.iterrows(), b.iterrows()):
        for asp in aspects:
            ia, ib = x[asp] is not None, y[asp] is not None
            na, nb = na + ia, nb + ib
            if ia and ib:
                match += 1
                same_pol += x[asp] == y[asp]
                pol_a.append(x[asp]); pol_b.append(y[asp])
                if asp in AXIS and x[f"{asp}_axis"] and y[f"{asp}_axis"]:
                    ax_n += 1
                    ax_hit += x[f"{asp}_axis"] == y[f"{asp}_axis"]
    out["aspects_annotator1"], out["aspects_annotator2"], out["aspects_both"] = na, nb, match
    out["aspect_f1"] = 2 * match / (na + nb) if na + nb else np.nan
    out["aspect_polarity_f1"] = 2 * same_pol / (na + nb) if na + nb else np.nan
    out["polarity_agreement"] = same_pol / match if match else np.nan
    out["polarity_kappa"] = kappa(pol_a, pol_b)
    out["axis_agreement"] = ax_hit / ax_n if ax_n else np.nan
    out["axis_n"] = ax_n
    cells_a = [a.iloc[i][asp] for i in range(len(a)) for asp in aspects]
    cells_b = [b.iloc[i][asp] for i in range(len(b)) for asp in aspects]
    out["mention_kappa"] = kappa([v is not None for v in cells_a], [v is not None for v in cells_b])
    out["label_kappa_4way"] = kappa(cells_a, cells_b)
    return out


allrows = list(range(len(ids)))
summary = stats(allrows)
boot = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))
for k in ("aspect_f1", "aspect_polarity_f1", "label_kappa_4way", "mention_kappa"):
    v = np.array([stats(list(r))[k] for r in boot])
    summary[f"{k}_95ci"] = f"{np.nanpercentile(v, 2.5):.3f}-{np.nanpercentile(v, 97.5):.3f}"
summary = {"reviews": len(ids), **summary}
per_aspect = pd.DataFrame([{"aspect": asp, **stats(allrows, [asp])} for asp in ASPECTS]).round(3)

dis = []
for rid in ids:
    x, y = A.loc[rid], B.loc[rid]
    diff = {c: f"{x[c] or '—'} / {y[c] or '—'}" for c in LABEL_COLS if x[c] != y[c]}
    if diff:
        dis.append({"recommendationid": rid, "game": x.game, "review": x.review, "n_differences": len(diff), **diff})
dis = pd.DataFrame(dis)

pd.set_option("display.width", 200)
print(pd.Series(summary).to_string())
print(per_aspect[["aspect", "aspects_annotator1", "aspects_annotator2", "aspects_both", "mention_kappa",
                  "polarity_agreement", "aspect_polarity_f1"]].to_string(index=False))
print(f"reviews with at least one difference: {len(dis)} of {len(ids)}")

# consensus sheet: start from annotator 1's workbook so the drop-down lists stay
wb = load_workbook(args.a)
ws = wb["annotate"]
head = [c.value for c in ws[1]]
col = {h: i + 1 for i, h in enumerate(head)}
yellow = PatternFill("solid", fgColor="FFF2A8")
for r in range(ws.max_row, 1, -1):
    if str(ws.cell(r, 1).value) not in ids:
        ws.delete_rows(r)
for r in range(2, ws.max_row + 1):
    rid = str(ws.cell(r, 1).value)
    x, y = A.loc[rid], B.loc[rid]
    differs = False
    for c in LABEL_COLS:
        cell = ws.cell(r, col[c])
        cell.comment = None
        if x[c] == y[c]:
            cell.value = x[c]
        else:
            differs = True
            cell.value = None
            cell.fill = yellow
            cell.comment = Comment(f"annotator 1: {x[c] or '(none)'}\nannotator 2: {y[c] or '(none)'}", "agreement")
    ws.cell(r, col["done"]).value = None if differs else "x"
ws.title = "annotate"
for name, df in (("summary", pd.DataFrame([summary]).T.reset_index().set_axis(["metric", "value"], axis=1)),
                 ("per_aspect", per_aspect), ("disagreements", dis)):
    if name in wb.sheetnames:
        del wb[name]
    sh = wb.create_sheet(name)
    sh.append(list(df.columns))
    for row in df.itertuples(index=False):
        sh.append([None if (isinstance(v, float) and np.isnan(v)) else v for v in row])
wb.move_sheet("summary", offset=-len(wb.sheetnames) + 1)
wb.save(args.out)
print(f"wrote {args.out}: summary, per_aspect, disagreements, and a consensus 'annotate' sheet "
      f"({len(dis)} reviews to resolve, highlighted)")
