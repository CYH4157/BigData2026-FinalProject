"""Build the offline demo page: demo/index.html (one file, no server, network or GPU needed).

Real retrieval results only: each test player's Hybrid Top-100 out of 86,360 games, reranked with the weights
chosen on validation in 12_aspect_rerank.py. Nothing is trained or extracted here.
Players with an adult title in their Top-100 are left out (the page is shown in class), and quotes with
profanity or in other languages are not shown. Steam IDs are replaced by "Player NN"; demo/player_map.csv keeps the mapping.

The example buttons of the live tab fall back to demo/live_examples.json, real answers saved from the demo model.

Usage: python code/18_build_demo.py   (from the project folder)
       python code/18_build_demo.py --save-examples   (ask the running demo model again for the saved answers, then build)
"""
import importlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from absa_schema import ASPECTS

llm = importlib.import_module("03_absa_llm")     # the live tab sends the same prompt and schema as the full extraction
ROOT = Path(__file__).resolve().parent.parent
H, A, OUT = ROOT / "handoff", ROOT / "results/absa", ROOT / "demo"
EXAMPLES = {"a": "Great story, but combat is too easy.", "b": "Great story, and I like the easy combat.",
            "zh": "劇情很棒，音樂也好聽，但是優化很差，常常閃退，價格也偏貴。"}
K, FEATURED_GAME, N_NOHIT = 3, 3073900, 20     # the page opens on the player whose held-out game is SLACKJAW
MODES = {"base": (0, 0, 0), "base_aspect": (0, 0, .5), "text": (1.5, .3, 0), "text_aspect": (1.5, .5, .5)}  # review, cross, aspect
ADULT = r"hentai|\bsex|nsfw|nudity|erotic|\bnude|adult content|boner|waifu|lewd|futa|porn|uncensored|18\+|succub|strip|bdsm|fetish|nukitashi|ecchi|\byuri|f\*|色|エロ"
RUDE = r"fuck|shit|bitch|\bass\b|asshole|cunt|dick|cock|penis|porn|sex|rape|nigg|fag|retard|whore|slut|boob|tits|\bcum\b|bastard|\bnazi|hitler|suck|\bdamn|\bhell\b|crap|piss|suicid|kill yourself|autis|gay|操|妈的|傻逼|垃圾|блять|хуй|сук|mierda|puta|merda|caralho|porra"

if "--save-examples" in sys.argv:
    saved = {}
    for k, text in EXAMPLES.items():        # same request as the live tab
        body = {"model": "Qwen/Qwen3-8B", "temperature": 0, "max_tokens": 1200,
                "messages": [{"role": "system", "content": llm.PROMPTS["v1"]}, {"role": "user", "content": f"Game: Unknown\nReview: {text}"}],
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_schema", "json_schema": {"name": "aspects", "schema": llm.SCHEMA}}}
        req = urllib.request.Request("http://127.0.0.1:8010/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=60))
        saved[k] = {"text": text, "date": time.strftime("%Y-%m-%d"), "aspects": json.loads(r["choices"][0]["message"]["content"])["aspects"]}
    (OUT / "live_examples.json").write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")

c = pd.read_parquet(H / "recommendation/candidates_test_scored.parquet")
game = pd.read_parquet(H / "absa/profile_game_full.parquet")
player = pd.read_parquet(H / "absa/profile_player_full.parquet").query("source == 'all'")
items = pd.read_parquet(H / "data/items.parquet").set_index("appid")
inter = pd.read_parquet(H / "data/interactions.parquet").query("split == 'train'")
test = pd.read_parquet(H / "data/test.parquet")

game["shrunk"] = game.score * game.n / (game.n + K)
G = game.pivot(index="appid", columns="aspect", values="shrunk").reindex(columns=ASPECTS)
P = player.pivot(index="user", columns="aspect", values="score").reindex(columns=ASPECTS)


def z(s):
    q = c.groupby("user")[s]
    return ((c[s] - q.transform("mean")) / q.transform("std", ddof=0).replace(0, np.nan)).fillna(0)


g, p = G.reindex(c.appid), P.reindex(c.user)
c["aspect"] = np.where(g.notna().any(axis=1).values & p.notna().any(axis=1).values, np.nansum(g.values * p.values, 1), np.nan)
Z = {k: z(k) for k in ("hybrid", "review_qwen", "cross", "aspect")}
for m, (r, x, a) in MODES.items():
    c[m] = Z["hybrid"] + r * Z["review_qwen"] + x * Z["cross"] + a * Z["aspect"]
    c["r_" + m] = c.groupby("user")[m].rank(ascending=False, method="first").astype(int)

# ---- players ----
text = items.name.fillna("") + " " + items.short_description.fillna("") + " " + items.genres.fillna("")
adult = set(items.index[text.str.contains(ADULT, case=False, regex=True)])
hist = inter[inter.user.isin(c.user)]
dirty = set(c[c.appid.isin(adult)].user) | set(hist[hist.appid.isin(adult)].user) | set(test[test.appid.isin(adult)].user)
ok = [u for u in c.user.unique() if u not in dirty and u in P.index and P.loc[u].notna().sum() >= 3]
hits = c[c.relevant & c.user.isin(ok)]
hit_users = list(hits.user.unique())
nohit = [u for u in ok if u not in set(hit_users)]
chosen = hit_users + list(np.random.default_rng(0).choice(nohit, N_NOHIT, replace=False))
best = hits.assign(gain=hits["rank"] - hits.r_base_aspect).sort_values("gain", key=abs, ascending=False).drop_duplicates("user").set_index("user")


def group(u):
    if u not in best.index:
        return "none"
    v = (hits["rank"] - hits.r_base_aspect)[hits.user == u]
    return "mixed" if v.max() > 0 > v.min() else "up" if v.max() > 0 else "down" if v.min() < 0 else "same"


order = {"up": 0, "mixed": 1, "same": 2, "down": 3, "none": 4}
FEATURED = hits[hits.appid == FEATURED_GAME].user.iloc[0]
chosen.sort(key=lambda u: (u != FEATURED, order[group(u)], -abs(best.gain.get(u, 0))))
assert chosen[0] == FEATURED
# ---- the two cases on the demo slides: validation lists of 12_aspect_rerank.py (1 positive in column 0 + 99 count-matched games) ----
SLIDES = [(21, "Slides 5–6 · Boneraiser Minions"), (415, "Slide 6 · Is this Game Trying to Kill Me?")]     # rows of the validation lists
sv = np.load(H / "eval/sampled_val_matched.npz")
val = pd.read_parquet(H / "data/val.parquet")


def zrow(v):
    v = np.asarray(v, float)
    sd = np.nanstd(v)
    return np.nan_to_num((v - np.nanmean(v)) / sd if sd > 0 else v * 0)


slide = []
for k, label in SLIDES:
    u = int(sv["user"][k])
    ap = sv["appid"][k]
    zz = {f: zrow(sv[f][k]) for f in ("hybrid", "review_qwen", "cross")}
    gi = G.reindex(ap)
    asp = np.where(gi.notna().any(axis=1).values, np.nansum(gi.values * P.loc[u].fillna(0).values, 1), np.nan)
    za = zrow(asp)
    rk = {}
    for m, (r, x, a) in MODES.items():
        sc = zz["hybrid"] + r * zz["review_qwen"] + x * zz["cross"] + a * za
        o = sorted(range(100), key=lambda i: (-sc[i], i))
        rk[m] = [o.index(i) + 1 for i in range(100)]
    slide.append(dict(u=u, label=label, ap=ap, z=zz, rk=rk))
assert [(s["rk"]["base"][0], s["rk"]["base_aspect"][0]) for s in slide] == [(31, 8), (11, 22)], [(s["rk"]["base"][0], s["rk"]["base_aspect"][0]) for s in slide]
shide = {a for s in slide for a in s["ap"] if a in adult and items.name.get(a) != "Boneraiser Minions"}   # shown, name hidden: removing them would change the ranks

pd.DataFrame({"player": [f"Player {i + 1:02d}" for i in range(len(chosen))], "steam_id": chosen,
              "group": [group(u) for u in chosen]}).to_csv(OUT / "player_map.csv", index=False)
pd.DataFrame({"player": [s["label"] for s in slide], "steam_id": [s["u"] for s in slide], "group": "slide"}).to_csv(OUT / "player_map.csv", mode="a", header=False, index=False)

# ---- quotes ----
cand = set(c[c.user.isin(chosen)].appid) | {int(a) for s in slide for a in s["ap"]}
quser = chosen + [s["u"] for s in slide]
op = pd.read_parquet(H / "absa/absa_llm_full.parquet")
need = inter[(inter.appid.isin(cand) & ~inter.appid.isin(shide)) | inter.user.isin(quser)]     # only these reviews, before the slow text filters
op = op[op.recommendationid.isin(need.recommendationid)].merge(
    need[["recommendationid", "user", "appid", "language"]], on="recommendationid")
op = op[op.grounded & op.evidence.str.len().between(12, 170) & ~op.evidence.str.contains(RUDE + "|" + ADULT, case=False, regex=True)]
op["evidence"] = op.evidence.str.replace(r"\s+", " ", regex=True).str.strip()
op = op[(op.language == "english") & op.evidence.map(str.isascii)]     # other languages cannot be vetted by the word list
SYM = {"praise": "+", "complaint": "-", "neutral": "0"}

q = op[op.appid.isin(cand) & (op.feature != 0)].merge(game[["appid", "aspect", "score"]], on=["appid", "aspect"])
q = q[np.sign(q.feature) == np.sign(q.score)]          # quotes that show the direction of the mean score
q["fit"] = -(q.evidence.str.len() - 70).abs()
q = q.sort_values("fit", ascending=False).drop_duplicates(["recommendationid", "aspect"]).groupby(["appid", "aspect"]).head(2)
gq = {}
for r in q.itertuples():
    gq.setdefault(r.appid, {}).setdefault(ASPECTS.index(r.aspect), []).append([r.evidence, SYM[r.polarity]])
pqs = op[op.user.isin(quser)].assign(s=lambda d: d.feature.abs())
pqs = pqs[(pqs.polarity != "neutral") & (pqs.feature != 0)]
pqs["pref"] = pqs.polarity.map({"praise": 1, "complaint": -1}) * pqs.feature
pqs = pqs.merge(player[["user", "aspect", "score"]], on=["user", "aspect"])
pqs = pqs[np.sign(pqs.pref) == np.sign(pqs.score)].sort_values("s", ascending=False).groupby(["user", "aspect"]).head(2)
pq = {}
for r in pqs.itertuples():
    pq.setdefault(r.user, {}).setdefault(ASPECTS.index(r.aspect), []).append([r.evidence, SYM[r.polarity], items.name.get(r.appid, "a game")])
# The key reviews of one demo case are in Polish, so the English filter drops them: hand-written translations
CASE = hits[hits.appid == 3796620].sort_values("rank").user.iloc[-1]     # held-out game: Dead by Daylight: Five Nights at Freddy's
for a, aspect, text_en in ((2102730, "audio", "probably the best-voiced killer in the whole game"),
                           (2102730, "graphics", "the models of these characters look very good in the game")):
    assert ((inter.user == CASE) & (inter.appid == a)).any()
    pq.setdefault(CASE, {})[ASPECTS.index(aspect)] = [[text_en, "+", items.name[a] + ", translated from Polish"]]
gq[3796620][ASPECTS.index("audio")].sort(key=lambda e: "voice lines" not in e[0])     # show the quote about the voice first
gq[3796620][ASPECTS.index("graphics")].insert(0, ["Springtrap is such a great-looking character (translated from Polish)", "+"])

# ---- write ----
rd = lambda v: None if pd.isna(v) else round(float(v), 7)
cnt = game.pivot(index="appid", columns="aspect", values="n").reindex(columns=ASPECTS).fillna(0).astype(int)
games = {}
for a in cand:
    it = items.loc[a]
    d = re.sub(r"\s+", " ", it.short_description or "")
    if a in shide:
        games[int(a)] = {"n": "Adult title (name hidden)", "g": "", "d": "", "s": [rd(v) for v in G.loc[a]] if a in G.index else None,
                         "c": [int(v) for v in cnt.loc[a]] if a in cnt.index else None, "q": {}}
        continue
    games[int(a)] = {"n": it["name"], "g": it.genres or "", "d": d if len(d) <= 170 else d[:167].rsplit(" ", 1)[0] + "…",
                     "s": [rd(v) for v in G.loc[a]] if a in G.index else None,
                     "c": [int(v) for v in cnt.loc[a]] if a in cnt.index else None, "q": gq.get(a, {})}
players = []
for s in slide:
    u = s["u"]
    h = inter[inter.user == u].sort_values("timestamp_updated", ascending=False)
    liked = h[h.voted_up & ~h.appid.isin(adult)]
    players.append({
        "group": "slide", "label": s["label"], "sampled": 1, "reviews": len(h), "liked": len(liked),
        "recent": [items.name[a] for a in liked.appid if a in items.index][:4],
        "held": int((val.user == u).sum()), "pref": [rd(v) for v in P.loc[u]], "q": pq.get(u, {}),
        "c": [[int(a), round(b, 7), round(r, 7), round(x, 7), int(i == 0)] for i, (a, b, r, x) in
              enumerate(zip(s["ap"], s["z"]["hybrid"], s["z"]["review_qwen"], s["z"]["cross"]))],
    })
for n, u in enumerate(chosen, 1):
    t = c[c.user == u].sort_values("rank")
    i = t.index
    h = hist[hist.user == u].sort_values("timestamp_updated", ascending=False)
    liked = h[h.voted_up]
    players.append({
        "group": group(u), "no": n, "reviews": len(h), "liked": len(liked),
        "recent": [items.name[a] for a in liked.appid if a in items.index][:4],
        "held": int((test.user == u).sum()), "pref": [rd(v) for v in P.loc[u]], "q": pq.get(u, {}),
        "c": [[int(a), round(b, 7), round(r, 7), round(x, 7), int(rel)] for a, b, r, x, rel in
              zip(t.appid, Z["hybrid"][i], Z["review_qwen"][i], Z["cross"][i], t.relevant)],
    })

# ---- extraction tab: the 100 human-labelled reviews ----
MODELS = [("Kimi-K3", ["absa_api_kimik3_tune", "absa_api_kimik3_new3", "absa_api_kimik3_new50"]),
          ("gemma-4-31B", ["absa_api_gemma4_31b_tune", "absa_api_gemma4_31b_new3", "absa_api_gemma4_31b_new50"]),
          ("Qwen3.8-27B", ["absa_llm_qwen38_27b_tune", "absa_llm_qwen38_27b_new50"]),
          ("Qwen3-8B", ["absa_llm_v1_tune", "absa_llm_v1_new3", "absa_llm_v1_new50"]),
          ("reader-small", ["absa_reader"]), ("VADER", ["absa_vader"])]
f1 = pd.read_csv(A / "model_comparison_final.csv")
f1 = f1[f1.reference.str.startswith("human")]
key = {"Kimi-K3": "Kimi", "gemma-4-31B": "gemma", "Qwen3.8-27B": "3.8-27B", "Qwen3-8B": "Qwen3-8B", "reader-small": "reader", "VADER": "VADER"}
f1 = {m: float(f1[f1.model.str.contains(k)].joint_f1.iloc[0]) for m, k in key.items()}
pred = {m: pd.concat([pd.read_parquet(A / f"{f}.parquet") for f in fs]) for m, fs in MODELS}
hum = pd.read_excel(ROOT / "absa_annotation_human_final.xlsx", sheet_name="annotate", dtype=str)
hum = hum[hum.done.notna() & hum.review.notna() & hum.game.notna()]
hum = hum[hum.review.str.len().between(90, 620) & ~(hum.review + hum.game).str.contains(RUDE + "|" + ADULT, case=False, regex=True)]
hum = hum[~hum.recommendationid.isin(["41116883", "102246933"])]       # excluded from scoring as well
ext = []
for r in hum.to_dict("records"):
    gold = {ASPECTS.index(a): SYM[r[a]] for a in ASPECTS if isinstance(r[a], str)}
    out = {}
    for m, d in pred.items():
        d = d[d.recommendationid == int(r["recommendationid"])]
        out[m] = {ASPECTS.index(x.aspect): [SYM[x.polarity], x.evidence or ""] for x in d.itertuples()}
    if len(gold) >= 2:
        ext.append({"game": r["game"], "rec": r["recommended"] == "Yes", "text": r["review"], "gold": gold, "out": out})
ext.sort(key=lambda e: (-len(e["gold"]), len(e["text"])))

rel = c[c.relevant]
allhits = {k: {"up": int((rel["r_" + b] < rel["r_" + a]).sum()), "down": int((rel["r_" + b] > rel["r_" + a]).sum()),
               "top_before": int((rel["r_" + a] <= 10).sum()), "top_after": int((rel["r_" + b] <= 10).sum())}
           for k, a, b in (("0", "base", "base_aspect"), ("1", "text", "text_aspect"))}
data = {"all": allhits, "nhits": len(rel), "aspects": ASPECTS, "weights": {m: w for m, w in MODES.items()}, "games": games, "players": players,
        "ext": ext, "models": [m for m, _ in MODELS], "f1": f1,
        "live": {"system": llm.PROMPTS["v1"], "schema": llm.SCHEMA,
                 "saved": json.loads((OUT / "live_examples.json").read_text(encoding="utf-8"))}}
blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
page = (OUT / "template.html").read_text(encoding="utf-8")
assert page.count("/*DATA*/null") == 1
(OUT / "index.html").write_text(page.replace("/*DATA*/null", blob), encoding="utf-8")

# expected ranks, for checking the page's own arithmetic
chk = [s["rk"][m] for s in slide for m in MODES] + [[int(v) for v in c[c.user == u].sort_values("rank")["r_" + m]] for u in chosen for m in MODES]
(OUT / "expected_ranks.json").write_text(json.dumps(chk))
gr = pd.Series([group(u) for u in chosen]).value_counts().to_dict()
print(f"{len(chosen)} players {gr}; {len(games)} games, {sum(bool(x['q']) for x in games.values())} with quotes; "
      f"{len(ext)} labelled reviews; index.html {(OUT / 'index.html').stat().st_size / 1e6:.1f} MB")
print(allhits)
print("all hits in Top-100:", int(c.relevant.sum()), {m: int((c[c.relevant]['r_' + m] <= 10).sum()) for m in MODES})
print(best.loc[[u for u in chosen if u in best.index]].assign(n=lambda d: d.appid.map(items.name))[["n", "rank", "r_base_aspect", "r_text", "r_text_aspect"]].to_string())
