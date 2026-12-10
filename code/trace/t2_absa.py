"""Trace one player's reviews through 02 (cleaning), 03 (LLM extraction) and 04 (reader / VADER rules).

The LLM, reader-small and VADER themselves are not run here (no GPU / not installed locally);
their outputs are read from the stored results, and every step around them runs the real code.
Run:  python code/trace/t2_absa.py
"""
import json
import re

import numpy as np
import pandas as pd

from grab import ROOT, find, grab, title  # noqa: E402  (adds code/ to sys.path)
from absa_schema import ASPECTS, AXIS, FEATURE_VALUES, POLARITY

pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 90)
USER = 76561197966499953
sample = pd.read_parquet(find("absa_sample.parquet"))
mine = sample[sample.user == USER].sort_values("recommendationid")
full = pd.read_parquet(find("absa_llm_full.parquet"))
env = dict(re=re, np=np, pd=pd, json=json, ASPECTS=ASPECTS, AXIS=AXIS, POLARITY=POLARITY, FEATURE_VALUES=FEATURE_VALUES)

# ---------------------------------------------------------------------------------------------
title("02_sample_absa.py:27-30  cleaning and the usable-review filter")
BB = r"\[/?[a-z0-9*=\"':/._ -]+\]"
demo = "[h1]Great[/h1] game,   [b]really[/b] fun.\n[url=https://x.y]link[/url]"
step1 = re.sub(BB, " ", demo, flags=re.I)
step2 = re.sub(r"\s+", " ", step1).strip()
print("raw    :", repr(demo)); print("line 27:", repr(step1)); print("line 28:", repr(step2))
for t in ["10/10", "ok game!!", "ゲームは楽しいです、また遊びたい", mine.text.iloc[1]]:
    letters = len(re.findall(r"[A-Za-z]", t))
    print(f"len {len(t):3d}, letters {letters / max(len(t), 1):.2f} -> kept: {len(t) >= 20 and letters / max(len(t), 1) > 0.6}   {t[:50]!r}")
print(f"\nplayer {USER}: {len(mine)} usable English training reviews (3-20 needed to be sampled, line 33)")
print(mine[["recommendationid", "appid", "game", "voted_up"]].to_string(index=False))

# ---------------------------------------------------------------------------------------------
title("03_absa_llm.py  one review, step by step")
grab("03_absa_llm.py", ["SCORES", "PROMPTS", "SCHEMA", "norm"], env)
rid, game, text = mine.iloc[0][["recommendationid", "game", "text"]]
print(f"\nreview {rid} ({game}), {len(text)} chars:\n  {text}")
print(f"\nline 129: CUT = 4000 (max_len 4096) -> text[:4000] is the whole review ({len(text)} < 4000)")
print("line 144-146: token cap = 4096 - 1200 - 500 = 2396 tokens; a 178-char English review is ~40 tokens, untouched")
chat = [{"role": "system", "content": env["PROMPTS"]["v1"]}, {"role": "user", "content": f"Game: {game}\nReview: {text}"}]
print("\nline 147-149: the chat sent to the model")
for m in chat:
    print(f"  [{m['role']}]"); print("   " + m["content"].replace("\n", "\n   "))
s = env["SCHEMA"]["properties"]["aspects"]["items"]["properties"]
print("\nline 74-83: structured output only allows")
print("  aspect  :", s["aspect"]["enum"]); print("  polarity:", s["polarity"]["enum"]); print("  feature :", s["feature"]["enum"])

rows = full[full.recommendationid == rid]
answer = json.dumps({"aspects": rows[["aspect", "evidence", "polarity", "feature"]].to_dict("records")})
print("\nmodel output o.outputs[0].text (rebuilt from the stored rows, same order):\n ", answer)


def parse(rid, text, raw):
    """Lines 154-167 of 03_absa_llm.py, verbatim except for prints."""
    try:
        found = json.loads(raw)["aspects"]
    except (json.JSONDecodeError, KeyError) as e:
        print(f"  line 157: {type(e).__name__} -> failed_ids.append({rid}), no rows")
        return []
    out, seen, t = [], set(), env["norm"](text)
    print(f"  line 161: norm(text) = {t!r}")
    for x in found:
        if x["aspect"] in seen:
            print(f"  line 163: {x['aspect']} already seen -> skipped")
            continue
        seen.add(x["aspect"])
        ev = env["norm"](x["evidence"])
        g = len(ev) >= 3 and ev in t
        print(f"  line 166-167: {x['aspect']:<11} evidence norm {ev!r:<34} len>=3 {len(ev) >= 3!s:<5} in text {ev in t!s:<5} -> grounded {g}")
        out.append({"recommendationid": rid, **x, "grounded": g})
    return out


print("\nparsing (lines 154-167):")
parse(rid, text, answer)
print("\nthe same loop on three other cases:")
r2, t2 = mine.iloc[1][["recommendationid", "text"]]
print(f"(a) review {r2}: the model returned an aspect with an empty quote")
parse(r2, t2, json.dumps({"aspects": full[full.recommendationid == r2][["aspect", "evidence", "polarity", "feature"]].to_dict("records")}))
print("(b) a duplicate aspect")
parse(1, "Great story, great story again", '{"aspects":[{"aspect":"story","evidence":"Great story","polarity":"praise","feature":0.5},'
      '{"aspect":"story","evidence":"great story again","polarity":"praise","feature":1}]}')
print("(c) an answer cut off at max_tokens")
parse(2, "x", '{"aspects":[{"aspect":"story","evid')

print("\nstored rows for all three reviews (absa_llm_full.parquet):")
print(full[full.recommendationid.isin(mine.recommendationid)].to_string(index=False))

# ---------------------------------------------------------------------------------------------
title("04_absa_traditional.py  rules on the same reviews")
grab("04_absa_traditional.py", ["SPLIT", "claims", "W", "LOW", "HIGH", "STRONG", "NEG", "feature", "merge", "KEY"], env)
claims, feature, KEY, STRONG = env["claims"], env["feature"], env["KEY"], env["STRONG"]
vader = pd.read_parquet(find("absa_vader.parquet"))
reader = pd.read_parquet(find("absa_reader.parquet"))
found = []
for rid, text in zip(mine.recommendationid, mine.text):
    print(f"\nreview {rid}: claims() (line 27-31) splits at . ! ? ; and at but/however/although/though/yet")
    for c in claims(text):
        hits = [k for k, rx in KEY.items() if rx.search(c)]
        words = {k: KEY[k].search(c).group(0) for k in hits}
        print(f"   {c!r}")
        print(f"      KEY hits (line 143): {words or '-'}")
        for k in hits:
            # VADER is not installed here: the polarity is the one the stored VADER run gave this claim's aspect
            st = vader[(vader.recommendationid == rid) & (vader.aspect == k)]
            pol = st.polarity.iloc[0] if len(st) else "neutral"
            m = STRONG.search(c)
            f = feature(k, c, pol)
            print(f"      feature({k!r}, claim, {pol!r}): STRONG word {m.group(0) if m else None!r} -> size {1.0 if m else 0.5}; "
                  f"{'axis rule' if k in AXIS else 'POLARITY[pol] * size'} = {f}")
            found.append((rid, k, c, pol, f))
print("\nmerge() (line 58-65): one row per (review, aspect); feature = mean, polarity from mean of +1/-1/0")
print(env["merge"](found).to_string(index=False))
print("\nstored absa_vader.parquet rows:")
print(vader[vader.recommendationid.isin(mine.recommendationid)].to_string(index=False))

print("\nreader-small input (line 92-97): claim + 200 characters on each side")
rid, text = mine.iloc[2][["recommendationid", "text"]]
for c in claims(text)[:3]:
    at = max(text.find(c), 0)
    print(f"   claim  {c[:300]!r}\n   context {text[max(0, at - 200): at + len(c) + 200]!r}\n")
print("the ONNX model then gives 26 subject probabilities; below the threshold (line 109) the claim is skipped.")
print("stored absa_reader.parquet rows for this player:")
print(reader[reader.recommendationid.isin(mine.recommendationid)].to_string(index=False))
print("\nrule checks for the axis aspects (line 152-154 style):")
for a, c, p in [("difficulty", "combat is too easy", "complaint"), ("difficulty", "it is not hard", "neutral"),
                ("difficulty", "extremely hard bosses", "praise"), ("content", "way too short", "complaint"),
                ("content", "tons of content", "praise"), ("content", "not long at all", "complaint")]:
    print(f"   feature({a!r}, {c!r}, {p!r}) = {feature(a, c, p)}")
