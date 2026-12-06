"""Task 2: non-LLM ABSA on the same reviews. Two methods, both CPU:

  reader  game-review-reader-small (aspect + polarity) + rule-based score mapping
  vader   keyword aspect matching + VADER sentiment   + rule-based score mapping

Usage: python 04_absa_traditional.py <processed_dir>
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from absa_schema import ASPECTS, AXIS, POLARITY

d = Path(sys.argv[1])
df = pd.read_parquet(d / "absa_sample.parquet")

# ---------------------------------------------------------------- claims
SPLIT = re.compile(r"(?<=[.!?;])\s+|\s+(?:but|however|although|though|yet)\s+|,\s+(?=(?:and|but|the|it|i)\b)", re.I)


def claims(text):
    return [c.strip(" ,.-") for c in SPLIT.split(text) if c and len(c.strip(" ,.-")) >= 4][:60]


# ---------------------------------------------------------------- score mapping
W = lambda s: re.compile(r"\b(?:" + s + r")\b", re.I)
LOW = {"difficulty": W("easy|easier|easily|simple|casual|effortless|trivial|no challenge|not challenging"),
       "content": W("short|too little|little content|lack of content|not much|few levels|repetitive|empty")}
HIGH = {"difficulty": W("hard|harder|difficult|challenging|challenge|brutal|punishing|tough|unforgiving|steep"),
        "content": W("long|hours|lots of|tons of|plenty|replayab\\w+|endless|huge|massive|so much")}
STRONG = W("extremely|insanely|super|incredibly|ridiculously|way too|very|amazing|awesome|incredible|"
           "fantastic|masterpiece|perfect|outstanding|terrible|horrible|awful|worst|garbage|atrocious")
NEG = r"(?:not|isn't|isnt|never|wasn't|don't|no)\s+(?:\w+\s+){0,2}"


def feature(aspect, claim, pol):
    size = 1.0 if STRONG.search(claim) else 0.5
    if aspect not in AXIS:
        return POLARITY[pol] * size
    score = 0
    for rx, sign in ((LOW[aspect], -1), (HIGH[aspect], 1)):
        m = rx.search(claim)
        if m:
            negated = re.search(NEG + r"$", claim[:m.start()], re.I)
            score += -sign if negated else sign
    return float(np.sign(score)) * size


def merge(found):
    """Claims -> one row per (review, aspect)."""
    x = pd.DataFrame(found, columns=["recommendationid", "aspect", "evidence", "polarity", "feature"])
    x["p"] = x.polarity.map(POLARITY)
    g = x.groupby(["recommendationid", "aspect"], sort=False).agg(
        evidence=("evidence", "first"), p=("p", "mean"), feature=("feature", "mean")).reset_index()
    g["polarity"] = np.where(g.p > 0, "praise", np.where(g.p < 0, "complaint", "neutral"))
    return g.drop(columns="p")


def save(name, label, found, sec, extra=None):
    res = merge(found)
    res.to_parquet(d / f"absa_{name}.parquet", index=False)
    s = {"method": label, "reviews": len(df), "seconds": round(sec, 1),
         "reviews_per_sec": round(len(df) / sec, 1), "hardware": "CPU (64 cores)",
         "opinions": len(res), "reviews_with_aspect": round(res.recommendationid.nunique() / len(df), 4),
         **(extra or {})}
    (d / f"absa_{name}_stats.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


# ---------------------------------------------------------------- reader-small
def run_reader():
    path = Path(snapshot_download("Aureliolo/game-review-reader-small"))
    cfg = json.loads((path / "reader.json").read_text())
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    tok.enable_truncation(cfg["max_tokens"], strategy="longest_first")
    tok.enable_padding(pad_id=tok.token_to_id("<pad>"), pad_token="<pad>")
    sess = ort.InferenceSession(str(path / "model.onnx"), providers=["CPUExecutionProvider"])
    need = np.maximum(np.array(cfg["thresholds"]), cfg["language_thresholds"]["english"])
    # The model separates bugs from performance; our schema has one aspect for both.
    to_aspect = {i: {"bugs": "performance"}.get(s, s) for i, s in enumerate(cfg["subjects"])}

    t0 = time.time()
    pairs = [(rid, c[:300], t) for rid, t in zip(df.recommendationid, df.text) for c in claims(t)]
    # Give each claim the part of the review around it, not just the opening.
    items = []
    for rid, c, t in pairs:
        at = max(t.find(c), 0)
        items.append((rid, c, t[max(0, at - 200): at + len(c) + 200]))
    order = sorted(range(len(items)), key=lambda i: len(items[i][1]) + len(items[i][2]))
    found, answered = [], 0
    for b in range(0, len(order), 64):
        batch = [items[i] for i in order[b:b + 64]]
        enc = tok.encode_batch([(c, ctx) for _, c, ctx in batch])
        sub, pol = sess.run(["subject_logits", "polarity_logits"], {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)})
        prob = np.exp(sub - sub.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        for (rid, c, _), k, pr, po in zip(batch, prob.argmax(1), prob.max(1), pol.argmax(1)):
            if pr < need[k]:
                continue
            answered += 1
            asp = to_aspect[int(k)]
            if asp in ASPECTS:
                pl = ("praise", "complaint", "neutral")[po]
                found.append((rid, asp, c, pl, feature(asp, c, pl)))
    save("reader", "game-review-reader-small + rules", found, time.time() - t0,
         {"claims": len(items), "claims_answered": round(answered / len(items), 4)})


# ---------------------------------------------------------------- keywords + VADER
KEY = {
    "story": "story|plot|narrative|writing|dialogue|characters?|lore|storytelling|ending",
    "gameplay": "gameplay|mechanics?|combat|puzzles?|fighting|game play|playstyle",
    "difficulty": "difficult\\w*|easy|easier|hard|harder|challeng\\w+|tough|punishing|brutal",
    "graphics": "graphics?|visuals?|art|art ?style|animations?|textures?|pixel|looks",
    "audio": "audio|sounds?|music|soundtrack|ost|voice acting|sfx",
    "controls": "controls?|controller|keyboard|mouse|ui|interface|camera|keybind\\w*",
    "content": "content|short|hours|replay\\w*|levels|length|repetitive",
    "performance": "performance|fps|lag\\w*|crash\\w*|bugs?|buggy|glitch\\w*|optimi[sz]\\w+|stutter\\w*|freez\\w+",
    "price": "price|priced|money|worth|cheap|expensive|sale|discount|refund|\\$\\d+",
    "multiplayer": "multiplayer|co-?op|online|servers?|friends|pvp|matchmaking",
    "atmosphere": "atmospher\\w+|immersive|immersion|ambian?ce|vibes?|mood|creepy|relaxing",
}
KEY = {k: W(v) for k, v in KEY.items()}


def run_vader():
    sia = SentimentIntensityAnalyzer()
    t0 = time.time()
    found = []
    for rid, t in zip(df.recommendationid, df.text):
        for c in claims(t):
            hits = [k for k, rx in KEY.items() if rx.search(c)]
            if not hits:
                continue
            v = sia.polarity_scores(c)["compound"]
            pl = "praise" if v >= 0.05 else "complaint" if v <= -0.05 else "neutral"
            found += [(rid, k, c, pl, feature(k, c, pl)) for k in hits]
    save("vader", "keywords + VADER + rules", found, time.time() - t0, {"note": "single process"})


assert feature("difficulty", "combat is too easy", "complaint") == -0.5
assert feature("difficulty", "it is not hard", "neutral") == -0.5
assert feature("story", "Great story", "praise") == 0.5
run_vader()
run_reader()
