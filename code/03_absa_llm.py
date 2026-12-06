"""Task 1: LLM aspect extraction with structured output (vLLM, one GPU per process).

Usage:
  CUDA_VISIBLE_DEVICES=1 python 03_absa_llm.py <processed_dir>                      # the 10,719-review sample, prompt v1
  CUDA_VISIBLE_DEVICES=1 python 03_absa_llm.py <dir> --prompt v2 --ids ids.txt --out absa_llm_v2_dev
  CUDA_VISIBLE_DEVICES=2 python 03_absa_llm.py <dir> --prompt v1 --input full --shard 1/3 --out absa_llm_full
  CUDA_VISIBLE_DEVICES=1 python 03_absa_llm.py <dir> --input full --ids long_ids.txt --max-len 16384 --out absa_llm_full_long

Every output row keeps `grounded`: whether its evidence quote appears in the review.
"""
import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

from absa_schema import ASPECTS, FEATURE_VALUES, POLARITY

p = argparse.ArgumentParser()
p.add_argument("dir", type=Path)
p.add_argument("--model", default="Qwen/Qwen3-8B")
p.add_argument("--prompt", choices=["v1", "v2"], default="v1")
p.add_argument("--input", choices=["sample", "full"], default="sample")
p.add_argument("--ids", type=Path, help="file with one recommendationid per line")
p.add_argument("--shard", default="1/1", help="i/n: take every n-th review starting at i")
p.add_argument("--limit", type=int)
p.add_argument("--out", default="absa_llm")
p.add_argument("--max-tokens", type=int, default=1200, help="answer budget")
p.add_argument("--text-only", action="store_true", help="skip the vision encoder of a multimodal model")
p.add_argument("--max-num-seqs", type=int)
p.add_argument("--max-len", type=int, default=4096,
               help="context window; above 4096 the review is not cut at 4,000 characters")
CHUNK = 10000

SCORES = """For each aspect give:
- evidence: the shortest exact quote from the review that supports it
- polarity: the reviewer's feeling about it: praise, complaint, or neutral (mentioned without a clear feeling, or mixed)
- feature: what the game is like on that aspect, whatever the reviewer feels about it.
  difficulty: -1 extremely easy, -0.5 easy, 0 balanced or unclear, 0.5 hard, 1 extremely hard
  content: -1 extremely short or little, -0.5 short, 0 unclear, 0.5 long or a lot, 1 huge
  all other aspects: -1 terrible, -0.5 bad, 0 average or unclear, 0.5 good, 1 amazing
Example: "Great story, but combat is too easy." ->
{"aspects":[{"aspect":"story","evidence":"Great story","polarity":"praise","feature":0.5},{"aspect":"difficulty","evidence":"combat is too easy","polarity":"complaint","feature":-0.5}]}"""

PROMPTS = {
    "v1": f"""You extract aspect opinions from a Steam game review.
Aspects: {", ".join(ASPECTS)}.
- performance includes bugs, crashes and optimisation; content includes length, amount and replayability; controls includes input feel and UI.
- List an aspect only if the review actually talks about it, at most once each. General praise such as "great game" is not an aspect. Return an empty list if there is none.
""" + SCORES,
    "v2": f"""You extract aspect opinions from a Steam game review. The review may be in any language.
Aspects:
- story: plot, writing, dialogue, characters, lore, ending
- gameplay: core mechanics, combat, puzzles, level design, pacing, how the play itself feels
- difficulty: how hard or easy it is, challenge, learning curve
- graphics: visuals, art style, animation
- audio: music, sound effects, voice acting
- controls: input, controller or mouse support, camera, UI and menus
- content: length, amount of levels, items or modes, replayability
- performance: frame rate, crashes, bugs, glitches, optimisation, whether it runs
- price: value for money, cost, discounts
- multiplayer: online play, co-op, PvP, servers, playing with friends
- atmosphere: mood, immersion, tone, the feeling of the world
Rules:
- List an aspect only when the review explicitly says something about that aspect. The evidence must be copied exactly from the review and must name or clearly describe that aspect. If you cannot quote such words, leave the aspect out.
- An overall verdict is not an aspect: "great game", "fun", "boring", "10/10", "recommended", "not my thing".
- These are not aspects: the developers, updates or abandonment, Early Access status, wishes or requests for the future, comparisons that say nothing about this game, jokes and memes.
- Use each aspect at most once. Most reviews mention zero to three aspects. Return {{"aspects":[]}} if there is none, for example for "Great game, 10/10!".
""" + SCORES,
}

SCHEMA = {
    "type": "object", "required": ["aspects"], "additionalProperties": False,
    "properties": {"aspects": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["aspect", "evidence", "polarity", "feature"],
        "properties": {
            "aspect": {"enum": ASPECTS},
            "evidence": {"type": "string"},
            "polarity": {"enum": list(POLARITY)},
            "feature": {"enum": FEATURE_VALUES}}}}}}


def params(max_tokens):
    from vllm import SamplingParams
    kw = dict(temperature=0, max_tokens=max_tokens)
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(structured_outputs=StructuredOutputsParams(json=SCHEMA), **kw)
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(guided_decoding=GuidedDecodingParams(json=SCHEMA), **kw)


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip(" .,!?\"'“”…")


def load(a):
    if a.input == "sample":
        return pd.read_parquet(a.dir / "absa_sample.parquet")[["recommendationid", "appid", "game", "text"]]
    r = pd.read_parquet(a.dir / "reviews.parquet", columns=["recommendationid", "appid", "split", "review_text"])
    names = pd.read_parquet(a.dir / "items.parquet").set_index("appid").name
    r = r[(r.split == "train") & r.appid.isin(names.index)]
    r["text"] = r.review_text.str.replace(r"\[/?[a-z0-9*=\"':/._ -]+\]", " ", regex=True, case=False)
    r["text"] = r.text.str.replace(r"\s+", " ", regex=True).str.strip()
    r = r[r.text.str.len() >= 10]
    r["game"] = r.appid.map(names)
    return r[["recommendationid", "appid", "game", "text"]].sort_values("recommendationid").reset_index(drop=True)


if __name__ == "__main__":
    a = p.parse_args()
    df = load(a)
    if a.ids:
        df = df[df.recommendationid.isin({int(x) for x in a.ids.read_text().split()})]
    i, n = map(int, a.shard.split("/"))
    df = df.iloc[i - 1::n]
    if a.limit:
        df = df.head(a.limit)
    from vllm import LLM
    extra = {"limit_mm_per_prompt": {"image": 0, "video": 0}} if a.text_only else {}
    if a.max_num_seqs:  # hybrid Mamba models (Qwen3.8) have fewer cache blocks than the default 1024
        extra["max_num_seqs"] = a.max_num_seqs
    llm = LLM(a.model, max_model_len=a.max_len, gpu_memory_utilization=0.85, seed=42, **extra)
    tok, MAX_REVIEW_TOKENS = llm.get_tokenizer(), a.max_len - a.max_tokens - 500
    CUT = 4000 if a.max_len <= 4096 else None
    suffix = "" if n == 1 else f"_part{i}of{n}"
    # One llm.chat call over 200k+ chats spends hours preparing them, so work in chunks;
    # each chunk is saved, and a rerun skips the chunks already on disk.
    tmp = a.dir / f"{a.out}{suffix}_chunks"
    tmp.mkdir(exist_ok=True)
    COLS = ["recommendationid", "aspect", "evidence", "polarity", "feature", "grounded"]
    sec, failed, failed_ids = 0.0, 0, []
    for c in range(0, len(df), CHUNK):
        f = tmp / f"{c // CHUNK:04d}.parquet"
        if f.exists():
            continue
        part = df.iloc[c:c + CHUNK]
        # 4,000 characters of Chinese or Russian can exceed the 4,096-token window, so also cap tokens
        # (system prompt ~400 + review 2,400 + answer 1,200 fits). English reviews never reach the cap.
        ids = tok([t[:CUT] for t in part.text], add_special_tokens=False)["input_ids"]
        texts = [tok.decode(x[:MAX_REVIEW_TOKENS]) if len(x) > MAX_REVIEW_TOKENS else t[:CUT]
                 for x, t in zip(ids, part.text)]
        chats = [[{"role": "system", "content": PROMPTS[a.prompt]},
                  {"role": "user", "content": f"Game: {g}\nReview: {t}"}]
                 for g, t in zip(part.game, texts)]
        t0 = time.time()
        outs = llm.chat(chats, params(a.max_tokens), chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        sec += time.time() - t0
        rows = []
        for rid, text, o in zip(part.recommendationid, part.text, outs):
            try:
                found = json.loads(o.outputs[0].text)["aspects"]
            except (json.JSONDecodeError, KeyError):
                failed += 1
                failed_ids.append(rid)
                continue
            seen, t = set(), norm(text)
            for x in found:
                if x["aspect"] in seen:
                    continue
                seen.add(x["aspect"])
                ev = norm(x["evidence"])
                rows.append({"recommendationid": rid, **x, "grounded": len(ev) >= 3 and ev in t})
        pd.DataFrame(rows, columns=COLS).astype({"feature": float}).to_parquet(f, index=False)
        print(f"chunk {c // CHUNK + 1}/{-(-len(df) // CHUNK)} done, {len(part) / (time.time() - t0):.1f} reviews/s", flush=True)
    if failed_ids:  # appended, so a resumed run keeps the ids from earlier chunks
        with open(a.dir / f"{a.out}{suffix}_failed_ids.txt", "a") as fh:
            fh.write("".join(f"{x}\n" for x in failed_ids))
    res = pd.concat([pd.read_parquet(f) for f in sorted(tmp.glob("*.parquet"))], ignore_index=True)
    res.to_parquet(a.dir / f"{a.out}{suffix}.parquet", index=False)
    stats = {"method": f"{a.model} prompt {a.prompt}", "reviews": len(df), "seconds": round(sec, 1),
             "reviews_per_sec": round(len(df) / sec, 1) if sec else None, "hardware": "1x H100 NVL",
             "json_failed": failed,  # chunks run in this call only "opinions": len(res),
             "evidence_not_verbatim": round(1 - res.grounded.mean(), 4) if len(res) else None,
             "reviews_with_aspect": round(res.recommendationid.nunique() / max(len(df), 1), 4)}
    (a.dir / f"{a.out}{suffix}_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
