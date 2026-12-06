"""Task 1 with a hosted model: the same prompt, schema and output as 03_absa_llm.py, sent to an
OpenAI-compatible endpoint (default: the NCHC GenAI service).

The API key is read from $NCHC_API_KEY or from ~/.config/nchc/api_key; it is never printed or saved.

Usage:
  python 03b_absa_api.py <processed_dir> --list-models
  python 03b_absa_api.py <processed_dir> --model <name> --ids ids.txt --out absa_api_qwen38_tune
"""
import argparse
import importlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

base = importlib.import_module("03_absa_llm")   # PROMPTS, SCHEMA, norm, load
COLS = ["recommendationid", "aspect", "evidence", "polarity", "feature", "grounded"]

p = argparse.ArgumentParser()
p.add_argument("dir", type=Path)
p.add_argument("--url", default="https://inner-medusa.genai.nchc.org.tw/v1")
p.add_argument("--model")
p.add_argument("--list-models", action="store_true")
p.add_argument("--prompt", choices=["v1", "v2"], default="v1")
p.add_argument("--input", choices=["sample", "full"], default="sample")
p.add_argument("--ids", type=Path)
p.add_argument("--limit", type=int)
p.add_argument("--workers", type=int, default=16)
p.add_argument("--max-tokens", type=int, default=1200)
p.add_argument("--no-thinking", action="store_true", help="send chat_template_kwargs enable_thinking=false")
p.add_argument("--out", default="absa_api")
p.add_argument("--chunk", type=int, default=500, help="reviews per saved chunk; a rerun skips saved chunks")
p.add_argument("--eval-players", action="store_true", help="only the val/test players' reviews, player by player")


def api_key():
    k = os.environ.get("NCHC_API_KEY")
    f = Path.home() / ".config/nchc/api_key"
    if not k and f.exists():
        k = f.read_text().strip()
    if not k:
        sys.exit("No API key: set NCHC_API_KEY or write it to ~/.config/nchc/api_key")
    return k


def call(session, a, text, game):
    """One review -> (aspects list or None, error message)."""
    body = {"model": a.model, "temperature": 0, "max_tokens": a.max_tokens,
            "messages": [{"role": "system", "content": base.PROMPTS[a.prompt]},
                         {"role": "user", "content": f"Game: {game}\nReview: {text[:4000]}"}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "aspects", "schema": base.SCHEMA, "strict": True}}}
    if a.no_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    for attempt in range(6):
        try:
            r = session.post(f"{a.url}/chat/completions", json=body, timeout=180)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            if r.status_code != 200:
                return None, f"HTTP {r.status_code}: {r.text[:200]}"
            msg = r.json()["choices"][0]["message"]["content"]
            return json.loads(msg)["aspects"], None
        except (requests.RequestException, json.JSONDecodeError, KeyError, TypeError) as e:
            err = f"{type(e).__name__}: {str(e)[:200]}"
            time.sleep(2 ** attempt)
    return None, err if "err" in locals() else "retries exhausted"


if __name__ == "__main__":
    a = p.parse_args()
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {api_key()}"
    if a.list_models:
        r = s.get(f"{a.url}/models", timeout=30)
        print(r.status_code, *[m["id"] for m in r.json().get("data", [])] if r.ok else [r.text[:300]], sep="\n")
        sys.exit()
    assert a.model, "--model is required (see --list-models)"

    df = base.load(argparse.Namespace(dir=a.dir, input=a.input))
    if a.ids:
        df = df[df.recommendationid.isin({int(x) for x in a.ids.read_text().split()})]
    if a.eval_players:
        # every training review of the val/test players, one player after another in a random player
        # order, so a run stopped early still gives complete profiles for the players it reached
        r = pd.read_parquet(a.dir / "reviews.parquet", columns=["recommendationid", "user"])
        users = pd.concat([pd.read_parquet(a.dir / f"{x}.parquet").user for x in ("val", "test")]).unique()
        order = pd.Series(range(len(users)), index=pd.Series(users).sample(frac=1, random_state=42).values)
        df = df.merge(r, on="recommendationid")
        df = df[df.user.isin(users)].assign(o=lambda x: x.user.map(order)).sort_values(["o", "recommendationid"])
    if a.limit:
        df = df.head(a.limit)

    tmp = a.dir / f"{a.out}_chunks"
    tmp.mkdir(exist_ok=True)
    sec, rows_all, errors, n_new = 0.0, [], [], 0
    for c in range(0, len(df), a.chunk):
        f = tmp / f"{c // a.chunk:05d}.parquet"
        if f.exists():  # done in an earlier run
            continue
        part = df.iloc[c:c + a.chunk]
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            outs = list(ex.map(lambda x: call(s, a, x[0], x[1]), zip(part.text, part.game)))
        sec += time.time() - t0
        rows, failed = [], []
        for rid, text, (found, err) in zip(part.recommendationid, part.text, outs):
            if found is None:
                errors.append(err)
                failed.append(rid)
                continue
            seen, t = set(), base.norm(text)
            for x in found:
                if x.get("aspect") in seen or x.get("aspect") not in base.ASPECTS:
                    continue
                seen.add(x["aspect"])
                ev = base.norm(str(x.get("evidence", "")))
                rows.append({"recommendationid": rid, **x, "grounded": len(ev) >= 3 and ev in t})
        pd.DataFrame(rows, columns=COLS).astype({"feature": float}).to_parquet(f, index=False)
        # which reviews this chunk covered (a review with no aspect has no row) and which failed
        f.with_suffix(".ids").write_text("\n".join(map(str, part.recommendationid)))
        f.with_suffix(".failed").write_text("\n".join(map(str, failed)))
        n_new += len(part)
        print(f"{time.strftime('%H:%M')} chunk {c // a.chunk + 1}/{-(-len(df) // a.chunk)}: "
              f"{len(part) / (time.time() - t0):.2f} reviews/s, {len(failed)} failed", flush=True)

    res = pd.concat([pd.read_parquet(f) for f in sorted(tmp.glob("*.parquet"))], ignore_index=True)
    res.to_parquet(a.dir / f"{a.out}.parquet", index=False)
    done = sum(len(f.read_text().split()) for f in tmp.glob("*.ids"))
    bad = sum(len(f.read_text().split()) for f in tmp.glob("*.failed"))
    stats = {"method": f"{a.model} via {a.url} prompt {a.prompt}", "reviews": done, "seconds_this_run": round(sec, 1),
             "reviews_per_sec": round(n_new / sec, 2) if sec else None, "hardware": "hosted API", "failed": bad,
             "first_errors": errors[:3], "opinions": len(res),
             "evidence_not_verbatim": round(1 - res.grounded.mean(), 4) if len(res) else None,
             "reviews_with_aspect": round(res.recommendationid.nunique() / max(done, 1), 4)}
    (a.dir / f"{a.out}_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
