"""Task 3: embed candidate games and training reviews (all languages) on GPUs 1-3.

Usage: CUDA_VISIBLE_DEVICES=1,2,3 python 06_embed.py <processed_dir> <hf_model> <tag>
Writes emb_items_<tag>.npy (row order = items.parquet) and
       emb_reviews_<tag>.npy + emb_reviews_index.parquet (train reviews with text).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

if __name__ == "__main__":
    d, name, tag = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    items = pd.read_parquet(d / "items.parquet")
    r = pd.read_parquet(d / "reviews.parquet", columns=["recommendationid", "user", "appid", "voted_up", "split", "review_text"])
    r = r[(r.split == "train") & r.appid.isin(items.appid) & (r.review_text.str.strip().str.len() >= 10)]
    r = r.reset_index(drop=True)
    r[["recommendationid", "user", "appid", "voted_up"]].to_parquet(d / "emb_reviews_index.parquet", index=False)

    m = SentenceTransformer(name, model_kwargs={"dtype": torch.float16})
    m.max_seq_length = 256
    pool = m.start_multi_process_pool([f"cuda:{i}" for i in range(torch.cuda.device_count())])
    for what, texts in (("items", items.text.tolist()), ("reviews", r.review_text.str.slice(0, 2000).tolist())):
        t0 = time.time()
        e = m.encode(texts, pool=pool, batch_size=256, normalize_embeddings=True, chunk_size=20000)
        np.save(d / f"emb_{what}_{tag}.npy", np.asarray(e, dtype=np.float16))
        print(f"{tag} {what}: {e.shape} in {time.time() - t0:.0f}s, finite={np.isfinite(e).all()}", flush=True)
    m.stop_multi_process_pool(pool)
