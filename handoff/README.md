# Group 02 交接資料 / Handoff package

Steam Dataset 2025 上的 aspect-aware 兩階段遊戲推薦。這個資料夾放的是第 1–3 項的結果，給後續的模型、融合和 Demo 使用。
Aspect-aware two-stage game recommendation on the Steam Dataset 2025. This folder holds the outputs of tasks 1–3 for the later modelling, fusion and demo work.

> **兩個版本 / Two versions:** ABSA profile 有兩版，欄位完全相同，換檔名即可。
> Two versions of the aspect profiles, with identical columns; switch by file name.
>
> | 版本 / Version | 檔案 / Files | 特色 / Trade-off |
> |---|---|---|
> | **Qwen3-8B（預設 / default）** | `*_full.parquet`、npz 的 `aspect` | 涵蓋度高（194 萬觀點、77,195 款遊戲），最佳組合測試分數最高 / higher coverage, best test score in the full combination |
> | Qwen3.8-27B | `*_q38.parquet`、npz 的 `aspect_q38` | 抽取較準（人工標註 F1 0.711 vs 0.647），aspect 單獨加進 Base 的增益較大，但觀點較少（137 萬、70,372 款）/ more accurate, larger gain over Base, lower coverage |
>
> 兩版最佳組合的差距不顯著（測試 NDCG@10 0.1849 vs 0.1895，95% CI −0.010 ~ +0.001）。The two best combinations are not significantly different.
>
> **Kimi-K3 玩家 profile**（`profile_player_kimi.parquet`）：Kimi 只跑了驗證／測試玩家的評論，所以只有玩家 profile。搭配 Qwen3.8-27B 遊戲 profile 時，和 Qwen3.8-27B 玩家 profile 表現相同（差距不顯著），兩者都比 Qwen3-8B 玩家 profile 好。遊戲和玩家最好用同一個模型的 profile。

---

## 用途對照 / What to use for what

| 用途 / Use | 主要檔案 / Main files |
|---|---|
| Profile 匹配、面向權重、融合 | `absa/profile_*`、`eval/`、`recommendation/candidates_*_scored.parquet` |
| 圖模型（AlphaFree / LightGCN） | `data/`、`eval/`（用同一套評估比較），`recommendation/cf_*`（ALS baseline） |
| Demo / 投影片 | `absa/absa_llm_full.parquet`（引文 evidence）、`absa/reference_253/` |
| 第二位標註者（標註者一致性） | `annotation/`：空白標註表和步驟說明 |

**最重要的約定 / The one rule:** 大家都用 `data/` 的切分和 `eval/evaluate_sampled.py` 評分，數字才能放在同一張表。
Use the split in `data/` and score with `eval/evaluate_sampled.py`, so all numbers are comparable.

---

## 1. `data/` 資料切分 / Split

只保留 game 和 DLC；每個 (玩家, 遊戲) 只留最新一則評論。訓練：2025-08-12 之前；驗證：8/12–8/18；測試：8/19 之後。正解 = 在該時間窗內新增的 Recommended 評論。驗證／測試玩家至少有 3 個訓練正解，候選遊戲至少有 1 個訓練正解。數字和投影片第 6 頁一致（`split_stats.json`）。
Games and DLC only; latest review per (user, app). Train before 2025-08-12, val Aug 12–18, test from Aug 19. Positives = Recommended reviews created inside the window. Eval players have ≥3 training positives; candidates have ≥1.

| 檔案 / File | 欄位 / Columns | 說明 / Notes |
|---|---|---|
| `interactions.parquet` | recommendationid, user, appid, language, voted_up, timestamp_updated, split | 1,027,808 則，不含評論文字。**只能用 `split == "train"` 訓練。** Train only on `split == "train"`. |
| `items.parquet` | appid, name, type, short_description, genres, text | 86,360 款候選遊戲；`text` = 名稱 + 類型 + 簡介 |
| `val.parquet` / `test.parquet` | user, appid | 正解：驗證 1,375 人 2,359 個，測試 2,126 人 4,249 個 |

評論全文（339 MB）沒有放進來，需要的話另外索取。Full review text (339 MB) is available on request.

## 2. `absa/` 面向抽取與 profile / Aspect extraction and profiles

11 個面向：story, gameplay, difficulty, graphics, audio, controls, content, performance, price, multiplayer, atmosphere。

| 檔案 / File | 欄位 / Columns |
|---|---|
| `absa_llm_full.parquet`（Qwen3-8B）/ `absa_llm_q38_full.parquet`（Qwen3.8-27B） | recommendationid, aspect, evidence, polarity, feature, grounded |
| `profile_game_full.parquet` / `profile_game_q38.parquet` | appid, aspect, score, n, praise_share |
| `profile_player_full.parquet` / `profile_player_q38.parquet` / `profile_player_kimi.parquet`（Kimi-K3，只有玩家） | user, aspect, score, n, source |

- **`absa_llm_full`**：全部 690,796 則訓練評論（所有語言）。`polarity` ∈ praise / complaint / neutral；`feature` ∈ {−1, −0.5, 0, 0.5, 1}；`evidence` 是模型引用的原文片段，`grounded` = 引文是否真的出現在評論裡（約 87% 是）。
- **`feature` 的意思 / meaning of `feature`**：difficulty 是 easy(−1) ↔ hard(+1)，content 是 short(−1) ↔ long(+1)，**其他面向是品質** terrible(−1) ↔ amazing(+1)。
- **遊戲 profile**：該遊戲所有訓練評論的 `feature` 平均（`n` = 幾則評論提到）。涵蓋 77,195 / 86,360 款（q38：70,372）。`n` 小的分數不穩定，我們用 n / (n + 3) 縮小。
- **玩家 profile**：玩家訓練評論的 `polarity × feature` 平均，只算驗證／測試玩家（2,952 人中 2,856 人有；q38：2,734）。`source` = all / recommended / not_recommended（RQ2 用）。
- **⚠ 注意 / Caution**：difficulty 和 content 的玩家分數是**方向**（喜歡難／長 → 正）。其他面向的玩家分數是**在意程度**：稱讚好劇情（+1 × +0.5）和抱怨爛劇情（−1 × −0.5）都得正值。所以「玩家 × 遊戲」的內積代表「玩家在意的面向，這款遊戲做得好不好」。這個匹配方式還有改進空間。
  For difficulty/content the player score is a direction; for the other aspects it measures how much the player cares, not which way.

`reference_253/`：253 則有標註的評論上，六種方法（Qwen3-8B、Qwen3.8-27B、gemma-4-31B、Kimi-K3、reader-small、VADER）的抽取結果、原文（`reviews_253.parquet`）和比較表（`model_comparison.csv`）。**只涵蓋這 253 則**，適合報告和 Demo 舉例，不能拿來建 profile。
Outputs of six extractors on the 253 labelled reviews only; for the report and demo examples, not for profiles.

## 3. `recommendation/` 第 3 項 baseline

| 檔案 / File | 說明 / Notes |
|---|---|
| `candidates_{val,test}_scored.parquet` | 每位玩家 hybrid 檢索的 Top-100：user, appid, rank, hybrid, cf, semantic, relevant, review_bge, review_qwen, cross |
| `cf_user_embeddings.npz`、`cf_item_embeddings_f16.npz` | ALS（256 維，f=256, reg=10, alpha=40）的玩家／遊戲向量；鍵 `user`/`appid` + `emb` |
| `retrieval_results.csv` | 完整排序 Recall@100：CF 0.031、語意 0.021、hybrid 0.038（測試集） |
| `sampled_results_matched.csv`、`aspect_rerank_results.csv`（Qwen3-8B）、`aspect_rerank_results_q38.csv`（Qwen3.8-27B） | 抽樣評估的重排結果 |
| `player_profile_comparison{,_ci}.csv` | 遊戲 profile 固定 Qwen3.8-27B，比較三種玩家 profile（Qwen3-8B、Qwen3.8-27B、Kimi-K3） |

完整排序的 Recall@100 很低，Top-100 只涵蓋 3.2% 的測試正解，所以重排改用下面的抽樣評估。
Full-ranking recall is low (Top-100 holds 3.2% of test positives), so reranking is evaluated with the sampled protocol below.

## 4. `eval/` 統一評估 / Shared evaluation

每個正解配 99 款**訓練評論數相近**的未互動遊戲（不控制評論數的話，「只看評論數」就能拿到和模型差不多的分數）。指標 HR@10、NDCG@10，先對每位玩家平均。亂猜 HR@10 = 0.10。報告要寫明是 sampled evaluation。
Each positive is ranked against 99 unseen games with a similar number of training reviews. Report it as a sampled evaluation.

```
cd eval
python evaluate_sampled.py baselines                     # 目前的基準
python evaluate_sampled.py export                        # 產生 pairs_val / pairs_test：要評分的 (user, appid)
# 用你的方法替每一對打分，存成 parquet：user, appid, score（越高越推薦）
python evaluate_sampled.py score --val my_val.parquet --test my_test.parquet
python evaluate_sampled.py score --val my_val.parquet --test my_test.parquet --aspect q38   # 「目前最佳」改用 Qwen3.8-27B 的 aspect
```

會印出：你的方法單獨、和 Base 融合、和目前最佳融合（權重只用驗證集挑），以及對 Base 和目前最佳的成對 bootstrap 95% CI。需要 numpy、pandas。
`sampled_{val,test}_matched.npz` 內含每個清單的 user、appid（第 0 欄是正解）和已算好的特徵：cf, semantic, hybrid, count, review_bge, review_qwen, cross, aspect（Qwen3-8B）, aspect_q38（Qwen3.8-27B）。

**目前結果（測試集）/ Current results (test):**

| 方法 / Method | NDCG@10 | HR@10 |
|---|---|---|
| 只看評論數（檢查用） | 0.033 | 0.079 |
| CF（ALS） | 0.097 | 0.159 |
| 語意檢索 | 0.109 | 0.199 |
| Base（hybrid） | 0.129 | 0.220 |
| + review embedding + cross-encoder | 0.176 | 0.297 |
| **+ aspect（Qwen3-8B，目前最佳）** | **0.190** | **0.321** |
| + aspect（Qwen3.8-27B） | 0.185 | 0.317 |
| Base + aspect（Qwen3-8B / Qwen3.8-27B） | 0.142 / 0.148 | 0.242 / 0.258 |

## 5. 其他注意事項 / Notes

- 每款遊戲在資料集裡最多 100 則評論，熱門遊戲的評論集中在約 30 天內，所以**評論數不代表熱門度**。
- 84% 的玩家只有一則評論，玩家歷史很稀疏。
- ABSA 準確度用 50 則人工標註驗證（`reference_253/model_comparison.csv`）。另有 200 則是 AI（Claude）標註，報告要寫 "AI-labelled reference"，不能說是人工標註。
- 資料來源：Fountain, D. (2025). The Steam Dataset 2025 (v1.0.0). Zenodo. doi:10.5281/zenodo.17266923
