# Aspect-aware Two-stage Game Recommendation on Steam

Big Data Analytics Techniques and Applications · Final Project · Group 02

在 Steam Dataset 2025 上做兩階段遊戲推薦。第一階段用協同過濾（CF）和語意檢索找候選遊戲。第二階段從玩家評論抽出「面向＋情感」（aspect-based sentiment analysis，ABSA），建立玩家和遊戲的 aspect profile，再用它重排候選。

Two-stage game recommendation on the Steam Dataset 2025: CF + semantic retrieval for candidates, then reranking with aspect-based sentiment profiles built from reviews.

**Demo:** https://cyh4157.github.io/BigData2026-FinalProject/

---

## 研究問題

- **RQ1**：從評論抽出的面向偏好，能不能讓推薦更準？在已經用了 review embedding 和 cross-encoder 之後，它還有沒有額外幫助？
- **RQ2**：玩家的偏好要從哪些評論來？只用 Recommended 的評論，和只用 Not Recommended 的評論，哪個比較好？
- 另外比較：LLM 和傳統方法的抽取準確度；換更大的 LLM 對推薦有沒有幫助；CF、語意檢索、Hybrid、AlphaFree 哪個候選檢索較好。

## 資料

- 來源：Fountain, D. (2025). *The Steam Dataset 2025* (v1.0.0). Zenodo. doi:10.5281/zenodo.17266923。原始資料 1.46 GB，不在 repo 裡，請自行下載。
- 只保留 game 和 DLC，每個（玩家, 遊戲）只留最新一則評論。
- 依時間切分：
  - 訓練：2025-08-12 之前
  - 驗證：8/12–8/18
  - 測試：8/19 之後
- 正解是時間窗內新增的 Recommended 評論。
- 規模：
  - 1,027,808 則互動，其中 690,796 則是訓練評論
  - 候選遊戲 86,360 款
  - 驗證 1,375 位玩家、2,359 個正解
  - 測試 2,126 位玩家、4,249 個正解
- 切分和投影片第 6 頁一致。所有參數只用驗證集挑，測試集只評一次。

## 方法流程

```
原始評論 ──► 01 清理與切分
              │
              ├─► 第 1、2 項：面向抽取（ABSA）
              │     LLM（Qwen3-8B / Qwen3.8-27B / gemma-4-31B / Kimi-K3）
              │     傳統方法（game-review-reader-small、關鍵字 + VADER）
              │     → 人工標註 100 則評準確度 → 全量抽取 → 玩家／遊戲 aspect profile
              │
              ├─► 第 3 項：候選檢索（Top-100）
              │     CF（ALS）、語意檢索（Qwen3-Embedding）、Hybrid；第 4 項另比較 AlphaFree
              │
              └─► 重排
                    Base（Hybrid 分數）+ review embedding + cross-encoder + aspect 匹配分數
```

11 個面向是：story、gameplay、difficulty、graphics、audio、controls、content、performance、price、multiplayer、atmosphere。

## 分工對應

| 項目（`老師建議`） | 內容 | 在 repo 的位置 |
|---|---|---|
| 1. LLM 面向抽取 | 用 LLM 抽面向和情感、比較模型、全量抽取、建 profile | `code/03*`、`10`、`11`、`13`、`14`；`deploy/`；`results/absa/` |
| 2. 傳統 ABSA | 用非 LLM 方法處理同一批評論，和 LLM 比較 | `code/04`、`05` |
| 3. 推薦 baseline | CF、語意檢索、Hybrid、review embedding、reranker | `code/06`–`09`；`results/recommendation/` |
| 4. 進階 CF | AlphaFree | `alphafree/`、`code/17` |
| 5. Aspect 整合 | profile 匹配、融合 | `code/12`、`16` 是起點；交接資料在 `handoff/` |

## 主要結果

完整數字和信賴區間見 [`results/README.md`](results/README.md)。

**面向抽取（人工標註 100 則，面向＋情感 F1）**

| Kimi-K3 | gemma-4-31B | Qwen3.8-27B | Qwen3-8B | reader-small | VADER |
|---|---|---|---|---|---|
| 0.680 | 0.665 | 0.639 | 0.551 | 0.489 | 0.461 |

- 三個較大的 LLM 都顯著優於 Qwen3-8B，也明顯優於兩個傳統方法。Qwen3-8B 顯著優於 VADER，但和 reader-small 的差距不顯著。
- Kimi-K3 最準，但每秒只能處理約 0.5 則，全量要好幾週，所以全量抽取用 Qwen3-8B（預設）和 Qwen3.8-27B。
- 用 AI 標註來調 prompt，在 AI 標註上顯著變好（+0.040），在人工標註上沒有變好（−0.037，不顯著），所以全量抽取維持用原本的 prompt。用 LLM 標註調 prompt，會把參考答案的偏差一起學進去。

**候選檢索（測試集 Recall@100）**

| CF（ALS） | 語意檢索 | Hybrid | AlphaFree（6 個 seed 平均） |
|---|---|---|---|
| 0.0310 | 0.0210 | **0.0377** | 0.0321 |

- Hybrid 顯著優於 CF 和語意檢索。
- AlphaFree 顯著優於語意檢索，但和 CF、Hybrid 沒有顯著差異，所以候選維持用 Hybrid。

**重排（抽樣式評估，控制評論數；測試 NDCG@10 / HR@10）**

| 方法 | NDCG@10 | HR@10 |
|---|---|---|
| Base（Hybrid） | 0.1292 | 0.2197 |
| + review embedding + cross-encoder | 0.1755 | 0.2965 |
| **再 + aspect** | **0.1895** | **0.3210** |

- **RQ1 成立**：在最強的組合上加 aspect，NDCG@10 仍顯著提高（+0.009 到 +0.019）。
- **RQ2**：Recommended 來源的 profile 比 Not Recommended 好（+0.0018 到 +0.0117）。但 Not Recommended 只涵蓋 43% 的玩家。
- 遊戲 profile 固定用 Qwen3.8-27B 時，玩家 profile 改用 Qwen3.8-27B 或 Kimi-K3 抽，在最強組合上都比 Qwen3-8B 好；這兩者之間沒有差別。遊戲和玩家 profile 最好用同一個模型。
- 把玩家偏好改成「逐遊戲取最高分」，沒有比「全歷史平均」好。

## 評估注意事項

- **完整排序幾乎測不出差異。** 測試目標只有 3.2% 進入 Hybrid 的 Top-100，所以重排改用抽樣式評估：1 個正解配 99 款評論數相近的遊戲（`09_sampled_eval.py --matched`）。
  - 抽樣式評估的數字不能和完整排序比。
  - 不控制評論數的版本（`sampled_results.csv`）會被灌水，不要引用。
- **評論數不代表熱門度。** 資料集每款遊戲最多 100 則評論，熱門遊戲的評論集中在約 30 天內。
- **84.2% 的玩家只有一則評論**，玩家 profile 很稀疏。
- **標註檔不要搞混。**
  - `absa_annotation.xlsx` 是 AI 標註（報告寫 "AI-labelled reference"）。
  - 人工標註以 `absa_annotation_human_final.xlsx`（100 則）為準。
- **AlphaFree 同一個 seed 重跑結果也會不同**（GPU 不完全可重現），請用多個 seed 的平均。

## 目錄 / Layout

```
code/                       程式，依編號執行（見下表）
  trace/                    程式導讀：逐步執行各支程式並印出中間變數（code/trace/README.md、code/TRACE_GUIDE.md）
alphafree/                  第 4 項 AlphaFree：對官方程式的 patch、steam2025 資料、安裝與執行腳本（alphafree/README.md）
results/                    所有實驗結果與說明（results/README.md）
  absa/                     ABSA 比較、prompt 調整、模型比較、profile
  recommendation/           檢索、重排、aspect 重排、AlphaFree 比較
handoff/                    給第 4、5 項與 Demo 的交接資料（handoff/README.md，中英說明）
  data/                     資料切分（train / val / test）
  absa/                     遊戲與玩家 aspect profile（Qwen3-8B 預設，*_q38 為 Qwen3.8-27B）
  recommendation/           候選清單、CF 向量、baseline 結果
  eval/                     統一評估 evaluate_sampled.py 與抽樣評估資料
  annotation/               第二位標註者用的空白標註表
deploy/                     三個 LLM 的部署步驟與腳本：qwen3-8b/、qwen3.8-27b/、kimi-k3/
demo/                       Demo 網頁的版面與模型服務腳本（網頁本身在 gh-pages 分支）
slides/                     結果投影片（Group02_results.pdf）與 HTML 原始檔
absa_annotation_human_final.xlsx  最終人工標註（100 則）
absa_annotation_human50.xlsx      先前的人工標註（50 則）
absa_annotation.xlsx              AI 標註（200 則，不是人工標註）
```

## 程式 / Code

依編號執行。每支程式開頭的說明有用法，伺服器設定見 [`deploy/README.md`](deploy/README.md)。

| 程式 | 做什麼 |
|---|---|
| `01_prepare.py` | 清理原始 CSV，做時間切分 |
| `02_sample_absa.py` | 抽 ABSA 比較用的評論和標註表 |
| `03_absa_llm.py` / `03b_absa_api.py` | 第 1 項：LLM 面向抽取（本地 vLLM／國網 API） |
| `04_absa_traditional.py` | 第 2 項：reader-small、關鍵字 + VADER |
| `05_compare_absa.py` | 比較 ABSA 方法，建小規模 profile |
| `06_embed.py` | 遊戲與評論的 embedding |
| `07_retrieval.py` | CF、語意檢索、Hybrid，產生 Top-100 候選 |
| `07b_retrieval_per_user.py` | 同 07，另存每位玩家的 recall（給 17 用） |
| `08_rerank.py` | 在 Top-100 上重排（review embedding、cross-encoder） |
| `09_sampled_eval.py` | 抽樣式重排評估 |
| `10_tune_absa.py` | prompt 調整 |
| `11_profiles_full.py` | 全量抽取結果 → 玩家／遊戲 profile |
| `12_aspect_rerank.py` | aspect 重排、RQ1、RQ2 |
| `13_compare_models.py` | 比較抽取模型（人工標註） |
| `14_player_profile_compare.py` | 玩家 profile 用哪個模型抽 |
| `15_annotator_agreement.py` | 標註者一致性 |
| `16_per_game_aspect.py` | 全歷史平均 vs 逐遊戲取最高分 |
| `17_alphafree_compare.py` | AlphaFree 和 CF／語意／Hybrid 比較 |
| `18_build_demo.py` | 產生 Demo 網頁（單一 HTML，版面在 `demo/template.html`） |

## 大檔案 / Large files (not in git)

下列檔案超過 15 MB，沒有放進 repo，另外放在 [Google Drive](https://drive.google.com/drive/folders/1UcopNBgYMI0MQ7wZ1DMRNflg5WuqT_2w?usp=drive_link)。下載後放回表中的路徑即可，程式不用改。
Files over 15 MB are stored separately (link above); put each one back at the path shown.

| 路徑 / Path | 大小 | 內容 |
|---|---|---|
| `results/absa/absa_llm_full.parquet` | 80 MB | Qwen3-8B 全量抽取（690,796 則評論的每個面向觀點） |
| `results/recommendation/cf_item_embeddings_f16.npz` | 26 MB | ALS 遊戲向量（256 維，float16） |
| `handoff/absa/absa_llm_full.parquet` | 80 MB | Qwen3-8B 全量抽取（690,796 則評論的每個面向觀點） |
| `handoff/absa/absa_llm_q38_full.parquet` | 54 MB | Qwen3.8-27B 全量抽取 |
| `handoff/data/interactions.parquet` | 18 MB | 所有互動紀錄（不含評論文字），含 split 欄位 |
| `handoff/data/items.parquet` | 25 MB | 86,360 款候選遊戲（名稱、類型、簡介） |
| `handoff/recommendation/cf_item_embeddings_f16.npz` | 26 MB | ALS 遊戲向量（256 維，float16） |

- `results/` 和 `handoff/` 的同名檔案內容相同，下載一份、複製到兩個位置即可。
- AlphaFree 的訓練輸出（6 個 seed 的候選清單、embedding、checkpoint）在 Drive 的 `server/AlphaFree/weights/`。

## 快速開始 / Quick start

用統一的抽樣式評估比較自己的方法：

```bash
pip install numpy pandas
cd handoff/eval
python evaluate_sampled.py baselines            # 目前的基準與最佳組合
python evaluate_sampled.py export               # 產生要評分的 (user, appid)
python evaluate_sampled.py score --val my_val.parquet --test my_test.parquet [--aspect q38]
```

- 交接資料的詳細說明見 [`handoff/README.md`](handoff/README.md)。
- 重跑 AlphaFree 見 [`alphafree/README.md`](alphafree/README.md)。
