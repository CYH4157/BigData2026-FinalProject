# Aspect-aware Two-stage Game Recommendation on Steam

Big Data Analytics Techniques and Applications · Final Project · Group 02

在 Steam Dataset 2025 上做兩階段遊戲推薦：第一階段用協同過濾和語意檢索找候選，第二階段用評論的面向情感（ABSA）建立玩家與遊戲 profile 來重排。
Two-stage game recommendation on the Steam Dataset 2025: CF + semantic retrieval, then reranking with aspect-based sentiment profiles built from reviews.

## 目錄 / Layout

```
code/                       第 1–3 項的程式（01_prepare.py → 17_alphafree_compare.py）
  trace/                    程式導讀：逐步執行各支程式並印出中間變數（見 code/trace/README.md、code/TRACE_GUIDE.md）
alphafree/                  AlphaFree（第 3 項另一種檢索）：對官方程式的 patch、steam2025 資料、安裝與執行腳本（見 alphafree/README.md）
results/                    第 1–3 項的結果與說明（results/README.md 有完整數字）
  absa/                     ABSA 比較、prompt 調整、模型比較、profile
  recommendation/           檢索、重排、aspect 重排結果
handoff/                    給第 4、5 項與 Demo 的交接資料（handoff/README.md，中英說明）
  data/                     資料切分（train / val / test）
  absa/                     遊戲與玩家 aspect profile（Qwen3-8B 預設，*_q38 為 Qwen3.8-27B）
  recommendation/           候選清單、CF 向量、baseline 結果
  eval/                     統一評估 evaluate_sampled.py 與抽樣評估資料
deploy/                     三個 LLM 的部署步驟與腳本：qwen3-8b/、qwen3.8-27b/、kimi-k3/
slides/                     結果投影片（Group02_results.pdf）與 HTML 原始檔
absa_annotation_human_final.xlsx  最終人工標註（100 則）
absa_annotation_human50.xlsx  先前的人工標註（50 則）
absa_annotation.xlsx          標註表（含 AI-labelled reference，不是人工標註）
```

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

`results/` 和 `handoff/` 的同名檔案內容相同，下載一份、複製到兩個位置即可。
原始資料：Fountain, D. (2025). *The Steam Dataset 2025* (v1.0.0). Zenodo. doi:10.5281/zenodo.17266923（1.46 GB，請自行下載）。

## 怎麼用 / Quick start

```bash
pip install numpy pandas
cd handoff/eval
python evaluate_sampled.py baselines            # 目前的基準與最佳組合
python evaluate_sampled.py export               # 產生要評分的 (user, appid)
python evaluate_sampled.py score --val my_val.parquet --test my_test.parquet [--aspect q38]
```

詳細說明見 [`handoff/README.md`](handoff/README.md)；所有實驗數字見 [`results/README.md`](results/README.md)。
