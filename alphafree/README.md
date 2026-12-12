# AlphaFree on Steam 2025

這個資料夾可以重建我們跑 AlphaFree 用的程式。結果見 `results/README.md` 的「AlphaFree 檢索」一節。

官方 AlphaFree repo（https://github.com/Minseojeonn/AlphaFree）沒有授權條款，所以這裡不放它的完整程式碼，只放我們對它的修改。`setup.sh` 會下載官方程式，再套上我們的修改。

| 檔案 | 內容 |
|---|---|
| `alphafree_steam2025.patch` | 對官方 commit `e838222` 的修改：`models/AlphaFree.py`、`models/base/RS.py`、`models/base/data.py`、`models/base/parse.py` |
| `overlay/` | 直接複製進 AlphaFree 資料夾的新檔案：`configs/steam2025.yaml`、`prepare_steam2025.py`、`README_steam2025.md`、轉好的資料 `data/steam2025/` |
| `setup.sh` | clone → 套 patch → 複製 overlay → 建 conda 環境 → 編譯 C++ evaluator |
| `run_steam2025.sh` | 前處理 → 1 epoch smoke test → 正式訓練（seed 42） |
| `run_seeds.sh` | 其他 seed（我們跑了 1–5） |

## 修改了什麼

- **組員**（steam2025 版）：
  - 訓練玩家至少要有幾個正例（`min_train_positives`）
  - 用 `seen_val.txt`、`seen_test.txt` 遮掉玩家看過的遊戲
  - 驗證集 early stopping
  - 輸出 Top-100 候選清單（parquet）和玩家／遊戲 embedding
  - 前處理的相似度改成不建完整的 item × item 矩陣，避免 86,360 款遊戲時記憶體不夠
- **我們補的兩處**：
  - `parse.py` 補上 `--min_train_positives` 參數（`data.py` 有用到，但原本沒加，會直接報錯）
  - `data.py` 可以用環境變數 `ALPHAFREE_LM` 換掉語言模型

## 執行

需要 Linux、NVIDIA GPU、conda、gcc 和 git。

```bash
bash alphafree/setup.sh AlphaFree          # 約 5 分鐘
cd AlphaFree
GPU=0 bash run_steam2025.sh > run_steam2025.log 2>&1    # 前處理約 26 分鐘，訓練約 7 分鐘（一張 H100）
bash run_seeds.sh 0 1 2 3 4 5 > seeds.log 2>&1          # 其他 seed
```

- 標題表示預設用 `unsloth/Meta-Llama-3.1-8B`，和 `meta-llama/Llama-3.1-8B` 是同一份權重，但不需要申請權限。要用官方版：先在 Hugging Face 取得權限並 `huggingface-cli login`，再設 `ALPHAFREE_LM=meta-llama/Llama-3.1-8B`。
- 前處理會產生 `data/steam2025/item_info/item_cf_embeds_LLAMA_array.npy`（1.4 GB）和 `data/steam2025/preprocessed_min2_kc3_llama/`（2.8 GB）。之後重跑會直接讀這些檔案。
- 每次訓練的輸出在 `weights/steam2025/AlphaFree/<時間>_<saveID>__…/`：
  - `alphafree_candidates_{val,test}.parquet`：每位玩家的 Top-100，`relevant` 欄表示是否命中
  - `alphafree_{user,item}_embeddings.npz`
  - `alphafree_results.csv`
  - checkpoint
- 我們跑完的輸出放在 Google Drive 的 `server/AlphaFree/weights/`，不含 smoke test 和兩個前處理大檔。
- **同一個 seed 重跑，結果不會完全相同**（GPU 運算不是完全可重現）。seed 42 跑了三次，測試 Recall@100 分別是 0.0329、0.0334、0.0338，best epoch 分別是 6、20、12；前兩次在原本的資料夾，第三次是用這個資料夾從零重建；三份程式逐檔相同。所以請用多個 seed 的平均（我們用 6 個），不要只看單次。

## 和 CF／語意檢索／Hybrid 比較

```bash
# 在 repo 的 code/ 底下，用 01–07 產生的 processed 資料夾
python 07b_retrieval_per_user.py ../processed bge qwen      # 每位玩家的 CF／語意／Hybrid recall
python 17_alphafree_compare.py ../processed <AlphaFree>/weights/steam2025/AlphaFree ../results/recommendation/alphafree_compare.csv
```

## 資料怎麼來的

`overlay/data/steam2025/` 是組員用 `prepare_steam2025.py` 從我們切好的資料轉出來的：

- 訓練集只取 Recommended 的評論
- 驗證、測試玩家和候選遊戲（86,360 款）跟 `code/07_retrieval.py` 相同
- `item_title.json` 是遊戲名稱，用來產生語言表示

已經轉好了，不用重跑。
