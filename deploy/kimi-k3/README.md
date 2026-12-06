# Kimi-K3（國網 NCHC GenAI API）

四個模型裡最準（人工標註 F1 0.751，唯一顯著贏過 Qwen3-8B），但很慢：約 0.5 則/秒，瓶頸在服務端，加並行請求也沒用。全量 690,796 則約要 17 天，所以只跑了 253 則標註評論，以及驗證／測試玩家的全部訓練評論（約 36,000 則，用來比較玩家 profile）。

不需要 GPU，用 `code/03b_absa_api.py` 透過 OpenAI 相容的 `/chat/completions` 呼叫，`response_format` 用和本地模型相同的 JSON schema。

## 1. 放 API 金鑰：`setup_key.sh`

金鑰向國網申請。程式只從環境變數 `NCHC_API_KEY` 或檔案 `~/.config/nchc/api_key` 讀取，**不會印出，也不要寫進程式或 commit**。

```bash
bash setup_key.sh      # 會等你貼上金鑰：貼上、按 Enter、再按 Ctrl-D
```

確認可以連線、列出可用的模型（國網上沒有 Qwen）：

```bash
cd $ROOT/code && ../env/bin/python 03b_absa_api.py ../processed --list-models
```

## 2. 參數重點

| 參數 | 原因 |
|---|---|
| `--max-tokens 8000` | Kimi-K3 是推理模型，先產生數百到上千個推理 token；用預設 1,200 時推理就用完額度，回傳空內容 |
| `--workers 16`～`32` | 並行請求數；超過 16 速度幾乎不變 |
| `--chunk 500` | 每 500 則存一次，中斷後重跑會跳過已完成的 chunk |
| `--eval-players` | 只跑驗證／測試玩家的訓練評論，玩家隨機排序、一位一位跑完，所以中途停下也能得到完整的玩家 profile |

遇到 429 或 5xx 會自動以指數退避重試 6 次；仍失敗的評論記在每個 chunk 的 `.failed` 檔。

## 3. 執行

```bash
bash run_compare.sh        # 253 則標註評論 → absa_api_kimik3_tune.parquet（約 10 分鐘）
bash run_eval_players.sh   # 驗證／測試玩家的評論 → absa_api_kimik3_players.parquet（約 20 小時）
tail -3 $ROOT/kimi_players.log
```

gemma-4-31B-it 用同一支程式，`--model gemma-4-31B-it`、不加 `--max-tokens 8000`，約 29 則/秒。
