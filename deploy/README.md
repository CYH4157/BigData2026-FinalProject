# 模型部署 / Model deployment

第 1 項用了三個 LLM 做面向抽取（ABSA）。三個都用同一個 prompt（v1）、同一個 JSON schema、同一種輸出格式，所以結果可以直接比較。
Three LLMs were used for task 1. All share the same prompt (v1), JSON schema and output format.

| 目錄 | 模型 | 執行方式 | 環境 | 速度 | 跑了什麼 |
|---|---|---|---|---|---|
| [`qwen3-8b/`](qwen3-8b/) | Qwen/Qwen3-8B | 本地 vLLM，1 張 H100 一個程序 | `env`：vLLM 0.11.0、torch 2.8.0+cu128、transformers 4.57.1 | 約 33 則/秒/卡 | 比較集 + 全部 690,796 則 |
| [`qwen3.8-27b/`](qwen3.8-27b/) | Qwen/Qwen3.8-27B-FP8 | 本地 vLLM，1 張 H100 一個程序 | `env3`：vLLM 0.32.0+cu129、torch 2.13.0+cu129 | 約 6.4 則/秒/卡 | 253 則標註 + 全部 690,796 則 |
| [`kimi-k3/`](kimi-k3/) | Kimi-K3（推理模型） | 國網 NCHC GenAI API（OpenAI 相容） | `env`（只需 requests、pandas） | 約 0.5 則/秒（服務端瓶頸） | 253 則標註 + 驗證／測試玩家的評論 |

gemma-4-31B-it 也走同一個 API，用法和 Kimi-K3 相同（換 `--model`，不用 `--max-tokens 8000`）。

## 共同前提 / Common setup

- **硬體**：4 × NVIDIA H100 NVL（94 GB），驅動 550（CUDA 12.4）。我們的機器 GPU 0 故障，所以只用 GPU 1–3，環境裡放了 `sitecustomize.py` 強制排除 GPU 0（見 `qwen3-8b/setup_env.sh`）。你的機器沒有這個問題的話可以拿掉，並把腳本裡的 `GPUS="1 2 3"` 改成自己的卡號。
- **目錄**：所有腳本預設 `ROOT=$HOME/bigdata_final`，底下要有：
  ```
  $ROOT/code/        這個 repo 的 code/
  $ROOT/processed/   code/01_prepare.py 產生的資料（reviews.parquet、items.parquet、val/test.parquet 等）
  $ROOT/hf/          Hugging Face 快取（HF_HOME），模型下載到這裡
  ```
  可以用環境變數覆蓋：`ROOT=/path/to/dir bash run_full.sh`。
- **長時間工作用 tmux**：全量抽取要好幾小時，腳本都用 `tmux new-session -d` 在背景跑，斷線不會中斷。紀錄檔寫在 `$ROOT/*.log`。
- **續跑**：`03_absa_llm.py` 每 10,000 則存一個 chunk，`03b_absa_api.py` 每 500 則存一個；中斷後用同樣的指令重跑會跳過已完成的部分。
- **輸出**：`processed/<out>.parquet`，欄位 recommendationid, aspect, evidence, polarity, feature, grounded；另有 `<out>_stats.json`（速度、失敗數）。全量結果接著用 `code/11_profiles_full.py` 建 profile、`code/12_aspect_rerank.py` 評估重排。

## 遇到的問題 / Problems we hit

| 問題 | 解法 |
|---|---|
| 一次丟 23 萬則給 `llm.chat` 卡住 30 分鐘以上 | 改成每 10,000 則一批，並可續跑 |
| 長評論（中文、俄文）超過 4,096 token | 先截斷跑完，再把被截的評論用 20k context 重跑（`make_long_ids.py`） |
| 長評論重跑有些 JSON 不完整 | `--max-tokens 3000`；仍失敗的保留截斷版的結果 |
| vLLM 0.34 需要 CUDA 13，驅動太舊 | 改裝 vLLM 0.32.0 的 cu129 wheel（見 `qwen3.8-27b/`） |
| Qwen3.8-27B 的其他錯誤 | 見 `qwen3.8-27b/README.md` |
| Kimi-K3 回傳空內容 | 推理把 1,200 token 用完了，改 `--max-tokens 8000` |
