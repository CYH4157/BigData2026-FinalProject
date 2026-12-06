# Qwen3.8-27B-FP8（本地 vLLM）

比 Qwen3-8B 準（人工標註 F1 0.711 vs 0.647），但慢約 5 倍：1 張 H100 約 6.4 則/秒，3 張卡跑完 690,796 則約 10 小時。

Qwen3.8 需要較新的 vLLM，所以另建環境 `env3`，和 Qwen3-8B 的 `env` 分開。前提：已經跑過 `../qwen3-8b/setup_env.sh`（`env3` 用 `env` 的 Python 3.12 建立）。

## 1. 建環境：`setup_env.sh`

```bash
bash setup_env.sh
```

- **為什麼不用最新版 vLLM**：pip 預設的 vLLM 0.34 搭配 CUDA 13（torch cu130），我們的驅動 550 只支援到 CUDA 12.4，會出現 `NVIDIA driver too old`。所以改裝 GitHub release 上 vLLM 0.32.0 的 **cu129** wheel，torch 從 PyTorch 的 cu129 index 安裝。
- 裝完要移除 `torchcodec`：它需要 `libnvrtc.so.13`（CUDA 13），import 時會失敗，而文字模型用不到它。
- 模型約 30 GB（FP8）。

## 2. 執行時一定要設的環境變數

| 變數／參數 | 原因 |
|---|---|
| `VLLM_USE_DEEP_GEMM=0` | DeepGEMM 會檢查 `home_path`，在我們的環境 assertion 失敗 |
| `VLLM_USE_FLASHINFER_SAMPLER=0` | FlashInfer sampler 要現場編譯，需要 `nvcc`，伺服器沒有裝 CUDA toolkit |
| `--text-only` | Qwen3.8 是多模態模型，跳過視覺編碼器、不保留影像記憶體 |
| `--max-num-seqs 512` | 預設 1024 超過 Mamba cache 的 952 個 block，會啟動失敗；長評論重跑用 128 |

## 3. 小規模比較：`run_compare.sh`

253 則有標註的評論（`ids_253.txt` 在 repo 的 `results/absa/`），輸出 `absa_llm_qwen38_27b_tune.parquet`。用 `code/13_compare_models.py` 和其他模型比較。

## 4. 全量抽取：`run_full.sh`

流程和 Qwen3-8B 相同：三張卡各跑三分之一 → 長評論用 20k context 重跑 → `11_profiles_full.py --prefix absa_llm_q38_full --tag q38` → `12_aspect_rerank.py ... q38`。長評論清單我們直接沿用 Qwen3-8B 的那份；沒有的話用 `../qwen3-8b/make_long_ids.py --model Qwen/Qwen3.8-27B-FP8 --out absa_llm_q38_full` 產生。

```bash
bash run_full.sh
grep -h "^chunk" $ROOT/q38_full_?.log | tail -3
cat $ROOT/q38_post.log           # 最後一行 EXIT 0 代表成功
```

輸出：`absa_llm_q38_full.parquet`、`profile_game_q38.parquet`、`profile_player_q38.parquet`、`aspect_rerank_results_q38.csv`。
