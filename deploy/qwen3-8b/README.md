# Qwen3-8B（本地 vLLM）

全量 profile 的預設版本。1 張 H100 約 33 則/秒，3 張卡跑完 690,796 則約 2 小時。

## 1. 建環境：`setup_env.sh`

用 conda 建 Python 3.12 環境 `$ROOT/env`，裝 vLLM 0.11.0 和其他套件，再下載 Qwen3-8B 和 reader-small。

```bash
bash setup_env.sh
```

注意：`sentence-transformers` 新版會拉進 transformers 5，和 vLLM 0.11.0 不相容，所以腳本最後把 transformers 固定在 4.57.1。

## 2. 小規模比較：`run_compare.sh`

在比較用的 10,719 則評論，以及 253 則有標註的評論上跑 prompt v1（結果分別是 `absa_llm.parquet`、`absa_llm_v1_tune.parquet`）。`ids_253.txt` 在 repo 的 `results/absa/`，先複製到 `$ROOT/processed/`。

```bash
bash run_compare.sh
```

## 3. 全量抽取：`run_full.sh`

1. 每張 GPU 跑三分之一（`--shard 1/3`、`2/3`、`3/3`），各開一個 tmux。
2. 全部跑完後，`make_long_ids.py` 列出被截斷的長評論（約 4,900 則），在 GPU 1 用 `--max-len 20480 --max-tokens 3000` 重跑。
3. `11_profiles_full.py` 合併結果、替換長評論、建遊戲和玩家 profile；`12_aspect_rerank.py` 跑重排評估。

```bash
bash run_full.sh                 # 開始
tmux ls                          # 查看
grep -h "^chunk" $ROOT/absa_full_?.log | tail -3
cat $ROOT/absa_post.log          # 最後的 profile 與重排結果，最後一行 EXIT 0 代表成功
```

輸出：`absa_llm_full.parquet`、`profile_game_full.parquet`、`profile_player_full.parquet`、`aspect_rerank_results.csv`。
