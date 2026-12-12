# 第 1–3 項初步結果（2026-12-05 更新）

資料切分和投影片第 6 頁完全一致。所有參數只用驗證集挑選，測試集只評一次。

## 第 1、2 項：ABSA 比較，人工標註（n=50）

標註表 `absa_annotation_human50.xlsx` 共 50 則。

| 方法 | 面向 precision | 面向 recall | 面向 F1 | 情感正確率 | 面向＋情感 F1（95% CI） | 難易／長短正確率 |
|---|---|---|---|---|---|---|
| **Qwen3-8B** | 0.724 | **0.785** | **0.753** | **0.893** | **0.673（0.589–0.753）** | 0.875（n=16） |
| game-review-reader-small + 規則 | **0.840** | 0.589 | 0.692 | 0.778 | 0.538（0.446–0.622） | 0.727（n=11） |
| 關鍵字 + VADER + 規則 | 0.819 | 0.551 | 0.659 | 0.746 | 0.492（0.391–0.593） | 0.786（n=14） |

人工label版：LLM 在「面向＋情感」上領先，但兩個信賴區間仍略有重疊。小模型 precision 最高、recall 最低：它答得保守，漏抓較多。

## 第 1、2 項：ABSA 比較，AI 標註（n=200）

參考答案是 **AI 標註**，報告中要寫 "AI-labelled reference"。

| 方法 | 面向 precision | 面向 recall | 面向 F1 | 情感正確率 | 面向＋情感 F1（95% CI） | 難易／長短正確率 |
|---|---|---|---|---|---|---|
| Qwen3-8B | 0.554 | 0.783 | 0.649 | 0.887 | 0.575（0.532–0.619） | 0.810（n=63） |
| game-review-reader-small + 規則 | 0.863 | 0.611 | 0.715 | 0.818 | 0.585（0.534–0.633） | 0.367（n=30） |
| 關鍵字 + VADER + 規則 | 0.786 | 0.611 | 0.688 | 0.655 | 0.450（0.394–0.509） | 0.686（n=35） |

速度：33.1 則/秒（1 張 H100）、19.2 則/秒（CPU）、2,831 則/秒（CPU）。硬體不同，不能直接比。

## 第 1 項：Prompt 調整（`code/10_tune_absa.py`，結果 `absa/prompt_tuning.csv`）

LLM 在 AI 標註上 precision 偏低（508 個預測對 360 個答案），所以試了較嚴格的 prompt v2（逐一定義面向，並規定整體評價、開發者、更新、願望都不算面向），再加上「引文必須真的出現在評論裡」的過濾（grounded）。只用 AI 標註的 200 則挑選，人工 47 則只評一次。

| 版本 | AI 標註 dev：precision | recall | 面向＋情感 F1 | 人工 test：precision | recall | 面向＋情感 F1 |
|---|---|---|---|---|---|---|
| v1（原本） | 0.557 | 0.786 | 0.578 | 0.726 | 0.787 | **0.676** |
| v1 + grounded | 0.584 | 0.781 | 0.592 | — | — | — |
| v2 | 0.616 | 0.747 | 0.595 | — | — | — |
| v2 + grounded（dev 最佳） | 0.668 | 0.742 | **0.618** | 0.725 | 0.685 | 0.638 |

成對 bootstrap：v2+grounded 減 v1，在 AI 標註上 +0.040（95% CI +0.002 到 +0.078），在人工標註上 −0.037（−0.095 到 +0.014）。**調整沒有轉移到人工標註**：AI 標註本身比人工標註嚴格，v2 是在學 AI 標註的風格，人工標註者會算進去的面向反而被漏掉（recall 掉 0.10）。因此全量抽取維持用 v1；每一列都保留 `grounded` 欄位，需要時可以再過濾。報告可以把這當成一個發現：用 LLM 標註當參考答案來調 prompt，會把參考答案的偏差一起學進去。

## 最終人工標註：100 則（`absa_annotation_human_final.xlsx`，結果 `absa/model_comparison_final.csv`）

人工標註擴充為 100 則：原本的 50 則（重新標註並確認），加上新抽的 50 則（`absa/ids_new50.txt`）。新的 50 則從樣本中隨機抽出，不在原本 253 則、也不在調 prompt 用的 200 則開發集裡。四個 LLM 用同樣設定（prompt v1）另外跑這 50 則（`absa/*_new50.parquet`）；reader-small 和 VADER 原本就涵蓋全部樣本。共 223 個人工標註面向。

| 模型 | precision | recall | 面向 F1 | 面向＋情感 F1（95% CI） | 和 Qwen3-8B 的差（95% CI） |
|---|---|---|---|---|---|
| Qwen3-8B | 0.601 | 0.709 | 0.650 | 0.551（0.494–0.607） | — |
| Qwen3.8-27B（FP8） | 0.782 | 0.677 | 0.726 | 0.639（0.575–0.699） | **+0.032 到 +0.142** |
| gemma-4-31B-it | **0.792** | 0.682 | 0.733 | 0.665（0.604–0.722） | **+0.062 到 +0.169** |
| **Kimi-K3**（推理模型） | 0.772 | **0.776** | **0.774** | **0.680（0.622–0.734）** | **+0.076 到 +0.180** |
| reader-small + 規則 | 0.745 | 0.484 | 0.587 | 0.489（0.428–0.549） | −0.129 到 +0.006 |
| 關鍵字 + VADER | 0.780 | 0.525 | 0.627 | 0.461（0.384–0.532） | −0.171 到 −0.012 |

- 樣本加倍後信賴區間變窄，三個較大的 LLM 都顯著優於 Qwen3-8B；LLM 整體仍優於兩個非 LLM 方法。
- 兩半的分數差距明顯（例如 Kimi-K3：原 50 則 0.563，新 50 則 0.806；Qwen3-8B：0.508 對 0.593），每個方法都是新 50 則較高。兩半的評論和標註者都不同，無法區分是哪個造成的。
- 重現：`python code/13_compare_models.py results/absa absa_annotation_human_final.xlsx absa_annotation.xlsx model_comparison_final.csv`。人工標註表若含新 50 則、但缺少某個 LLM 的 `_new50` 結果，程式會直接停止，不會把缺的評論當成「沒有面向」。

以下是先前 n=50 的結果，保留供對照。

## 第 1 項：換更大的 LLM（`code/13_compare_models.py`，結果 `absa/model_comparison.csv`）

同一個 prompt（v1）、同樣 253 則評論。人工標註補了 3 則新評論（第 52–54 列，使用者自己標，沒有問 Claude），所以人工評分是 n=50；Qwen3-8B 在 n=50 上是 0.647（n=47 時 0.676，新加的 3 則它表現較差）。

| 模型 | 執行方式 | 人工 precision | 人工 recall | 人工 面向＋情感 F1（95% CI） | 和 Qwen3-8B 的差（95% CI） | AI 標註 F1 | 速度 |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 本地 1×H100 | 0.696 | 0.770 | 0.647（0.557–0.724） | — | 0.578 | 約 30 則/秒 |
| Qwen3.8-27B（FP8） | 本地 1×H100 | 0.847 | 0.735 | 0.711（0.628–0.786） | −0.014 到 +0.151 | 0.770 | 5 則/秒（只跑 253 則，批次小，全量會較快） |
| gemma-4-31B-it | 國網 API | 0.894 | 0.743 | 0.725（0.645–0.796） | −0.003 到 +0.154 | 0.778 | 29 則/秒（16 個並行請求） |
| **Kimi-K3**（推理模型） | 國網 API | 0.845 | **0.867** | **0.751（0.667–0.821）** | **+0.032 到 +0.181** | **0.805** | 0.5 則/秒 |
| reader-small + 規則 | CPU | 0.844 | 0.575 | 0.537 | −0.203 到 −0.014 | 0.585 | 19 則/秒 |
| 關鍵字 + VADER | CPU | 0.797 | 0.522 | 0.471 | −0.298 到 −0.056 | 0.450 | 2,831 則/秒 |

- 三個較大的模型都比 Qwen3-8B 好，主要是 precision 從 0.70 提高到 0.85–0.89（少抓不存在的面向）。只有 Kimi-K3 在人工標註上顯著較好，它也是唯一 recall 同時提高的。
- 27B／31B 的兩個模型和 Kimi 差距不大，但 Kimi 慢 10 倍以上（每則先推理數百個 token）：全量 69 萬則要好幾週，不可行。
- 本地 Qwen3.8-27B 用新環境 `env3`（vLLM 0.32.0 + CUDA 12.9；伺服器驅動只到 CUDA 12.4，vLLM 0.34 的 CUDA 13 版不能用）。必須設定 `VLLM_USE_DEEP_GEMM=0 VLLM_USE_FLASHINFER_SAMPLER=0`（伺服器沒有 nvcc），並加 `--text-only --max-num-seqs 512`。
- API 金鑰放在伺服器 `~/.config/nchc/api_key`（權限 600），`code/03b_absa_api.py` 只從那裡讀。國網 API 上沒有 Qwen 模型。

## 第 1 項：全量抽取與完整 profile（`code/03_absa_llm.py --input full`、`code/11_profiles_full.py`）

- Qwen3-8B、prompt v1，跑全部 690,796 則訓練評論（所有語言）。用 vLLM，三張 H100 各跑三分之一，每批 1 萬則並存檔，合計約 100 則/秒。
- 超過 4,000 字元或超過 2,400 token 的 4,865 則長評，用 20k token 的上下文完整重跑（`absa_llm_full_long`）。其中 211 則重跑後仍無法解析 JSON，保留截斷版的結果。
- 結果：1,944,980 個面向意見，88.8% 的評論至少有一個面向；約 13% 的引文不是原文照抄（多語言評論較多）。
- 遊戲 profile：77,195 / 86,360 款候選遊戲（89%），平均 6.2 個面向。
- 玩家 profile（驗證＋測試 2,952 人），三種來源：

| 來源 | 有 profile 的玩家 | 每人面向數 | 只來自一則評論 |
|---|---|---|---|
| 全部評論 | 2,856（97%） | 7.7 | 31% |
| Recommended 評論 | 2,851（97%） | 7.4 | 35% |
| Not Recommended 評論 | 1,273（43%） | 6.2 | 53% |

檔案：`absa/absa_llm_full.parquet`（每則評論的面向，含 `grounded` 欄位）、`absa/profile_game_full.parquet`（appid, aspect, score, n, praise_share）、`absa/profile_player_full.parquet`（user, aspect, score, n, source）。

## 第 1–3 項：Aspect 重排（`code/12_aspect_rerank.py`，結果 `recommendation/aspect_rerank_results.csv`）

簡單版本，給第 5 項當起點。aspect 分數 = Σ 面向（玩家偏好 × 遊戲面向分數），遊戲分數依評論數縮小（n / (n + 3)）。沿用控制評論數的抽樣式評估，權重只用驗證集挑。

| 方法 | NDCG@10 | HR@10 | 加 aspect 的 NDCG 增益（95% CI） |
|---|---|---|---|
| 只用 aspect | 0.0720 | 0.1532 | — |
| Base（整合） | 0.1292 | 0.2197 | — |
| Base + aspect | 0.1415 | 0.2418 | +0.007 到 +0.018 |
| Base + review embedding | 0.1598 | 0.2754 | — |
| Base + review embedding + aspect | 0.1753 | 0.3003 | +0.011 到 +0.021 |
| Base + review embedding + cross-encoder | 0.1755 | 0.2965 | — |
| **上一列 + aspect** | **0.1895** | **0.3210** | **+0.009 到 +0.019** |

- **RQ1：**aspect 在最強的組合上仍有顯著增益，代表它提供 review embedding 和 cross-encoder 沒有的資訊。
- **RQ2：**Base + aspect，Recommended 來源 0.1427，Not Recommended 來源 0.1360，兩者相減 +0.0018 到 +0.0117（顯著）。但 Not Recommended 只涵蓋 43% 的玩家，要再用兩種評論都有的玩家確認。
- 抽樣式評估的數字不能和完整排序比。

### 玩家偏好：全歷史平均 vs 逐遊戲取最高分（`code/16_per_game_aspect.py`，結果 `recommendation/per_game_aspect_results.csv`）

- **方法一｜全歷史平均**：上表的做法，玩家所有訓練評論的面向偏好按面向取平均，得到一個向量。
- **方法二｜逐遊戲取最高分**：玩家每款有面向資料的歷史遊戲各保留一個偏好向量；候選遊戲和每個向量各算一次匹配分數，取最高分，小於 0 記為 0。
- 兩者共用同一份遊戲面向資料（n / (n + 3) 縮小）和同樣的抽樣式評估，權重只用驗證集挑。玩家平均有 11.3 款（中位數 5 款）有面向資料的歷史遊戲。

| 設定 | 方法一 NDCG@10 | 方法二 NDCG@10 | 方法二 − 方法一（95% CI） |
|---|---|---|---|
| 只用 aspect | 0.0720 | 0.0740 | −0.0028 到 +0.0073 |
| Base + aspect | **0.1415** | 0.1393 | −0.0058 到 +0.0015 |
| Base + review embedding + cross-encoder + aspect | **0.1895** | 0.1836 | **−0.0100 到 −0.0017** |

- 逐遊戲保留偏好**沒有改善** Top-10：前兩組沒有顯著差異，最完整的組合方法二顯著較差（HR@10 0.3111 對 0.3210）。兩種方法都仍比不加 aspect 好。
- 「小於 0 記為 0」只影響 4.6% 的配對；不設下限時 Base + aspect 為 0.1404，結論相同。
- 可能原因：歷史遊戲多時，候選遊戲幾乎總能和其中一款相似，取最高分會降低區分度；單一遊戲的偏好通常只來自一則評論，比全歷史平均更雜訊。

### 兩個版本：Qwen3.8-27B 全量 profile（`--prefix absa_llm_q38_full --tag q38`，結果 `recommendation/aspect_rerank_results_q38.csv`）

同樣的 prompt 和流程，換成 Qwen3.8-27B（FP8，3 張 H100，約 6.4 則/秒）。交接資料兩版都放，**預設是 Qwen3-8B**。

| | Qwen3-8B（預設） | Qwen3.8-27B |
|---|---|---|
| 人工標註 Joint F1（n=50） | 0.647 | 0.711 |
| 觀點數 | 1,944,980 | 1,373,375 |
| 有 profile 的遊戲 | 77,195 | 70,372 |
| 有 profile 的玩家（全部評論） | 2,856 | 2,734 |
| 測試配對有 aspect 分數 | 90% | 82% |
| 只用 aspect（NDCG@10） | 0.0720 | 0.0838 |
| Base + aspect（NDCG@10 / HR@10） | 0.1415 / 0.2418 | **0.1476 / 0.2576** |
| 加 aspect 的增益（95% CI） | +0.007 到 +0.018 | +0.013 到 +0.024 |
| Base + review + cross + aspect（NDCG@10 / HR@10） | **0.1895 / 0.3210** | 0.1849 / 0.3169 |
| RQ2：Recommended − Not Recommended（95% CI） | +0.0018 到 +0.0117 | +0.0028 到 +0.0152 |

- 抽取較準的 27B 讓 aspect 單獨使用、和 Base 融合時都更好，但它比較保守、觀點少約 30%，涵蓋度較低。
- 最強組合兩版差距不顯著：27B − 8B 為 −0.0101 到 +0.0009（成對 bootstrap）。驗證集反而是 27B 較高（0.2385 vs 0.2319）。
- 兩版的 RQ1、RQ2 結論一致。

### 玩家 profile 用哪個模型抽？Kimi-K3 vs Qwen3.8-27B vs Qwen3-8B（`code/14_player_profile_compare.py`，結果 `recommendation/player_profile_comparison{,_ci}.csv`）

Kimi-K3 太慢，只跑了驗證／測試玩家的全部訓練評論（36,312 則，97,138 個觀點，`absa/absa_api_kimik3_players.parquet`），所以只能建玩家 profile（`absa/profile_player_kimi.parquet`）。這裡**遊戲 profile 固定用 Qwen3.8-27B**，只換玩家 profile。為了公平，主要數字只算三版都有玩家 profile 的 1,972 位測試玩家（CI 也是）。

| 玩家 profile | 有 profile 的玩家 | 只用 aspect | Base + aspect | Base + review + cross + aspect |
|---|---|---|---|---|
| Qwen3-8B | 2,856 | 0.0848 | 0.1482 | 0.1800 |
| Qwen3.8-27B | 2,734 | 0.0863 | 0.1492 | **0.1872** |
| Kimi-K3 | 2,833 | **0.0903** | **0.1501** | 0.1862 |
| 不用 aspect | — | — | 0.1294（Base） | 0.1773 |

（測試 NDCG@10，1,972 位共同玩家）

成對 bootstrap（NDCG@10 差，95% CI）：

| 比較 | Base + aspect | Base + review + cross + aspect |
|---|---|---|
| Kimi-K3 − Qwen3.8-27B | +0.0009（−0.0027 到 +0.0046） | −0.0010（−0.0043 到 +0.0023） |
| Kimi-K3 − Qwen3-8B | +0.0019（−0.0030 到 +0.0069） | **+0.0062（+0.0008 到 +0.0117）** |
| Qwen3.8-27B − Qwen3-8B | +0.0011（−0.0042 到 +0.0059） | **+0.0072（+0.0017 到 +0.0128）** |
| 加 aspect 的增益（Kimi-K3） | +0.0208（+0.0141 到 +0.0272） | +0.0089（+0.0018 到 +0.0161） |

- 在最強的組合裡，用 27B 或 Kimi 抽的玩家 profile 都顯著比 Qwen3-8B 好；但 Kimi 和 27B 之間沒有差別。抽取準確度提升到 27B 的程度後，對推薦就沒有額外幫助了。
- 只用 aspect 時 Kimi 最高（0.0903），但加進其他訊號後優勢消失。
- 遊戲和玩家 profile 混用不同模型會變差：Qwen3-8B 玩家 + 27B 遊戲的最強組合是 0.1772（全部玩家），低於兩邊都用 Qwen3-8B 的 0.1895。兩邊用同一個模型比較好。
- RQ2 在三版都成立（Recommended − Not Recommended：Qwen3-8B +0.0129、27B +0.0096、Kimi +0.0128，CI 都不含 0）。
- Kimi 有 82 則評論回傳空內容（推理用完 token），只佔 0.2%，不補跑，直接排除。

## 第 3 項：檢索 Recall@100（測試集 2,126 位玩家、86,360 款候選）

| 方法 | 驗證集 | 測試集 |
|---|---|---|
| CF（ALS） | 0.0643 | 0.0310 |
| 語意檢索（Qwen3-Embedding-0.6B） | 0.0412 | 0.0210 |
| **Hybrid** | 0.0798 | **0.0377** |

Hybrid 比 CF 高 0.0067（95% CI 0.0011–0.0119），比語意檢索高 0.0167（0.0103–0.0227）。隨機猜是 0.0012。

## 第 3 項：AlphaFree 檢索（`code/17_alphafree_compare.py`，結果 `recommendation/alphafree_compare.csv`）

AlphaFree（WWW '26）不用玩家 ID 和 GNN，靠遊戲標題的語言表示（Llama-3.1-8B）加上對比學習。使用組員轉好的 steam2025 資料，設定照 `README_steam2025.md`：維度 64、batch 512、負樣本 256、lr 0.0005、K_c 3、訓練玩家至少 2 個正例（54,001 位玩家、61,500 款遊戲），最多 50 epoch，驗證 Recall@100 連續 5 次沒進步就停。共跑 6 個 seed（42、1–5）。測試玩家和候選遊戲與上表相同。

| 方法 | 測試集 Recall@100 |
|---|---|
| CF（ALS） | 0.0310 |
| 語意檢索 | 0.0210 |
| Hybrid | 0.0377 |
| AlphaFree（6 個 seed 平均） | 0.0321（sd 0.0012，0.0302–0.0334） |

成對 bootstrap（和上面同樣做法，測試玩家抽 2,000 次）。AlphaFree 先把每位玩家在 6 個 seed 的 recall 取平均：

| 比較 | 差距 | 95% CI |
|---|---|---|
| AlphaFree − CF | +0.0011 | −0.0059 到 +0.0081 |
| AlphaFree − 語意檢索 | **+0.0111** | +0.0048 到 +0.0174 |
| AlphaFree − Hybrid | −0.0056 | −0.0123 到 +0.0014 |

AlphaFree 顯著優於語意檢索，和 CF 差不多，沒有超過 Hybrid；每個 seed 單獨比結論都一樣。所以候選檢索維持用 Hybrid。驗證分數高的 seed，測試分數不一定高，報告請用多 seed 平均。

執行細節：
- 伺服器的 Hugging Face 帳號沒有 `meta-llama/Llama-3.1-8B` 的權限，改用同一份權重的公開鏡像 `unsloth/Meta-Llama-3.1-8B`（在 AlphaFree 的 `data.py` 加了環境變數 `ALPHAFREE_LM` 指定模型）。
- 組員版本的 `models/base/parse.py` 缺 `--min_train_positives` 參數（`data.py` 有用到），補上 `type=int, default=1` 才能執行。
- 重現方式見 `alphafree/README.md`。同一個 seed 重跑結果會有差異（seed 42 三次：0.0329、0.0334、0.0338），所以用多個 seed 平均。
- 每位玩家的 CF／語意／Hybrid recall 由 `code/07b_retrieval_per_user.py` 重算（和 `07_retrieval.py` 選法相同，數字一致）。

## 第 3 項：重排 Top-100（測試集）

| 方法 | NDCG@10 | Recall@10 |
|---|---|---|
| Base | 0.0066 | 0.0106 |
| + Review embedding | 0.0066 | 0.0106 |
| + Cross-encoder（bge-reranker-v2-m3） | 0.0081 | 0.0118 |
| + 兩者 | 0.0084 | 0.0123 |

## 第 3 項：抽樣式重排評估（建議採用這個版本）

每個測試正解配 99 款**評論數相近**的隨機遊戲（`09_sampled_eval.py --matched`），2,126 位測試玩家都能評分。亂猜 HR@10 = 0.10。報告要寫明是 sampled evaluation，不能和完整排序的數字比。

| 方法 | NDCG@10 | HR@10 | NDCG 相對 Base 的差（95% CI） |
|---|---|---|---|
| 只看評論數（檢查用） | 0.0333 | 0.0792 | −0.107 到 −0.084 |
| CF | 0.0974 | 0.1588 | −0.042 到 −0.021 |
| 語意檢索 | 0.1091 | 0.1985 | −0.027 到 −0.014 |
| Base（整合） | 0.1292 | 0.2197 | — |
| + Review embedding（Qwen） | 0.1598 | 0.2754 | +0.024 到 +0.038 |
| + Cross-encoder | 0.1423 | 0.2429 | +0.008 到 +0.018 |
| **+ 兩者** | **0.1755** | **0.2965** | **+0.037 到 +0.055** |

不控制評論數的版本（`sampled_results.csv`）不要引用：只看評論數就能拿到 HR@10 0.236，和 Base 差不多，review embedding 的效果也被灌水到 HR@10 0.386。控制後評論數已沒有作用（0.079，低於亂猜），上表的提升才可信。

## 必須先處理的問題

1. **Top-100 裡幾乎沒有正確答案。** 測試集 4,249 個目標只有 136 個（3.2%）進入 Top-100；2,126 位玩家只有 124 位（5.8%）有東西可以重排。RQ1、RQ2 在這個設定下很難測出差異，所以改用上面的抽樣式評估。
2. **資料抽樣會扭曲評估。** 每款遊戲最多 100 則評論，而熱門遊戲的 100 則集中在約 30 天內（例：GTA V 是 2025-08-02 到 09-01）。評論數因此不代表熱門度，Popularity baseline 的 Recall@100 是 0。
3. 投影片第 6 頁：84.2% 的玩家只有一則評論。

## 檔案

- `absa/absa_{llm,reader,vader}.parquet`：每則評論的面向、情感、特徵分數（格式見 `code/absa_schema.py`）
- `absa/profile_{game,player}_*.parquet`：遊戲和玩家 profile，給第 5 項用
- `recommendation/candidates_{val,test}_scored.parquet`：每位玩家的 Top-100 和各項分數，給第 4、5 項用
- `recommendation/cf_{item,user}_embeddings*.npz`：Basic CF embeddings（256 維）
- review embedding（每份 1.35 GB）留在伺服器 `~/bigdata_final/processed/emb_reviews_{bge,qwen}.npy`

非難易／長短的面向，玩家偏好 = 情感 × 品質，稱讚好劇情和抱怨爛劇情都會得到正值，所以它代表「在意程度」，不是方向。
