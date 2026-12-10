# 程式導讀：用 trace code 的方式讀懂整條 pipeline

讀法建議：每一段先看「這支程式吃什麼、吐什麼」，再跟著行號看關鍵幾行，最後對照「實際數值」。
一次只追一筆資料（一則評論、一個玩家），不要想一次看懂全部。

## 0. 全貌：資料怎麼流

```
raw CSV
  │ 01_prepare.py            清理 + 依時間切 train / val / test
  ▼
reviews.parquet, items.parquet, val.parquet, test.parquet
  │
  ├─ 任務 1–2（ABSA）
  │    02_sample_absa.py     抽 10,719 則小樣本 + 標註表
  │    03_absa_llm.py        LLM 抽面向（Qwen3-8B / Qwen3.8-27B，vLLM）
  │    03b_absa_api.py       同一個 prompt 走 API（Kimi-K3）
  │    04_absa_traditional.py  兩個非 LLM 方法：reader-small、關鍵字+VADER
  │    05_compare_absa.py / 13_compare_models.py   對標註算 F1、κ
  │    11_profiles_full.py   全量結果 → 遊戲 profile、玩家 profile
  │
  └─ 任務 3（推薦）
       06_embed.py           遊戲描述、評論 → 向量
       07_retrieval.py       第一階段：CF、語意、hybrid 取 Top-100
       08_rerank.py          第二階段（在 Top-100 上）
       09_sampled_eval.py    改用「1 正 + 99 負」的抽樣評估，算出所有特徵存成 npz
       12_aspect_rerank.py   把面向分數加進去，看有沒有幫助
       14_player_profile_compare.py  三個模型的玩家 profile 比較
```

共用定義只在一個地方：[absa_schema.py](absa_schema.py)（11 個面向、polarity 對應 +1/−1/0、feature 只能是 −1, −0.5, 0, 0.5, 1）。

---

## 1. 切資料：[01_prepare.py](01_prepare.py)

輸入：原始 CSV。輸出：`reviews.parquet` 等 4 個檔。

| 行 | 做什麼 | 為什麼 |
|---|---|---|
| [35–39](01_prepare.py:35) | 只留 game/DLC；同一個 (玩家, 遊戲) 只留最後一次編輯 | 一個人對一款遊戲只算一次 |
| [42–45](01_prepare.py:42) | 用 `timestamp_updated` 切：8/12 前 train，8/12–8/19 val，之後 test | 用過去預測未來，不偷看 |
| [53–56](01_prepare.py:53) | val/test 的正例必須「建立時間」也在窗口內 | 舊評論只是被編輯，不算新互動 |
| [47–50](01_prepare.py:47) | 玩家在 train 至少 3 則推薦；候選遊戲在 train 至少 1 則推薦 | 冷啟動玩家/遊戲排除 |
| [92–96](01_prepare.py:92) | 跟投影片第 6 頁的數字比對 | 自我檢查，印出 YES/NO |

trace 練習：把 [line 44](01_prepare.py:44) 的 `VAL` 改成別的日期，看 `split_stats.json` 怎麼變。

---

## 2. LLM 抽面向：[03_absa_llm.py](03_absa_llm.py)

輸入：評論文字。輸出：每 (評論, 面向) 一列：`aspect, evidence, polarity, feature, grounded`。

跟著一則評論走：

1. **讀資料** [load(), 101–111](03_absa_llm.py:101)：去掉 BBCode 標籤 `[b]…[/b]`、合併空白、太短（<10 字）丟掉。
2. **切分給多張 GPU** [119–120](03_absa_llm.py:119)：`--shard 2/3` = 從第 2 則開始每 3 則拿一則。GPU 1、2、3 各跑一份。
3. **截長** [144–146](03_absa_llm.py:144)：先切 4,000 字元，再用 tokenizer 確認不超過 token 上限（中文、俄文 4,000 字可能超過 4,096 token）。太長的評論後來用 16k 視窗重跑（`--max-len 16384`）。
4. **組 prompt** [147–149](03_absa_llm.py:147)：system = 規則（[PROMPTS](03_absa_llm.py:47)），user = `Game: … Review: …`。
5. **強制 JSON 格式** [SCHEMA 74–83](03_absa_llm.py:74) + [params() 86–94](03_absa_llm.py:86)：vLLM 的 structured output 讓模型只能吐出合法 JSON，`aspect` 只能是 11 個之一，`feature` 只能是 5 個值之一。`temperature=0` → 結果可重現。
6. **解析** [154–167](03_absa_llm.py:154)：
   - JSON 壞掉 → 記進 `failed_ids`（[157–160](03_absa_llm.py:157)）
   - 同一面向出現兩次只留第一個（[163–165](03_absa_llm.py:163)）
   - `grounded`：evidence 正規化後是否真的出現在原文（[166–167](03_absa_llm.py:166)）——檢查模型有沒有編造引文
7. **斷點續跑** [133–140](03_absa_llm.py:133)：每 10,000 則存一個 chunk，重跑時已存在的 chunk 直接跳過。

**實際輸出**（`handoff/absa/absa_llm_full.parquet`，共 1,944,980 列）：

| recommendationid | aspect | evidence | polarity | feature |
|---|---|---|---|---|
| 74311 | content | In 30 minutes time, Fluttabyes pooped out 25 achievements… | complaint | −1.0 |
| 74311 | difficulty | …this is about as simple as they come | neutral | −1.0 |
| 74311 | audio | the music just makes you feel happy… | praise | 1.0 |

注意 difficulty 那列：polarity 是 neutral（沒說喜不喜歡），feature 是 −1（很簡單）。**polarity = 玩家的感受，feature = 遊戲是什麼樣子**，兩者分開，這是整個設計的核心。

---

## 3. 非 LLM 方法：[04_absa_traditional.py](04_absa_traditional.py)

兩個方法共用同一套流程：**切句 → 找面向 → 判斷情緒 → 規則算 feature → 合併**。

- 切句 [claims(), 27–31](04_absa_traditional.py:27)：遇到 `. ! ?` 或 but/however 就切。
- feature 規則 [feature(), 45–55](04_absa_traditional.py:45)：
  - 一般面向：`polarity × (1.0 有強烈字眼 / 0.5 沒有)`
  - difficulty / content：找 easy 類字（−1）或 hard 類字（+1），前面有 not 就反轉
  - [152–154](04_absa_traditional.py:152) 的三個 `assert` 就是活的範例："combat is too easy" → −0.5；"it is not hard" → −0.5
- reader-small [run_reader(), 80–117](04_absa_traditional.py:80)：ONNX 小模型，每句輸出 26 個 subject 的機率，低於門檻不回答（[109](04_absa_traditional.py:109)），bugs 併入 performance（[89](04_absa_traditional.py:89)）。
- VADER [run_vader(), 137–149](04_absa_traditional.py:137)：關鍵字表 `KEY` 找面向，VADER compound ≥ 0.05 = praise。
- 合併 [merge(), 58–65](04_absa_traditional.py:58)：同一則評論同一面向有多句時取平均。

---

## 4. 評估 ABSA：[05_compare_absa.py](05_compare_absa.py)

把預測和標註都變成 `{評論: {面向: (polarity, feature 正負號)}}`，然後逐則數：

[counts(), 38–47](05_compare_absa.py:38) 每則評論算 6 個數：標註幾個、預測幾個、面向對到幾個、面向+polarity 都對幾個、axis 可比幾個、axis 對幾個。
[metrics(), 50–55](05_compare_absa.py:50) 加總後算 precision / recall / F1。
[evaluate(), 58–69](05_compare_absa.py:58) bootstrap：隨機重抽評論 2,000 次，取 2.5%–97.5% 當 95% CI。

[81–82](05_compare_absa.py:81) 排除兩則曾問過 Claude 的評論——它們不算獨立的人工標註。

---

## 5. 建 profile：[11_profiles_full.py](11_profiles_full.py)

[46](11_profiles_full.py:46) 一行定義玩家偏好：

```python
x["preference"] = x.polarity.map(POLARITY) * x.feature
```

| 評論說 | polarity | feature | preference | 意思 |
|---|---|---|---|---|
| "Great story" | praise (+1) | +0.5 | +0.5 | 在乎故事 |
| "combat is too easy" | complaint (−1) | −0.5 | +0.5 | 想要難一點 |
| "too hard for me" | complaint (−1) | +0.5 | −0.5 | 想要簡單一點 |

- 遊戲 profile [48–50](11_profiles_full.py:48)：每 (遊戲, 面向) 的 feature 平均 + 筆數 n。
- 玩家 profile [52–57](11_profiles_full.py:52)：每 (玩家, 面向) 的 preference 平均，分三種來源 all / recommended / not_recommended（RQ2 用）。

---

## 6. 推薦第一階段：[07_retrieval.py](07_retrieval.py)

- [27–29](07_retrieval.py:27) 建玩家×遊戲稀疏矩陣 `X`（推薦 = 1）。
- `Split` 類別 [32–51](07_retrieval.py:32)：`top()` 先把玩家看過的遊戲設成 −∞（[46](07_retrieval.py:46)），再取前 100。
- 三種分數：ItemKNN（[59–67](07_retrieval.py:59)）、ALS（[70–106](07_retrieval.py:70)，在 GPU 上批次解線性方程）、語意（[110–117](07_retrieval.py:110)：玩家喜歡過的遊戲中，跟候選最像的那一個）。
- [consider(), 135–140](07_retrieval.py:135)：每個設定都只看 **val** Recall@100，留下最好的；test 只在最後算一次（[172–178](07_retrieval.py:172)）。
- hybrid [167–170](07_retrieval.py:167)：`w·z(CF) + (1−w)·z(語意)`，z = 每個玩家自己的分數標準化。

---

## 7. 抽樣評估：[09_sampled_eval.py](09_sampled_eval.py)

為什麼要它：真實 Top-100 裡只有約 6% 的 test 玩家有任何正例，第二階段幾乎沒東西可排。

- 每個正例配 99 個負例，`rows[k] = [正例, 負例×99]`（[56–58](09_sampled_eval.py:56)）——**第 0 欄永遠是正例**。
- `--matched` [41–47](09_sampled_eval.py:41)：負例從評論數最接近的 600 款遊戲抽，避免「偏好熱門遊戲」就能拿高分。
- 算出 cf / semantic / hybrid / review_* / cross，存成 `sampled_{val,test}_matched.npz`（[117](09_sampled_eval.py:117)）。之後所有實驗都只讀這個 npz。
- 排名 [evaluate(), 130–137](09_sampled_eval.py:130)：

```python
rank = (x[:, 1:] > x[:, :1]).sum(1)   # 有幾個負例分數比正例高
hr = rank < 10                        # 正例進前 10
nd = 1 / log2(rank + 2)               # 越前面分數越高
```

先對每個玩家平均，再對玩家平均——評論多的人不會主導結果。

---

## 8. 面向重排：[12_aspect_rerank.py](12_aspect_rerank.py) — 跟著一個真實玩家走

公式（[25–42](12_aspect_rerank.py:25)）：

```
game[g, a]   = 遊戲 feature 平均 × n/(n+3)        # 評論少就往 0 縮
aspect(u, g) = Σ_a player[u, a] × game[g, a]
最終分數      = z(hybrid) + 0.5 × z(aspect)       # 0.5 是在 val 上選的
```

**實際例子**：test 第 161 列，玩家 76561197973453544，正例遊戲 appid 780310。

| 面向 | 玩家偏好 | 遊戲 feature | 遊戲 n | 縮後 n/(n+3) | 乘積 |
|---|---|---|---|---|---|
| content | 0.75 | 0.75 | 4 | 0.429 | 0.321 |
| story | 0.50 | 1.00 | 2 | 0.400 | 0.200 |
| graphics | 0.25 | 1.00 | 3 | 0.500 | 0.125 |
| performance | 1.00 | — | 0 | 0 | 0 |
| price | 0.50 | — | 0 | 0 | 0 |
| gameplay | — | 0.833 | 3 | 0.417 | 0 |
| **合計** | | | | | **0.646** |

手算 0.6464 = npz 裡存的值。

接著標準化（這個玩家這張 100 個遊戲的清單內）：

| | 正例原始分數 | 清單平均 | 清單標準差 | z |
|---|---|---|---|---|
| hybrid | 0.829 | 0.021 | 0.866 | +0.93 |
| aspect | 0.646 | −0.083 | 0.386 | +1.89 |

- 只用 hybrid：有 17 個負例比正例高 → rank 17，沒進前 10。
- hybrid + 0.5 × aspect：正例 0.93 + 0.5 × 1.89 = 1.88 → rank 4，進前 10。

要點：這個玩家常在評論裡誇內容量和故事，而這款遊戲的評論說內容多、故事好，所以 aspect 把它往前推。gameplay 沒有貢獻，因為玩家從沒談過 gameplay（玩家值 = 0）。

自己跑：

```powershell
python trace_example.py
```

---

## 9. 自己 trace 的技巧

1. **只追第 0 欄。** npz 裡每列的第 0 欄就是正例，印 `z["appid"][k, 0]` 和各特徵的 `[k, 0]` 就能看懂排名。
2. **在關鍵行後面加一行 print 形狀。** 例如在 [12_aspect_rerank.py:35](12_aspect_rerank.py:35) 後面加 `print(gv.shape)`，會先看到 val 的 `(235900, 11)`（2,359 列 × 100 個遊戲），再看到 test 的 `(424900, 11)`（4,249 × 100）；11 = 面向數。
3. **用 `.head(limit)` 縮小。** [03_absa_llm.py](03_absa_llm.py) 有 `--limit 20`，先用 20 則確認流程再跑全量。
4. **對照 assert。** [04_absa_traditional.py:152–154](04_absa_traditional.py:152) 的 assert 是最好的單元範例，改規則前先改 assert。
5. **NaN 是「沒資料」。** profile 缺的配對是 NaN，[zl()](12_aspect_rerank.py:49) 會把它變成 0（= 清單平均，不影響排序）。

---

## 附：讀程式時發現的小問題

[03_absa_llm.py:177](03_absa_llm.py:177) 的註解把 `"opinions": len(res),` 吃掉了，所以 `*_stats.json` 裡沒有 `opinions` 欄位。不影響抽取結果，只是統計檔少一個數字。
