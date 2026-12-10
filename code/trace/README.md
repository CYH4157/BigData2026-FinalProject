# 自己動手 trace：操作說明

這個資料夾的腳本會**直接呼叫 pipeline 裡真正的函式**（不是複製版），一步一步印出中間變數。
不需要 GPU，也不需要伺服器，用本機的 Python 就能跑。

## 1. 準備（只做一次）

**需要的套件：** pandas、numpy、scipy、torch、openpyxl（你本機的 anaconda 都有）。

**需要的資料**（都已經在專案資料夾裡）：

| 檔案 | 誰用到 |
|---|---|
| `handoff/absa/absa_llm_full.parquet`、`profile_*_full.parquet` | t2、t4、t5 |
| `handoff/eval/sampled_{val,test}_matched.npz` | t5 |
| `results/absa/absa_sample.parquet`、`absa_{llm,reader,vader}*.parquet` | t2、t3、t4 |
| `absa_annotation_human50.xlsx` | t3 |

**PowerShell 先設成 UTF-8**，不然印評論裡的日文或中文會報 `UnicodeEncodeError`。每開一個新視窗做一次：

```powershell
$env:PYTHONIOENCODING = "utf-8"
```

## 2. 跑起來

在專案根目錄 `bigdata_final` 執行（從哪個資料夾跑都可以，路徑是自動找的）：

```powershell
python -W ignore code/trace/t1_split.py
```

建議依照這個順序，一支一支跑、一支一支看：

| 腳本 | 追的是哪支程式 | 用什麼資料 | 時間 |
|---|---|---|---|
| `t1_split.py` | 01 切 train/val/test | 自己造的 15 則評論，每則測一條規則 | 幾秒 |
| `t2_absa.py` | 02 清理、03 LLM 解析、04 規則法 | 玩家 76561197966499953 的 3 則評論 | 幾秒 |
| `t3_compare.py` | 05 對人工標註算 F1 | 評論 41366114 + 全部 50 則 | 幾秒 |
| `t4_profile.py` | 11 建 profile | 同一個玩家 + 他玩過的 3 款遊戲 | 幾秒 |
| `t5_rank.py` | 12 面向重排 | 真的 val/test 清單 | 約 1 分鐘 |
| `t6_retrieval.py` | 07 ItemKNN、ALS、語意、hybrid | 5 人 × 6 款的小矩陣 | 幾秒 |
| `t7_sampling.py` | 09 抽 99 個負例、算排名 | 2,000 款假遊戲 | 幾秒 |

輸出很長的話，存成檔案再用編輯器看：

```powershell
python -W ignore code/trace/t5_rank.py > t5.txt
```

已經跑好的輸出放在 `code/trace/output/`，可以先對照著看。

### 在 H100 伺服器上跑（建議）

伺服器沒有 `python` 這個指令，所以用 `trace.sh`。它會用專案環境的 Python（`~/bigdata_final/env`），設好 UTF-8，並且只用 CPU（不碰任何 GPU）。資料會自動從 `processed/` 找。

```bash
cd ~/bigdata_final/code/trace
./trace.sh t1              # 跑 t1_split.py；t1 到 t7 都一樣
./trace.sh t5 | less       # 輸出長就用 less：空白鍵翻頁、/ 搜尋、q 離開
./trace.sh t5 > t5.txt     # 或存成檔案
./trace.sh py              # 打開 Python，grab、step、find 都已經載入
```

**伺服器上列出能追的玩家**（對應 4.1）：

```bash
../../env/bin/python -c "import pandas as pd; s=pd.read_parquet('../../processed/absa_sample.parquet'); print(s[s.is_sampled_player].groupby('user').size().sort_values().head(20))"
```

**伺服器上改腳本**：用 `nano t2_absa.py` 打開，改完按 `Ctrl+O`、Enter 存檔，`Ctrl+X` 離開。改壞了想還原，從筆電再複製一份過去。

## 3. 看懂輸出

輸出裡有兩種標記：

```
  [loaded feature from 04_absa_traditional.py:45-55]
```
表示從 04 的第 45–55 行載入了 `feature` 這個函式。用編輯器打開那幾行，對照著看。

```
--- after 11_profiles_full.py:46
```
表示 11 的第 46 行剛執行完，下面印的是當下變數的值，就像在 debugger 停在那一行。

## 4. 自己操作

### 4.1 換一個玩家來追

`t2_absa.py`、`t4_profile.py` 開頭有一行：

```python
USER = 76561197966499953
```

改成別的玩家 ID 再跑。能用的是那 100 個被抽樣的 val 玩家（他們的評論文字都在 `absa_sample.parquet` 裡）。列出這些玩家：

```powershell
python -c "import pandas as pd; s=pd.read_parquet('results/absa/absa_sample.parquet'); print(s[s.is_sampled_player].groupby('user').size().sort_values().head(20))"
```

`t5_rank.py` 開頭的 `USER, BAD = ...` 也一樣：第一個是「加了面向變好」的玩家，第二個是「變差」的。

### 4.2 自己加一個中斷點

`t4_profile.py`、`t5_rank.py`、`t1_split.py` 用的是 `step()`。它的寫法是 `{行號: 要做的事}`：

```python
e = step("11_profiles_full.py", [d], {
    46: lambda e: print(e["x"].head()),     # 第 46 行跑完後，印出 x 的前幾列
})
```

想看第 48–50 行的遊戲 profile 裡有多少列，就加一行：

```python
    50: lambda e: print(len(e["game"]), e["game"].columns.tolist()),
```

`e` 是那支程式所有的變數，用 `e["變數名"]` 拿。

**想停下來自己打指令**，把動作換成 `breakpoint()`：

```python
    46: lambda e: breakpoint(),
```

程式會停在 `(Pdb)` 提示符號。這時候可以直接打：

```
(Pdb) e["x"].shape
(Pdb) e["x"][e["x"].aspect == "price"]
(Pdb) c          ← 繼續跑
(Pdb) q          ← 結束
```

限制：只能停在**最外層**的行，迴圈或函式裡面的某一行停不了（停在整個迴圈跑完之後）。要看迴圈裡面，就用 4.3 的方法把函式拿出來自己呼叫。

### 4.3 單獨呼叫某個函式

`grab()` 可以把任何一支程式裡的函式拿出來，自己餵資料。打開 Python：

```bash
cd ~/bigdata_final/code/trace
./trace.sh py              # 伺服器；已經 import 好下面前三行
```

（筆電上是 `cd code/trace` 再打 `python`，然後自己打前三行。）

```python
>>> import re, numpy as np, pandas as pd
>>> from grab import grab
>>> from absa_schema import AXIS, POLARITY
>>> env = grab("04_absa_traditional.py", ["SPLIT", "claims", "W", "LOW", "HIGH", "STRONG", "NEG", "feature"],
...            dict(re=re, np=np, pd=pd, AXIS=AXIS, POLARITY=POLARITY))
>>> env["claims"]("Great story, but the combat is way too easy. Music is fine.")
>>> env["feature"]("difficulty", "the combat is way too easy", "complaint")
-1.0
>>> env["feature"]("difficulty", "not hard at all", "neutral")
```

規則：函式要用到的模組（`re`、`np` 等）要放進第三個參數的 dict，因為 `grab()` 不會執行原檔的 import。

### 4.4 練習題

1. **t1**：在 `R` 裡加一則評論，讓玩家 B 也變成 eligible（提示：B 需要 3 則 train 推薦），再跑一次，看 test targets 多了什麼。
2. **t2**：用 4.3 的方法試 `feature("content", "not long at all", "complaint")`，想想為什麼是 −0.5。
3. **t4**：找一個有 Not Recommended 評論的玩家（`voted_up` 有 False），看 `source = not_recommended` 那幾列怎麼來的。
4. **t5**：把 `step()` 裡 25 那行改成印 `e["game"].head()`，比較縮之前（`profile_game_full.parquet`）和縮之後的 score。
5. **t7**：把 `score` 改成正例最高分，確認 rank = 0、NDCG = 1。

## 5. 注意

- **行號一律以編輯器看到的為準。** 不要用 `cat -n a.py b.py` 一次印兩個檔：行號會接著算下去，第二個檔的行號全部是錯的。
- **LLM、reader-small、VADER 本身沒有在這裡跑**（要 GPU 或沒裝套件）。t2 讀的是它們存好的輸出；它們前後的每一步都是真的程式碼在跑。
- t5 會把 npz 和 profile 複製到暫存資料夾再跑，不會改到 `handoff/` 裡的檔案。
