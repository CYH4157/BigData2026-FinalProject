# 第二位標註者 / Second annotator

目前人工標註的 50 則只有一位標註者。第二位標註者獨立標同樣的 50 則，可以得到**標註者一致性**（報告的可信度）和**共識版本**（用來重新評分所有模型）。
The 50 human-labelled reviews have one annotator so far. A second, independent annotation gives inter-annotator agreement and a consensus reference.

## 步驟 / Steps

**1. 標註**：打開 `absa_annotation_blank50.xlsx`，先讀「說明」分頁，再在 `annotate` 分頁標完 50 則（約 1–2 小時）。

- **一定要獨立標**：標完前不要看第一位標註者的答案（`absa_annotation_human50.xlsx`），也不要看任何模型的輸出或結果。
- **不要問 Claude、ChatGPT 或任何 AI** 任何一則評論。問過的那則請記下來，會從人工標註裡排除。
- 每則看完在 `done` 選 x，即使沒有任何面向。

標完改名為 `absa_annotation_annotator2.xlsx`。

**2. 算一致性**（需要 pandas、openpyxl；在 repo 的 `code/` 底下執行）：

```bash
python 15_annotator_agreement.py ../absa_annotation_human50.xlsx ../absa_annotation_annotator2.xlsx --out agreement.xlsx
```

`agreement.xlsx` 裡有：

| 分頁 | 內容 |
|---|---|
| `summary` | 整體一致性：Cohen's κ（四類標籤：沒提到／praise／complaint／neutral）、面向是否提到的 κ、兩人之間的面向 F1 和「面向＋情感」F1（和評分模型用的是同一個 F1，可以直接比較）、情感與難易／長短方向的一致率，附 95% CI |
| `per_aspect` | 同樣的數字，逐一面向列出 |
| `disagreements` | 有不一致的評論，兩人的標籤並排（`標註者1 / 標註者2`） |
| `annotate` | **共識表**：一致的格子已填好；不一致的格子留空、標成黃色，註解裡寫著兩人各自的標籤 |

**3. 討論出共識**：兩人一起看黃色格子，決定答案（留空 = 沒提到這個面向），該列處理完在 `done` 選 x。

**4. 用共識版本重新評分所有模型**：

```bash
python 13_compare_models.py ../results/absa agreement.xlsx ../absa_annotation.xlsx model_comparison_consensus.csv
```

結果寫在 `results/absa/model_comparison_consensus.csv`，原本的 `model_comparison.csv` 不會被覆蓋。

## 報告怎麼寫 / Reporting

- 一致性：寫 κ 和兩人之間的「面向＋情感」F1。兩人之間的 F1 可以當成模型能達到的上限參考：模型 F1 接近這個數字，就代表已經接近人類之間的一致程度。
- 主要結果改用共識版本，並註明「two independent annotators, disagreements resolved by discussion」。
- κ 的一般解讀：0.61–0.80 substantial，0.81 以上 almost perfect（Landis & Koch, 1977）。

## 已驗證 / Checked

- 同一份檔案和自己比：F1 = 1.0、κ = 1.0。
- 共識表的黃色格子全部填第一位標註者的答案後，`13_compare_models.py` 的結果和現在的 `model_comparison.csv` 完全一樣。
