"""AI-written reference labels for absa_annotation.xlsx. NOT human annotation.

Written by Claude on 2026-12-03 from reading each review. Writes a separate workbook and
never touches the human sheet. Report any result based on it as "AI-labelled reference".

Code: S story  G gameplay  D difficulty  V graphics  A audio  C controls  N content
      P performance  $ price  M multiplayer  T atmosphere;  + praise  - complaint  0 neutral
      D and N may carry the axis: D-easy, D+hard, D0balanced, N-short, N+long
"""
import re
import sys

from openpyxl import load_workbook

LABELS = """
0 D0hard|1 V+ C0|2|3 G+|4 G+|5 S+ C- P+|6 C- G-|7 S- G- V- C-|8 C+|9 N-short C-
10 P-|11 P- N-short|12 D-hard|13 P-|14 $- N+short A+ C-|15 N-short|16|17 $+ N+short S+|18 D+balanced T+|19 G+
20 S+ V+ A+ N-short G-|21 A+ V+|22 G-|23 D0hard N0 $0|24 V- N-short $+ S+|25|26 P- C- $-|27 S+ N- V+ T+ G0 $0|28 G+|29 M+ G+
30|31 G+ D0easy $0|32 S+ V+ N-short|33|34 D0balanced|35 G+|36 V+ N+long G+|37 C-|38 T+ $+|39 S+ N-long
40|41 V- G- A-|42 P-|43 P- V- S- G-|44 $+|45 G-|46 V+ N-|47|48 G+ S+ N0short|49 N-short $-
50 T+|51 V+ G+|52 G+|53 P-|54 G+|55 $+|56 P-|57 N0short|58 G+ D+easy V+|59 S- G- A+ V+
60 S+ N-short|61 V+ N+long S+ $+|62 S+ G+|63 G- C-|64 G- D-hard|65 $+ V+ G+|66 G+|67 G- $0|68 G+ A0|69 $+ C- N+long
70 N+long $+|71 G0|72 V+ G+ C+|73|74 C- A+ V+ G- $-|75|76 V+ T+ S+|77 V+|78 G-|79 M0 N-long
80 P-|81|82 P+ C+ G+ S0|83 V+ A0|84 G+|85 P-|86 V- M+ P+|87 V+ G+|88 V+ $+|89 G+ A+ N+long
90 P+|91 G0|92 V+ N-short|93 S- G- T-|94|95|96 A+ G0|97 D-hard|98 P+|99 N-short
100 P0|101 G0 D0hard|102 V+|103 V+ A+ T+ G+ $+|104|105 G- N-|106 D-hard V+ G0 M0|107 V+ G-|108 T+ D0hard|109 D+hard $+
110 N+long $+|111 N-short|112 G- V+ C-|113|114 D0easy N+short G+|115 P-|116 C- D-hard P-|117|118 S+|119 N-short $- G+
120 D0hard|121 G+|122 N0short G+|123 D+hard G+|124 V0 G0|125|126 $+ D0hard|127 N-short $-|128 G+|129 N-short $0
130 V-|131 S+ A+|132 G+ N+long|133 A+ G+ T+|134 A+ P- V0|135 G0|136 D+hard C+ V+|137|138 M+ D0hard|139 N-short
140 D+hard G+ S+|141 T+ A+ P-|142 D+balanced A+ V+ N+long|143 N0short $+ G+ S+|144 S+|145 V-|146 T+ G0|147 A+|148 G0 V+|149 D+hard
150 V+ D+balanced G-|151 V+ A-|152|153 A+ T+|154 T+|155 A- G- D-easy|156|157 G-|158 M+|159 G0 A+ N0short
160|161 S+ $+|162 V+ D+hard G+ N+long|163 P0|164 P-|165|166|167|168 $- G+|169 C+ N+long
170|171 N+short $+|172 P+ N0short $+ V0 G0|173 C+ V+ D+easy $+ P+|174 G- $-|175 N+long|176 D+hard P+ $+|177 P-|178 G+|179 A+
180 A+ T+ S+ V+ G+|181|182|183 P-|184 $- N-short V+ S0|185|186|187 G- S- $+|188 C- G-|189
190 S+ A-|191 S+ T+ V+|192 S+ N+long P- V+|193 G+ D+hard|194|195 N0short $+ V+ P+|196 G+|197 V- P- C-|198 P- N-short|199 P-
"""

NAME = dict(S="story", G="gameplay", D="difficulty", V="graphics", A="audio", C="controls", N="content",
            P="performance", M="multiplayer", T="atmosphere")
NAME["$"] = "price"
POL = {"+": "praise", "-": "complaint", "0": "neutral"}

src, dst = sys.argv[1], sys.argv[2]
wb = load_workbook(src)
ws = wb["annotate"]
col = {c.value: c.column for c in ws[1]}
assert not any(ws.cell(r, c).value for r in range(2, ws.max_row + 1) for c in range(5, len(col) + 1)), \
    "source sheet already has labels - refusing to mix them"

seen = set()
for entry in re.split(r"[|\n]", LABELS.strip()):
    idx, *codes = entry.split()
    idx = int(idx)
    assert idx not in seen
    seen.add(idx)
    used = set()
    for code in codes:
        m = re.fullmatch(r"([SGDVACNPMT$])([+\-0])(easy|hard|balanced|short|long)?", code)
        assert m and m[1] not in used, (idx, code)
        used.add(m[1])
        ws.cell(idx + 2, col[NAME[m[1]]]).value = POL[m[2]]
        if m[3]:
            assert m[1] in "DN", (idx, code)
            ws.cell(idx + 2, col["difficulty_axis" if m[1] == "D" else "content_axis"]).value = m[3]
    ws.cell(idx + 2, col["done"]).value = "x"
assert seen == set(range(200)) and ws.max_row == 201, (len(seen), ws.max_row)

ws.title = "AI labels"
note = wb.create_sheet("來源", 0)
for line in ["這份是 AI（Claude）逐則閱讀後的標註，不是人工標註。",
             "報告中引用時請寫 AI-labelled reference，不可寫成 manual / human annotation。",
             "已知偏差：標註者本身是 LLM，可能偏向 LLM 方法；game-review-reader-small 的訓練標籤也由 Claude 產生。",
             "驗證方式：先在 absa_annotation.xlsx 獨立標完前 50 則，再和這份比較一致性。"]:
    note.append([line])
note.column_dimensions["A"].width = 110
wb.active = 0
wb.save(dst)
print("saved", dst)
