"""Trace how 05_compare_absa.py scores one review against the human labels, then all 50.

Run:  python code/trace/t3_compare.py
"""
import numpy as np
import pandas as pd

from grab import ROOT, find, grab, title  # noqa: E402
from absa_schema import ASPECTS, AXIS, POLARITY

pd.set_option("display.width", 220)
env = dict(np=np, pd=pd, ASPECTS=ASPECTS, AXIS=AXIS, POLARITY=POLARITY)
grab("05_compare_absa.py", ["SIGN", "load_gold", "as_dict", "counts", "metrics", "evaluate"], env)
RID = 41366114
sample = pd.read_parquet(find("absa_sample.parquet"))
print("\nreview", RID, ":", sample.set_index("recommendationid").text[RID])

title("load_gold (line 20-28): sheet row -> {aspect: (polarity, axis sign)}")
human = env["load_gold"](find("absa_annotation_human50.xlsx"), "annotate")
print(f"{len(human)} labelled rows; dropping 41116883 and 102246933 (line 81-82)")
for r in (41116883, 102246933):
    human.pop(r, None)
print(f"{len(human)} left")
print("gold[41366114] =", human[RID])
print("   content_axis 'short' -> SIGN['short'] =", env["SIGN"]["short"], "; non-axis aspects get SIGN.get(nan) = None")

preds = {m: pd.read_parquet(find(f"absa_{m}.parquet")) for m in ("llm", "reader", "vader")}
title("as_dict (line 31-35): predictions -> {aspect: (polarity, sign of feature)}")
for m, p in preds.items():
    print(f"\n{m}: stored rows")
    print(p[p.recommendationid == RID][["aspect", "polarity", "feature"]].to_string(index=False))
    print(f"   as_dict -> {env['as_dict'](p, [RID])[RID]}")

title("counts (line 38-47): six numbers for this review")
print("columns: G gold aspects, P predicted, M aspect matched, S aspect+polarity matched, A axis comparable, C axis correct")
g = human[RID]
for m, p in preds.items():
    pr = env["as_dict"](p, [RID])[RID]
    both = sorted(g.keys() & pr.keys())
    c = env["counts"]({RID: g}, {RID: pr})[0]
    print(f"\n{m:<6} G={c[0]:.0f} P={c[1]:.0f} M={c[2]:.0f} S={c[3]:.0f} A={c[4]:.0f} C={c[5]:.0f}")
    print(f"       matched aspects {both}")
    for a in both:
        print(f"         {a:<9} gold {g[a]}  pred {pr[a]}  polarity {'ok' if g[a][0] == pr[a][0] else 'WRONG'}"
              + (f"  axis {'ok' if g[a][1] == pr[a][1] else 'WRONG'}" if a in AXIS and g[a][1] is not None else ""))
    print(f"       missed  {sorted(g.keys() - pr.keys())}   extra {sorted(pr.keys() - g.keys())}")

title("metrics (line 50-55): sum the six columns over all 50 reviews")
for m, p in preds.items():
    C = env["counts"](human, env["as_dict"](p, human))
    G, P, M, S, A, Cc = C.sum(0)
    r = env["metrics"](C)
    print(f"{m:<6} G={G:.0f} P={P:.0f} M={M:.0f} S={S:.0f} A={A:.0f} C={Cc:.0f}  ->  precision M/P={M / P:.3f}  recall M/G={M / G:.3f}  "
          f"F1 2M/(G+P)={r['aspect_f1']:.3f}  joint F1 2S/(G+P)={r['aspect+polarity_f1']:.3f}  axis C/A={r['axis_accuracy']:.3f}")

title("evaluate (line 58-69): bootstrap CI for joint F1")
rng = np.random.default_rng(0)
C = env["counts"](human, env["as_dict"](preds["llm"], human))
boot = [rng.integers(0, len(human), len(human)) for _ in range(2000)]
print("first resample (review positions):", sorted(boot[0][:12].tolist()), "...  (repeats allowed)")
vals = [env["metrics"](C[i])["aspect+polarity_f1"] for i in boot]
print(f"2,000 resampled joint F1: min {min(vals):.3f}, 2.5% {np.percentile(vals, 2.5):.3f}, 97.5% {np.percentile(vals, 97.5):.3f}, max {max(vals):.3f}")
print(env["evaluate"](human, preds, f"human (n={len(human)})")[["method", "aspect_f1", "aspect+polarity_f1", "joint_f1_95ci"]].to_string(index=False))
print("\nstored model_comparison.csv (written by 13_compare_models.py, human rows):")
acc = pd.read_csv(find("model_comparison.csv"))
print(acc[acc.reference.str.startswith("human")][["model", "aspect_f1", "joint_f1", "joint_f1_95ci"]].to_string(index=False))
print("reader-small and VADER match the lines above exactly; Qwen3-8B is explained in the next section.")

title("why Qwen3-8B is 0.726 here but 0.731 in model_comparison.csv")
tune = pd.concat([pd.read_parquet(find("absa_llm_v1_tune.parquet")), pd.read_parquet(find("absa_llm_v1_new3.parquet"))])
r = env["metrics"](env["counts"](human, env["as_dict"](tune, human)))
print("13_compare_models.py reads absa_llm_v1_tune (+ _new3), a second run of the same prompt on the 250 labelled reviews:")
print(f"   aspect F1 {r['aspect_f1']:.3f}, joint F1 {r['aspect+polarity_f1']:.3f}")
a, b = env["as_dict"](preds["llm"], human), env["as_dict"](tune, human)
diff = [i for i in human if a[i] != b[i]]
print(f"   the two runs differ on {len(diff)} of 50 reviews, e.g. {diff[0]}:\n     run 1 {a[diff[0]]}\n     run 2 {b[diff[0]]}")
print("   temperature=0, but vLLM batches reviews differently in each run, and batching changes the floating-point sums.")
