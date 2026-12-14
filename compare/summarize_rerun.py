"""Tables for compare/docs/rerun_3seeds.md from compare/out/baselines_ml1m_s{0,1,2}.json, concept_recsae_*, ../out/concept_ml1m_s*.json."""
import json, numpy as np
from pathlib import Path
O = Path(__file__).resolve().parent / "out"
R = [json.load(open(O / f"baselines_ml1m_s{s}.json")) for s in range(3)]
ks, k2 = R[0]["cfg"]["K"], R[0]["E2_K"]
rows = ["tc_ig", "recsae_act", "recsae_ig", "loo", "tc_edges_only"]
ms = lambda v: f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}"
def table(title, head, get):
    print(f"\n### {title}\n\n| row | " + " | ".join(head) + " |\n|---|" + "---|" * len(head))
    for r in rows:
        print(f"| {r} | " + " | ".join(get(r, i) for i in range(len(head))) + " |")
table("E1 top-10 overlap (%), mean ± sd over 3 seeds", [f"K={k}" for k in ks], lambda r, i: ms([100 * x["E1"][r]["top10"][i] for x in R]))
table("E1 per seed (s0 / s1 / s2)", [f"K={k}" for k in ks], lambda r, i: " / ".join(f"{100 * x['E1'][r]['top10'][i]:.1f}" for x in R))
e2 = lambda x, r, i, w="with_own": 100 * x["E2"][r][w][i][0]
table("E2 recovery (%), mean ± sd", [f"K={k}" for k in k2], lambda r, i: ms([e2(x, r, i) for x in R]))
table("E2 per seed (s0 / s1 / s2)", [f"K={k}" for k in k2], lambda r, i: " / ".join(f"{e2(x, r, i):.1f}" for x in R))
table("E2 recovery without own-edges (%), mean ± sd", [f"K={k}" for k in k2], lambda r, i: ms([e2(x, r, i, "without_own") for x in R]))
def pooled(key):  # per-seed paired diff [val, lo, hi]; mean of the 3 values and CI endpoints (pp)
    return " / ".join(f"{100*x[key][0]:+.1f} [{100*x[key][1]:+.1f},{100*x[key][2]:+.1f}]" for x in R) + f" ; mean {100*np.mean([x[key][0] for x in R]):+.1f}"
for name, field, hd in (("E1 paired diff ours - row, top-10 overlap pp, K=16 and 32", "E1_diff_tc_ig_minus", ks), ("E2 paired diff ours - row, recovery pp", "E2_diff_tc_ig_minus", k2)):
    print(f"\n### {name}: per seed value [95% CI] ; mean\n\n| row | K | diff |\n|---|---|---|")
    for r in rows[1:]:
        for K in ([16, 32] if field.startswith("E1") else k2):
            print(f"| {r} | {K} | {pooled(f'{r}|{K}')} |" if False else f"| {r} | {K} | " + (" / ".join(f"{100*x[field][f'{r}|{K}'][0]:+.1f} [{100*x[field][f'{r}|{K}'][1]:+.1f},{100*x[field][f'{r}|{K}'][2]:+.1f}]" for x in R) + f" ; mean {100*np.mean([x[field][f'{r}|{K}'][0] for x in R]):+.1f}") + " |")
C = [json.load(open(O / f"concept_recsae_ml1m_s{s}.json"))["M1_recovery"] for s in range(3)]
D = [json.load(open(O.parent.parent / "out" / f"concept_ml1m_s{s}.json")) for s in range(3)]
print("\n### Concept AUC M1 (coarse genre), mean ± sd\n\n| unit | s0 / s1 / s2 | mean ± sd |\n|---|---|---|")
for n, v in [("recsae latents (k=8, 1024)", C)] + [(k, [d[k]["M1_recovery"] for d in D]) for k in ("tc", "sae", "saestd", "pca", "neurons", "random")] + [("probe", [d["probe_M1"] for d in D])]:
    print(f"| {n} | {' / '.join(f'{x:.1f}' for x in v)} | {ms(v)} |")
