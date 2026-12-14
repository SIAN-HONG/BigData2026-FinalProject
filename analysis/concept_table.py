"""Concept level over 4 datasets x 3 seeds: deletion / type match (out/concept_del_*.json) and steering (out/steer_*.json).
Mean of each ranking, runs where ours is significantly above / below it (user-paired bootstrap CI), t / Wilcoxon over the 12."""
import json, os, numpy as np
from scipy import stats
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out"))
DS, SEEDS = ["ml1m", "baby", "pet", "elec"], [0, 1, 2]
RUNS = [(d, s) for d in DS for s in SEEDS]

J = {r: json.load(open(f"concept_del_{r[0]}_s{r[1]}.json")) for r in RUNS}
names = list(J[RUNS[0]]["rows"])
for met in ("del_flip@1", "del_flip@3", "del_flip@5", "del_drop@5", "match@1", "match@3"):
    k = 1 if "drop" in met else 100
    print(f"\n== {met}" + "".join(f"{d:>8s}" for d in DS) + "     avg  ours>m ours<m   t       w")
    for n in [n for n in names if met in J[RUNS[0]]["rows"][n]]:
        v = np.array([k * J[r]["rows"][n][met][0] for r in RUNS])
        row = f"  {n:15s}" + "".join(f"{v[i * 3:i * 3 + 3].mean():8.1f}" for i in range(len(DS))) + f"{v.mean():8.1f}"
        if n != "ours":
            ci = [J[r]["diff_ours_minus"][n][met] for r in RUNS]
            d = np.array([c[0] for c in ci])
            row += f"  {sum(c[1] > 0 for c in ci):5d} {sum(c[2] < 0 for c in ci):5d}  {stats.ttest_1samp(d, 0).pvalue:.4f}  {stats.wilcoxon(d).pvalue:.4f}"
        print(row)

files = [f"steer_{d}_s{s}.json" for d, s in RUNS]
if all(os.path.exists(f) for f in files):
    S = [json.load(open(f)) for f in files]
    print("\n== steering: share of the top-10 with the steered label (%), mean over labels, then over runs")
    for n in ("before", "tc", "tc_random", "neurons"):
        v = [[100 * s["mean"][n]["top10_share"] for s in S[i * 3:i * 3 + 3]] for i in range(len(DS))]
        print(f"  {n:10s}" + "".join(f"{np.mean(x):8.1f}" for x in v) + f"{np.mean(v):8.1f}")
    up = lambda n: np.array([s["mean"][n]["top10_share"] - s["mean"]["before"]["top10_share"] for s in S])
    for n in ("tc_random", "neurons"):
        d = up("tc") - up(n)
        print(f"  tc gain - {n} gain: {100 * d.mean():+.1f} pts, {(d > 0).sum()}/12 runs, t p={stats.ttest_1samp(d, 0).pvalue:.4f}")
