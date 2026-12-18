"""Concept level over 4 datasets x 3 seeds: deletion / type match (out/concept_del_*.json) and steering (out/steer_*.json).
Mean of each ranking, runs where ours is significantly above / below it (user-paired bootstrap CI), t / Wilcoxon over the 12."""
import json, os, numpy as np
from scipy import stats
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out"))
DS, SEEDS = ["ml1m", "baby", "pet", "elec"], [0, 1, 2]
RUNS = [(d, s) for d in DS for s in SEEDS]

# *_gd.json = same runs with the genre_dir rows added (supervised diff-in-means baseline); preferred when present
# *_gdc.json = + controls genre_dir_nm (edit norm matched to ours) and genre_dir_hist (labels from history, not model top-1); preferred
pick = lambda f: next((g for g in (f.replace(".json", "_gdc.json"), f.replace(".json", "_gd.json")) if os.path.exists(g)), f)
J = {r: json.load(open(pick(f"concept_del_{r[0]}_s{r[1]}.json"))) for r in RUNS}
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

files = [pick(f"steer_{d}_s{s}.json") for d, s in RUNS]
if all(os.path.exists(f) for f in files):
    S = [json.load(open(f)) for f in files]
    print("\n== steering: share of the top-10 with the steered label (%), mean over labels, then over runs")
    SN = [n for n in ("before", "tc", "tc_random", "neurons", "genre_dir", "genre_dir_nm", "genre_dir_hist") if all(n in x["mean"] for x in S)]
    for n in SN:
        v = [[100 * s["mean"][n]["top10_share"] for s in S[i * 3:i * 3 + 3]] for i in range(len(DS))]
        print(f"  {n:10s}" + "".join(f"{np.mean(x):8.1f}" for x in v) + f"{np.mean(v):8.1f}")
    def gain(s, n, labs):   # mean over the labels in labs of (row n - before), top-10 share
        return np.mean([s["labels"][g][n]["top10_share"][0] - s["labels"][g]["before"]["top10_share"][0] for g in labs])
    for n in SN[2:]:
        d = np.array([gain(s, "tc", L) - gain(s, n, L) for s in S for L in [[g for g, r in s["labels"].items() if n in r]]])
        print(f"  tc gain - {n} gain: {100 * d.mean():+.1f} pts, {(d > 0).sum()}/12 runs, t p={stats.ttest_1samp(d, 0).pvalue:.4f}")
