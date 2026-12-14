"""E2 paired test: tc_ig minus each baseline's IG row, K=16, with own edges.
Level 1 = per (dataset, seed): user-paired bootstrap CI stored in restore_*.json (diff_tc_ig_minus).
Level 2 = across seeds: one-sample t on the 3 (or 12 pooled) per-seed mean differences."""
import json, os, sys, numpy as np
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out"))
from scipy import stats
DS, SEEDS, OTHERS = ["ml1m", "baby", "pet", "elec"], [0, 1, 2], ["neurons_ig", "saestd_ig", "sae_ig", "pca_ig", "tc_size"]
B = sys.argv[1] if len(sys.argv) > 1 else "mean"     # IG baseline: mean | zero | resample
R = {(d, s): json.load(open(f"restore_{d}_s{s}_d0_rank1{'' if B == 'mean' else '_' + B}.json"))["diff_tc_ig_minus"] for d in DS for s in SEEDS}
def sign(m, lo, hi): return "+" if lo > 0 else "-" if hi < 0 else "0"
print(f"{'vs':11s}" + "".join(f"{d:>22s}" for d in DS) + f"{'pooled 12':>24s}")
for o in [o for o in OTHERS if f"{o}|16" in R["ml1m", 0]]:
    row, allm = f"{o:11s}", []
    for d in DS:
        v = [R[d, s][f"{o}|16"]["with_own"] for s in SEEDS]
        m = np.array([x[0] for x in v]) * 100; allm += list(m)
        p = stats.ttest_1samp(m, 0).pvalue
        row += f"{m.mean():+6.1f} [{''.join(sign(*x) for x in v)}] p={p:.2f}"
    allm = np.array(allm); p = stats.ttest_1samp(allm, 0).pvalue; w = stats.wilcoxon(allm).pvalue
    row += f"  {allm.mean():+5.1f} {(allm>0).sum():2d}/12 t={p:.3f} w={w:.3f}"
    print(row)
