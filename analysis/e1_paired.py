"""E1 paired test: tc_ig minus each dictionary's ig row (and tc_size), K=16, per ablation (mean | zero | resample).
Metric: share (score share kept, 1 - gap/gap_nothing) and top10 overlap. Level 1 = user-paired bootstrap CI per run
(diff_tc_ig_minus in recon_*.json); level 2 = t / Wilcoxon over the 12 (dataset, seed) mean differences."""
import json, os, sys, numpy as np
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out"))
from scipy import stats
A = sys.argv[1] if len(sys.argv) > 1 else "mean"
DS, SEEDS, OTHERS = ["ml1m", "baby", "pet", "elec"], [0, 1, 2], ["neurons_ig", "saestd_ig", "sae_ig", "pca_ig", "tc_size", "tc_random"]
J = {(d, s): json.load(open(f"recon_{d}_s{s}_d0_rank1{'' if A == 'mean' else '_' + A}.json")) for d in DS for s in SEEDS}
sign = lambda m, lo, hi: "+" if lo > 0 else "-" if hi < 0 else "0"
for m in ("share", "top10"):
    print(f"\n== ablation {A}, metric {m}, K=16")
    print("row mean:", "  ".join(f"{n} {100 * np.mean([J[k]['rows'][n][m][0] for k in J]):.1f}"
                                 for n in ["tc_ig"] + OTHERS if n in J["ml1m", 0]["rows"]))
    for o in [o for o in OTHERS if f"{o}|16" in J["ml1m", 0]["diff_tc_ig_minus"]]:
        row, allm = f"{o:11s}", []
        for d in DS:
            v = [J[d, s]["diff_tc_ig_minus"][f"{o}|16"][m] for s in SEEDS]
            x = np.array([q[0] for q in v]) * 100; allm += list(x)
            row += f"{x.mean():+6.1f} [{''.join(sign(*q) for q in v)}]"
        allm = np.array(allm)
        print(row + f"   pooled {allm.mean():+5.1f} {(allm > 0).sum():2d}/12 t={stats.ttest_1samp(allm, 0).pvalue:.3f} "
                    f"w={stats.wilcoxon(allm).pvalue:.3f}")
