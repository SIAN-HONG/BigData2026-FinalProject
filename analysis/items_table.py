"""Film-level benchmark summary over 4 datasets x 3 seeds: mean of each method for DEL@3 flip / INS@3 top-1,
and how many of the 12 runs have ours significantly above / below each method (user-paired bootstrap CI)."""
import json, os, numpy as np
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out"))
DS, SEEDS = ["ml1m", "baby", "pet", "elec"], [0, 1, 2]
J = {(d, s): json.load(open(f"items_{d}_s{s}.json")) for d in DS for s in SEEDS}
methods = list(J["ml1m", 0]["rows"])
for met in ("del_flip@3", "ins_top1@3"):
    if met not in J["ml1m", 0]["rows"]["ours"]:
        met = next(k for k in J["ml1m", 0]["rows"]["ours"] if k.startswith(met.split("@")[0][:6]) and k.endswith("@3"))
    print(f"\n== {met} (x100)   " + "".join(f"{d:>7s}" for d in DS) + "    avg   ours>m ours<m")
    for m in sorted(methods, key=lambda m: -np.mean([J[k]["rows"][m][met][0] for k in J])):
        v = [np.mean([J[d, s]["rows"][m][met][0] for s in SEEDS]) * 100 for d in DS]
        w = l = ""
        if m != "ours":
            ci = [J[k]["diff_ours_minus"][m][met] for k in J]
            w, l = sum(c[1] > 0 for c in ci), sum(c[2] < 0 for c in ci)
        print(f"  {m:13s}" + "".join(f"{x:7.1f}" for x in v) + f"  {np.mean(v):6.1f}   {w!s:>5} {l!s:>5}")

if "spinrec" in methods:   # SPINRec paired against kernel_shap / ig_input: runs where it is significantly above / below
    for met in ("del_flip@3", "ins_top1@3"):
        for m in ("kernel_shap", "ig_input"):
            ci = [J[k]["diff_spinrec_minus"][m][met] for k in J]
            print(f"spinrec - {m:12s} {met}: mean {np.mean([c[0] for c in ci]) * 100:+.1f}  above {sum(c[1] > 0 for c in ci)}/12  below {sum(c[2] < 0 for c in ci)}/12")
