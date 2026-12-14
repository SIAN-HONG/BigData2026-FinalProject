"""Every slide figure from out/*.json -> out/fig/*.png (run from Final-Project: python analysis/figures.py).
Values = mean over 4 datasets x 3 seeds (12 runs), error bar = 95% CI of that mean (t), K = 16."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out"))
os.makedirs("fig", exist_ok=True)
DS, SEEDS = ["ml1m", "baby", "pet", "elec"], [0, 1, 2]
RUNS = [(d, s) for d in DS for s in SEEDS]
DICTS = ["tc", "saestd", "sae", "pca", "neurons"]
NAME = {"tc": "TC\n(ours)", "saestd": "SAE\n(std)", "sae": "SAE", "pca": "PCA", "neurons": "MLP\nneurons",
        "random": "Random dirs", "probe": "Linear probe"}
BLUE, ORANGE, GRAY, LIGHT, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#d4d4d4", "#191919", "#666666"
COLOR = {"tc": BLUE, "neurons": ORANGE}                    # the one comparison the story rests on; rest gray
col = lambda k: COLOR.get(k, GRAY)
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 13,
                     "axes.titleweight": "bold", "savefig.dpi": 200, "savefig.bbox": "tight"})
load = lambda f: json.load(open(f))


def mci(x):
    x = np.asarray(x, float)
    return x.mean(), stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def bars(ax, keys, vals, fmt="{:.1f}", horizontal=False):
    """vals: key -> per-run list. Bars with CI whiskers, value printed at the bar end."""
    m = [mci(vals[k]) for k in keys]
    pos = np.arange(len(keys))
    if horizontal:
        ax.barh(pos, [a for a, _ in m], xerr=[b for _, b in m], color=[col(k) for k in keys], height=.62,
                error_kw=dict(ecolor=INK2, lw=1, capsize=0))
        for p, (a, b) in zip(pos, m): ax.text(a + b + .8, p, fmt.format(a), va="center", color=INK, fontsize=11)
        ax.set_yticks(pos, [NAME.get(k, k) for k in keys]); ax.invert_yaxis()
    else:
        ax.bar(pos, [a for a, _ in m], yerr=[b for _, b in m], color=[col(k) for k in keys], width=.62,
               error_kw=dict(ecolor=INK2, lw=1, capsize=0))
        for p, (a, b) in zip(pos, m): ax.text(p, a + b + .6, fmt.format(a), ha="center", color=INK, fontsize=11)
        ax.set_xticks(pos, [NAME.get(k, k) for k in keys])
    return m


def save(fig, name):
    fig.savefig(f"fig/{name}.png"); plt.close(fig); print("fig/" + name + ".png")


# ---- per-run numbers -------------------------------------------------------------------------------------------------
sfx = lambda v: "" if v == "mean" else "_" + v
E2 = {b: {k: [100 * load(f"restore_{d}_s{s}_d0_rank1{sfx(b)}.json")["rows"][f"{k}_ig"]["with_own"][0][0] for d, s in RUNS]
          for k in DICTS} for b in ("mean", "zero", "resample")}
E1 = {a: {k: [100 * load(f"recon_{d}_s{s}_d0_rank1{sfx(a)}.json")["rows"][f"{k}_ig"]["share"][0] for d, s in RUNS]
          for k in DICTS} for a in ("mean", "zero", "resample")}
CON = {k: [(lambda j: j["probe_M1"] if k == "probe" else j[k]["M1_recovery"])(load(f"concept_{d}_s{s}.json"))
           for d, s in RUNS] for k in DICTS + ["random", "probe"]}

# ---- 1-2. faithfulness: E2 recovery and E1 share, one panel per baseline ---------------------------------------------
for tag, D, title, ylab in [("e2_restore", E2, "IG baseline", "Score recovered (%)"),
                            ("e1_recon", E1, "Ablation", "Score share kept (%)")]:
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, b in zip(axs, D):
        bars(ax, DICTS, D[b]); ax.set_title(f"{title}: {b}")
        ax.grid(axis="y", color=LIGHT, lw=.6); ax.set_axisbelow(True)
    axs[0].set_ylabel(ylab)
    save(fig, tag)

# ---- 3. alignment: concept AUC, probe as ceiling ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.2))
keys = DICTS + ["random"]
bars(ax, keys, CON)
p = np.mean(CON["probe"])
ax.axhline(p, color=INK2, ls="--", lw=1); ax.text(len(keys) - .5, p + .6, f"Linear probe {p:.1f}", ha="right", color=INK2)
ax.axhline(50, color=LIGHT, lw=1)
ax.set_ylim(45, 95); ax.set_ylabel("Concept AUC (%)"); ax.set_title("Alignment: best single unit per genre")
save(fig, "concept_auc")

# ---- 4. the finding: alignment vs faithfulness ------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 4.8))
for k in DICTS:
    x, y = np.mean(CON[k]), np.mean(E2["mean"][k])
    ax.scatter(x, y, s=110, color=col(k), edgecolor="white", linewidth=2, zorder=3)
    ax.annotate("Transcoder (ours)" if k == "tc" else NAME[k].replace("\n", " "), (x, y), xytext=(8, 6), textcoords="offset points", color=INK)
r = np.mean(CON["random"])
ax.axvline(r, color=INK2, ls="--", lw=1); ax.text(r + .1, np.mean(ax.get_ylim()), "Random dirs", color=INK2, rotation=90, va="center")
ax.set_xlabel("Alignment: concept AUC (%)"); ax.set_ylabel("Faithfulness: E2 recovery (%)")
ax.set_title("Alignment ≠ faithfulness"); ax.grid(color=LIGHT, lw=.6); ax.set_axisbelow(True)
save(fig, "align_vs_faith")

# ---- 5. sanity check: trained vs untrained model ----------------------------------------------------------------------
S = [load(f"sanity_{d}_s{s}.json")["concept"]["label_trained_top1"] for d, s in RUNS]
keys = ["tc", "neurons", "random", "probe"]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
pos, w = np.arange(len(keys)), .36
for j, (m, c) in enumerate([("trained", None), ("untrained", LIGHT)]):
    v = [mci([x[m][k] for x in S]) for k in keys]
    ax.bar(pos + (j - .5) * w, [a for a, _ in v], w * .94, yerr=[b for _, b in v], label=f"{m} SASRec",
           color=[c or col(k) for k in keys], error_kw=dict(ecolor=INK2, lw=1))
    for p_, (a, b) in zip(pos, v): ax.text(p_ + (j - .5) * w, a + b + .6, f"{a:.1f}", ha="center", fontsize=10)
ax.axhline(50, color=INK2, lw=.8, ls=":"); ax.text(len(keys) - .15, 50.4, "chance", color=INK2, fontsize=10, ha="right", va="bottom")
ax.set_xticks(pos, [NAME[k] for k in keys]); ax.set_ylim(40, 100); ax.set_ylabel("Concept AUC (%)")
ax.set_title("Sanity check: randomize the model, the metric drops to chance")
ax.legend(frameon=False, handles=[plt.Rectangle((0, 0), 1, 1, color=GRAY), plt.Rectangle((0, 0), 1, 1, color=LIGHT)],
          labels=["trained", "untrained"], loc="upper left")
save(fig, "sanity")

# ---- 6. film level: DEL@3 flip and INS@3 top-1 ------------------------------------------------------------------------
I = {k: load(f"items_{d}_s{s}.json")["rows"] for d, s in RUNS for k in [(d, s)]}
methods = list(I[RUNS[0]])
COLOR["ours"], COLOR["kernel_shap"] = BLUE, ORANGE
NAME.update(ours="Ours (signed IG)", kernel_shap="KernelSHAP (exact)", ig_input="IG (input)", loo="Leave-one-out",
            grad_x_input="Grad × input", latest="Most recent", rollout="Attn rollout", grad_sam="Grad-SAM",
            attention="Attention", random="Random")
fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(wspace=.6))
for ax, met, t in zip(axs, ["del_flip@3", "ins_top1@3"], ["Delete top-3 films: top-1 flips (%)", "Keep only top-3 films: top-1 kept (%)"]):
    v = {m: [100 * I[r][m][met][0] for r in RUNS] for m in methods}
    keys = sorted(methods, key=lambda m: -np.mean(v[m]))
    bars(ax, keys, v, horizontal=True); ax.set_title(t); ax.set_xlim(0, 105)
save(fig, "items")
COLOR.pop("ours"); COLOR.pop("kernel_shap")

# ---- 7. ML-1M width sweep: concept AUC vs model width ----------------------------------------------------------------
W = [16, 32, 64, 128]
fw = lambda w, s: f"concept_ml1m_s{s}{'' if w == 64 else f'_d{w}'}.json"
fig, ax = plt.subplots(figsize=(6.8, 4.4))
ends = []
for k in ["probe", "neurons", "tc", "random"]:
    auc = lambda j: j["probe_M1"] if k == "probe" else j[k]["M1_recovery"]
    y = [np.mean([auc(load(fw(w, s))) for s in SEEDS]) for w in W]
    c = INK2 if k == "probe" else col(k)
    ax.plot(W, y, marker="o", ms=8, lw=2, color=c, ls="--" if k == "probe" else "-")
    ends.append([y[-1], "Transcoder (ours)" if k == "tc" else NAME[k].replace("\n", " ")])
ends.sort(key=lambda e: -e[0])
for i in range(1, len(ends)):                               # ends sorted top-down: push each label below the last
    ends[i][0] = min(ends[i][0], ends[i - 1][0] - 1.3)
for y, t in ends: ax.text(W[-1] * 1.08, y, t, va="center", color=INK)
ax.set_xscale("log", base=2); ax.set_xticks(W, map(str, W)); ax.set_xlim(13, 128 * 1.9)
ax.set_xlabel("SASRec width d (ML-1M)"); ax.set_ylabel("Concept AUC (%)"); ax.set_title("Width sweep")
ax.grid(color=LIGHT, lw=.6); ax.set_axisbelow(True)
save(fig, "width")

# ---- 8. concept deletion: top-1 flips when the top-K concepts of each ranking are deleted ------------------------------
CD = {r: load(f"concept_del_{r[0]}_s{r[1]}.json")["rows"] for r in RUNS}
KS = [1, 3, 5, 10]
NAME.update(ours="Ours (TC + signed IG)", neurons_ig="Neurons + IG", tc_act="TC, largest activation",
            tc_random="TC, random active", neurons_random="Neurons, random")
COLOR.update(ours=BLUE, neurons_ig=ORANGE)
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ends = []
for n in ["ours", "neurons_ig", "tc_act", "tc_random", "neurons_random"]:
    y = [np.mean([100 * CD[r][n][f"del_flip@{k}"][0] for r in RUNS]) for k in KS]
    ax.plot(KS, y, marker="o", ms=7, lw=2.4 if n in COLOR else 1.5, color=col(n), ls="-" if n in COLOR else "--")
    ends.append([y[-1], NAME[n]])
ends.sort(key=lambda e: -e[0])
for i in range(1, len(ends)):
    ends[i][0] = min(ends[i][0], ends[i - 1][0] - 3.2)
for y, t in ends: ax.text(KS[-1] + .4, y, t, va="center", color=INK)
ax.set_xticks(KS); ax.set_xlim(.5, 16.5); ax.set_ylim(0, None)
ax.set_xlabel("Concepts deleted (K)"); ax.set_ylabel("Top-1 recommendation changes (%)")
ax.set_title("Delete the explanation's concepts → the recommendation changes")
ax.grid(color=LIGHT, lw=.6); ax.set_axisbelow(True)
save(fig, "concept_del")
COLOR.pop("ours"); COLOR.pop("neurons_ig")

# ---- 9. steering on ML-1M: top-10 share of a genre before / after turning its concept up -----------------------------
ST = [load(f"steer_ml1m_s{s}.json")["labels"] for s in SEEDS]
gs = [g for g in ST[0] if all(g in s for s in ST)]
v = {n: np.array([[100 * s[g][n]["top10_share"][0] for s in ST] for g in gs]).mean(1) for n in ("before", "tc", "tc_random")}
o = np.argsort(-(v["tc"] - v["before"]))
fig, ax = plt.subplots(figsize=(12, 4.4))
pos, w = np.arange(len(gs)), .27
for j, (n, c, lbl) in enumerate([("before", LIGHT, "Before"), ("tc_random", GRAY, "Random concept turned up"),
                                 ("tc", BLUE, "Genre concept turned up")]):
    ax.bar(pos + (j - 1) * w, v[n][o], w * .92, color=c, label=lbl)
ax.set_xticks(pos, [gs[i] for i in o], rotation=30, ha="right")
ax.set_ylabel("Top-10 items of that genre (%)"); ax.legend(frameon=False, loc="upper right")
ax.set_title("Steering (MovieLens-1M): turn one concept up to its 99th percentile")
ax.grid(axis="y", color=LIGHT, lw=.6); ax.set_axisbelow(True)
save(fig, "steer_ml1m")
