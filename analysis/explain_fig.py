"""One user's three-layer explanation as a figure: films (Shapley) -> concepts (tc features) -> recommendation.
Reads out/trace_<data>_u<user>.json (run trace.py first). python analysis/explain_fig.py [trace json names...]
(default: every out/trace_*.json that has concept_genre) -> out/fig/explain_<data>_u<user>.png"""
import json, os, sys, textwrap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out"))
os.makedirs("fig", exist_ok=True)
BLUE, ORANGE, GRAY, LIGHT, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#d4d4d4", "#191919", "#666666"
MIN_W = .05                                        # film -> concept shares below 5% are not drawn
short = lambda t, n: t if len(t) <= n else t[:n - 1] + "…"


def box(ax, x, y, w, h, fc, ec):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=.012",
                                fc=fc, ec=ec, lw=1.2, zorder=2))


def draw(f):
    J = json.load(open(f))
    films, top = list(J["shapley"].items()), J["top_films"]            # films oldest first
    C, G, W, IG = J["concepts"], J["concept_genre"], J["film_concept"], J["concept_to_rec"]
    fig, ax = plt.subplots(figsize=(16, 8.2))
    ax.set_xlim(0, 1); ax.set_ylim(-.06, 1.02); ax.axis("off")

    # ---- column 1: last 12 films, Shapley bars -----------------------------------------------------------------------
    ys = [.9 - i * .8 / (len(films) - 1) for i in range(len(films))]
    m = max(abs(v) for _, v in films)
    X0, BW = .265, .085                                          # bar zero line, max bar length
    fy = {}
    for (t, v), y in zip(films, ys):
        hot = t in top
        ax.text(X0 - .045, y, short(t, 40), ha="right", va="center", fontsize=10.5, color=INK if hot else INK2,
                weight="bold" if hot else "normal")
        L = abs(v) / m * BW
        ax.barh(y, L, left=X0 if v > 0 else X0 - L, height=.045, color=BLUE if hot else (GRAY if v > 0 else LIGHT))
        ax.text(X0 + max(v, 0) / m * BW + .006, y, f"{v:+.2f}", va="center", fontsize=9.5, color=INK2)
        fy[t] = y
    ax.plot([X0, X0], [ys[-1] - .04, ys[0] + .04], color=INK2, lw=.8)
    unit = "films" if J["args"]["data"] == "ml1m" else "items"
    ax.text(X0 - .045, .99, f"Last 12 {unit} (oldest → newest)", ha="right", fontsize=12, weight="bold", color=INK)
    ax.text(X0 + .02, .99, "Shapley value", ha="left", fontsize=12, weight="bold", color=INK)

    # ---- column 2: concepts ------------------------------------------------------------------------------------------
    cy = [.85 - i * .7 / (len(C) - 1) for i in range(len(C))]
    CX, CW, CH = .57, .24, .135
    ax.text(CX, .99, "Concepts (transcoder features)", ha="center", fontsize=12, weight="bold", color=INK)
    for j, (c, g, y) in enumerate(zip(C, G, cy)):
        box(ax, CX, y, CW, CH, "white", INK2)
        ax.text(CX, y + .04, f"{c}:  {short(g['label'], 24)}", ha="center", va="center", fontsize=11, weight="bold", color=INK)
        ax.text(CX, y + .013, f"{100 * g['share_top5pct']:.0f}% of its top users vs {100 * g['share_all']:.0f}% overall",
                ha="center", va="center", fontsize=9, color=INK2)
        ex = ", ".join(short(e, 20) for e in g["examples"][:2])
        ax.text(CX, y - .014, f"e.g. {ex}", ha="center", va="center", fontsize=8.5, color=INK2, style="italic")
        v, t = max((W[i][j], top[i]) for i in range(len(top)))
        ax.text(CX, y - .043, f"{100 * v:.0f}% gone without {short(t, 24)}" if v >= MIN_W else "no top film removes ≥ 5%",
                ha="center", va="center", fontsize=9, color=BLUE if v >= MIN_W else INK2)
    # film -> concept edges, width = share of the concept that disappears when the film is deleted
    for t, row in zip(top, W):
        for v, y in zip(row, cy):
            if v >= MIN_W:
                ax.annotate("", (CX - CW / 2, y), (X0 + max(J["shapley"][t], 0) / m * BW + .045, fy[t]), zorder=1,
                            arrowprops=dict(arrowstyle="-", color=BLUE, lw=1 + 10 * min(v, 1), alpha=.35))

    # ---- column 3: recommendation ------------------------------------------------------------------------------------
    RX, RY, RW, RH = .865, .5, .21, .2
    box(ax, RX, RY, RW, RH, "#eaf2fc", BLUE)
    ax.text(RX, .99, "Recommendation", ha="center", fontsize=12, weight="bold", color=INK)
    ax.text(RX, RY + RH / 2 - .025, "Top-1", ha="center", va="center", fontsize=10, color=INK2)
    ax.text(RX, RY - .015, "\n".join(textwrap.wrap(short(J["target"], 66), 24)), ha="center", va="center",
            fontsize=11.5, weight="bold", color=INK, linespacing=1.15)
    mx = max(IG)
    for v, y in zip(IG, cy):
        ax.annotate("", (RX - RW / 2, RY), (CX + CW / 2, y), zorder=1,
                    arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1 + 10 * max(v, 0) / mx, alpha=.45))
        ax.text(CX + CW / 2 + .012, y + .015, f"{v:+.2f}", fontsize=9, color=ORANGE, ha="left")
    full, wo = J["full_top3"], J["top_film_deleted_top3"]
    flip = wo[0][0] != full[0][0]
    ax.text(RX, .2, f"Delete “{short(top[0], 24)}”:", ha="center", fontsize=10, color=INK2)
    ax.text(RX, .155, ("top-1 → " + short(wo[0][0], 28)) if flip else
            f"top-1 kept, score {full[0][1]:.2f} → {wo[0][1]:.2f}", ha="center", fontsize=10.5,
            color=ORANGE if flip else INK, weight="bold")

    ax.text(.0, -.045, f"Blue edge = share of the concept that disappears when that {unit[:-1]} is deleted (≥ 5% shown).   "
            "Orange edge = concept → recommendation (signed integrated gradients).   "
            f"Shapley values sum to the score change of deleting all 12 (error {J['efficiency_err']:.0e}).",
            fontsize=9, color=INK2)
    name = os.path.basename(f).replace("trace_", "explain_").replace(".json", ".png")
    fig.savefig(f"fig/{name}", dpi=200, bbox_inches="tight"); plt.close(fig); print("fig/" + name)


files = sys.argv[1:] or sorted(f for f in os.listdir(".") if f.startswith("trace_") and "concept_genre" in open(f).read())
for f in files:
    draw(f)
