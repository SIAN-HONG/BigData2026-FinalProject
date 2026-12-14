"""One user's explanation: python trace.py ml1m [--user N | --title "Star Wars"] [--dict tc]
films --(weights)--> concepts --(weights)--> recommendation (recircuit/explain.py): last 12 films, top films by Shapley value,
top concepts by signed IG, film x concept weights (change of the concept when the film is deleted), concept -> recommendation
weights, the Shapley efficiency check and the model's top 3 with / without the top film. json -> out/trace_<data>_u<user>.json.
Concept names (no LLM): among the 5% of 3000 held users where a concept is largest, the genre / category of the model's
top-1 with the highest lift over all users (labels as in evals.concept), and the most common top-1 titles there. E2 (restore) is no longer part of trace.py."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from evals.concept import labels
from evals.items import cand_mask, drop
from evals.steer import Q, lift, steer
from recircuit import data
from recircuit.circuit import Tracer
from recircuit.config import BATCH, LAST
from recircuit.dicts import KINDS, build, mlp_io
from recircuit.explain import explain
from recircuit.model import dev, load_model, mask_seen, run

OUT = Path(__file__).resolve().parent / "out"
# default held index per dataset (else 0). ml1m: the slides' Terminator user (top-1 The Terminator), the only held row whose
# last 12 items equal the history of the example user shown in the project slides (data.load("ml1m").seqs[3885]).
DEFAULT_USER = {"ml1m": 2516}


def find(D, net, sub):
    """First held user whose top-1 title contains sub (case-insensitive)."""
    x = data.xy(D, D.held)[0]
    with torch.no_grad():
        t = torch.cat([mask_seen(net.score(run(net, b)), b).argmax(1) for b in x.split(BATCH)]).tolist()
    hit = [i for i, j in enumerate(t) if sub.lower() in D.titles[j].lower()]
    if not hit:
        raise SystemExit(f"no held user has a top-1 title containing {sub!r}")
    return hit[0]


def top3(s, x):
    m = mask_seen(s, x)[0]
    return [(int(i), float(s[0, i] - s[0].mean())) for i in m.topk(3).indices]


def names(args, nE, target="rank1"):
    """{node -> "name, AUC"} from E3's summaries out/naming_<data>_s<seed>_d<dict seed>_<target>_<namer>_<judge>.json
    (only its 60 named nodes; the newest summary wins)."""
    o, pre = {}, f"naming_{args.data}_s{args.seed}_d{args.dict_seed}_{target}_"
    summaries = [f for f in OUT.glob(pre + "*.json") if f.name[len(pre):].split("_")[0] not in ("ctx", "names", "judge")]
    for f in sorted(summaries, key=lambda f: f.stat().st_mtime):
        for r in json.load(open(f)).get("nodes", {}).get(args.dict, []):
            o[nE + r["node"]] = f"{r['label']}, AUC {100 * r['auc']:.0f}"
    return o


def genre_names(D, net, tr, cid, n=3000, q=20):
    """Per concept (feature id over nl x n0), among the 1/q of n held users where it is largest: the label (genre of the
    model's top-1) with the highest lift = share there / share overall (labels on >= 5% of those users and >= 2% of all), and the 3 most
    common top-1 titles. Returns [(label, share there, share overall, [titles])]."""
    x = data.xy(D, D.held[:n])[0]
    with torch.no_grad():
        Z = torch.cat(tr.capture(x).z, 1)[:, cid].cpu().numpy()
        t = torch.cat([mask_seen(net.score(run(net, b)), b).argmax(1) for b in x.split(BATCH)]).tolist()
    lab = labels(D, D.name, False)
    G = sorted({g for i in t for g in lab[i]})
    Y = np.array([[g in lab[i] for g in G] for i in t], float)
    out = []
    for j in range(len(cid)):
        top = np.argsort(-Z[:, j])[:len(Z) // q]
        there, base = Y[top].mean(0), Y.mean(0)
        g = np.where((there >= .05) & (base >= .02), there / base, 0).argmax()   # rare labels: lift is noise
        ex = [D.titles[i] for i, _ in Counter(t[k] for k in top).most_common(3)]
        out.append((G[g], float(there[g]), float(base[g]), ex))
    return out


def steer_one(D, net, tr, x, genre, strength=1., n=3000):
    """Turn up, for this user, the concept with the highest lift for genre (over n held users, as evals.steer) to its
    99th percentile x strength; print and return the top 5 before / after."""
    h = data.xy(D, D.held[:n])[0]
    with torch.no_grad():
        Z = torch.cat(tr.capture(h).z, 1).cpu().numpy()
        t = torch.cat([mask_seen(net.score(run(net, b)), b).argmax(1) for b in h.split(BATCH)]).tolist()
    lab = labels(D, D.name, False)
    G = sorted({g for i in t for g in lab[i]})
    hit = [g for g in G if genre.lower() in g.lower()]
    if not hit:
        raise SystemExit(f"no label contains {genre!r}; labels: {G}")
    gi = G.index(hit[0])
    L = lift(Z, np.array([[g in lab[i] for g in G] for i in t], float))
    u = int(L[:, gi].argmax())
    q = strength * float(np.percentile(Z[:, u], Q))
    with torch.no_grad():
        before, after = mask_seen(net.score(run(net, x)), x)[0], mask_seen(steer(tr, x, u, q), x)[0]
    T = lambda i: D.titles[int(i)] or f"item {int(i)}"
    top5 = lambda s: [(T(i), hit[0] in lab[int(i)]) for i in s.topk(5).indices]
    name = f"L{u // tr.n0 + 1} F{u % tr.n0}"
    print(f"\nsteer: {name} (highest lift for {hit[0]}: x{L[u, gi]:.1f}) set to {q:.3f} ({strength:g} x its {Q}th percentile)")
    for (a, ga), (b, gb) in zip(top5(before), top5(after)):
        print(f"  {'*' if ga else ' '} {a[:42]:42s} -> {'*' if gb else ' '} {b[:42]}")
    print(f"  (* = {hit[0]})")
    return {"genre": hit[0], "concept": name, "lift": float(L[u, gi]), "value": q, "strength": strength, "top5_before": top5(before),
            "top5_after": top5(after)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", choices=list(data.DATASETS))
    ap.add_argument("--user", type=int, help="held index (default: the Terminator user on ml1m, else 0)")
    ap.add_argument("--title", help="title substring: the first held user whose top-1 matches")
    ap.add_argument("--seed", type=int, default=0, help="model seed")
    ap.add_argument("--dict-seed", type=int, default=0)
    ap.add_argument("--dict", default="tc", choices=[k for k in KINDS if k != "random"])
    ap.add_argument("--steer", help="genre / category: turn up the concept with the highest lift for it (evals.steer) "
                                    "for this user and show the top 5 before / after")
    ap.add_argument("--strength", type=float, default=1., help="steer: value = strength x the concept's 99th percentile")
    args = ap.parse_args()

    D = data.load(args.data)
    net = load_model(D, args.seed)
    fit_x = data.xy(D, D.fit, 2)[0]
    u = find(D, net, args.title) if args.title else args.user if args.user is not None else DEFAULT_USER.get(args.data, 0)
    x = data.xy(D, [D.held[u]])[0]
    assert int((x > 0).sum()) >= LAST, f"user has fewer than {LAST} films"
    io = mlp_io(net, fit_x)
    tr = Tracer(net, build(args.dict, net, io, args.dict_seed), fit_x, io)
    T = lambda i: D.titles[int(i)] or f"item {int(i)}"
    nm = names(args, 0)

    with torch.no_grad():
        s0 = net.score(run(net, x))
        t = mask_seen(s0, x).argmax(1)
    E = explain(net, tr, x, t, LAST, 3, 5)
    with torch.no_grad():
        top = int(E["film"][0, 0])
        sd = net.score(run(net, drop(x, cand_mask(x, torch.arange(LAST, device=dev)[None] == top, LAST))))
    last = [int(i) for i in x[0, -LAST:]]
    films = [T(last[j]) for j in E["film"][0].tolist()]
    cid = E["concept"][0].tolist()
    cname = [f"L{c // tr.n0 + 1} F{c % tr.n0}" + (f" ({nm[c]})" if c in nm else "") for c in cid]
    gn = genre_names(D, net, tr, cid)
    w, cs = E["w"][0].tolist(), E["concept_score"][0].tolist()
    full, wo = top3(s0, x), top3(sd, x)
    err = float(E["eff_err"][0])
    R = {"args": vars(args), "held_index": u, "user": D.held[u], "last12": [T(i) for i in last if i], "target": T(t),
         "shapley": {T(i): float(v) for i, v in zip(last, E["shap"][0]) if i}, "top_films": films,
         "concepts": cname,
         "concept_genre": [{"label": g, "share_top5pct": a, "share_all": b, "examples": e} for g, a, b, e in gn], "film_concept": w, "concept_to_rec": cs, "efficiency_err": err,
         "full_top3": [(T(i), v) for i, v in full], "top_film_deleted_top3": [(T(i), v) for i, v in wo]}

    print(f"\n{args.data} held user {u} (user {D.held[u]}), {args.dict}; recommendation: {T(t)}\nlast {LAST} films (Shapley value):")
    for i, v in zip(last, E["shap"][0].tolist()):
        print(f"  {T(i)[:50]:50s} {v:+.3f}")
    print("top films -> concepts (weight = share of the concept that goes away when the film is deleted)")
    print(f"  {'':40s}" + "".join(f"{c[:34]:>36s}" for c in cname))
    for f, v, r in zip(films, E["film_shap"][0].tolist(), w):
        print(f"  {f[:30]:30s} {v:+7.3f}  " + "".join(f"{q:+36.0%}" for q in r))
    print(f"  {'top genre (top 5% vs all users)':40s}" + "".join(f"{g[:18] + f' {a:.0%} vs {b:.0%}':>36s}" for g, a, b, _ in gn))
    print(f"  {'concept value':40s}" + "".join(f"{q:36.3f}" for q in E["z"][0].tolist()))
    print(f"  {'concept -> recommendation (IG)':40s}" + "".join(f"{q:+36.3f}" for q in cs))
    print(f"efficiency: sum Shapley = val(intact) - val(all {LAST} deleted); max abs error {err:.2e} "
          f"({float(E['v_full'][0]):.3f} - {float(E['v_none'][0]):.3f})")
    print(f"top 3 full model:         {[(t_[:30], round(v, 2)) for t_, v in R['full_top3']]}")
    print(f"top 3 without {films[0][:25]}: {[(t_[:30], round(v, 2)) for t_, v in R['top_film_deleted_top3']]}")
    if args.steer:
        R["steer"] = steer_one(D, net, tr, x, args.steer, args.strength)
    out = OUT / f"trace_{args.data}_u{u}.json"
    OUT.mkdir(exist_ok=True)
    json.dump(R, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
