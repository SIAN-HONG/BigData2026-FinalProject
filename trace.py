"""One user's circuit: python trace.py ml1m [--user N | --title "Star Wars"] [--k 16] [--dict tc]
Prints the user's last 12 items, the full model's vs the circuit's top 3, the top-K nodes (IG and the score drop when that
node alone goes to its mean), arrows (node -> an active feature that changes >= 10% when the node goes to its mean) and this
user's E2 (delete the most influential of the last 12 items, put back the K nodes). json -> out/trace_<data>_u<user>_k<K>.json.
Feature names come from E3's output in out/ when it exists (never calls an LLM)."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from recircuit import data, rank
from recircuit.circuit import Tracer, cut, own_edges, pick_deletion, restore, val
from recircuit.config import BATCH, LAST
from recircuit.dicts import KINDS, build, mlp_io
from recircuit.model import dev, load_model, mask_seen, mlp, run

OUT = Path(__file__).resolve().parent / "out"
# default held index per dataset (else 0). ml1m: the slides' Terminator user (top-1 The Terminator), the only held row whose
# last 12 items equal the history of the example user shown in the project slides (data.load("ml1m").seqs[3885]).
DEFAULT_USER = {"ml1m": 2516}
ARROW = .1       # arrow when an active feature changes by >= 10% of its value
N_RANDOM = 50    # random draws for E2's random row


def find(D, net, sub):
    """First held user whose top-1 title contains sub (case-insensitive)."""
    x = data.xy(D, D.held)[0]
    with torch.no_grad():
        t = torch.cat([mask_seen(net.score(run(net, b)), b).argmax(1) for b in x.split(BATCH)]).tolist()
    hit = [i for i, j in enumerate(t) if sub.lower() in D.titles[j].lower()]
    if not hit:
        raise SystemExit(f"no held user has a top-1 title containing {sub!r}")
    return hit[0]


@torch.no_grad()
def off(tr, x, t, j=None):
    """Intact run with node j alone at its mean (None: no node) -> val of t and all features (all layers).
    A feature is switched by adding dec(feature at mean) - dec(actual) to the original MLP output (no reconstruction error)."""
    z = {}

    def attn(k, C, p):
        if j is not None and j < tr.nE and j // (tr.H * tr.L) == k:
            h, q = divmod(j % (tr.H * tr.L), tr.L)
            C = C.clone()
            C[:, h, q] = tr.ME[k][h, q]
        return C

    def ff(k, v):
        d = tr.dic[k]
        z[k] = d.enc(v[:, -1])
        e, f = z[k].clone(), (j - tr.nE - k * tr.n0) if j is not None else -1
        if 0 <= f < d.size:
            e[:, f] = tr.MN[k][f]
        y = mlp(tr.layers[k], v).clone()
        y[:, -1] += d.dec(e) - d.dec(z[k])
        return y
    return float(val(tr.scores(x, attn, ff), t)[0]), torch.cat([z[k] for k in range(tr.nl)], 1)[0]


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


def e2(tr, x, t, ours, K, gen):
    """This user's E2 (evals/restore.py): delete the item whose deletion lowers val(t) most, restore the top-K nodes;
    with and without the deleted item's own edges; random = mean recovery of N_RANDOM draws with the same counts."""
    with torch.no_grad():
        p = pick_deletion(tr, x, t, LAST)
        s0, sd = float(val(tr.scores(x), t)[0]), float(val(tr.scores(cut(x, p)), t)[0])
        vis, act = rank.eligible(tr, x)
    keep, own = tr.topk(ours, K), own_edges(tr, p)
    R = {"deleted": int(x[0, p[0]]), "pos_from_end": tr.L - 1 - int(p[0]), "intact": s0, "deleted_score": sd,
         "n_edges": int(keep[0, :tr.nE].sum()), "n_own": int((keep & own)[0].sum()),
         "whole": float(restore(tr, x, p, keep, t)[0]), "no_own": float(restore(tr, x, p, keep & ~own, t)[0])}
    share = lambda v: 1 - abs(s0 - v) / abs(s0 - sd)
    rep = lambda v: v.expand(N_RANDOM, *v.shape[1:])
    xs, ps, ts, w, own_, vis, act = rep(x), p.expand(N_RANDOM), t.expand(N_RANDOM), rep(keep), rep(own), rep(vis), rep(act)
    for nm, m in (("random", rank.draw(w, vis, act, gen, tr.nE)),
                  ("random_no_own", rank.draw(w & ~own_, vis & ~own_[:, :tr.nE], act, gen, tr.nE))):
        R[nm] = float(np.mean([share(float(v)) for v in restore(tr, xs, ps, m, ts)]))
    R["share"] = {k: share(R[k]) for k in ("whole", "no_own")} | {k: R[k] for k in ("random", "random_no_own")}
    return R


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", choices=list(data.DATASETS))
    ap.add_argument("--user", type=int, help="held index (default: the Terminator user on ml1m, else 0)")
    ap.add_argument("--title", help="title substring: the first held user whose top-1 matches")
    ap.add_argument("--seed", type=int, default=0, help="model seed")
    ap.add_argument("--dict-seed", type=int, default=0)
    ap.add_argument("--dict", default="tc", choices=[k for k in KINDS if k != "random"])
    ap.add_argument("--k", type=int, default=16)
    args = ap.parse_args()

    D = data.load(args.data)
    net = load_model(D, args.seed)
    fit_x = data.xy(D, D.fit, 2)[0]
    u = find(D, net, args.title) if args.title else args.user if args.user is not None else DEFAULT_USER.get(args.data, 0)
    x = data.xy(D, [D.held[u]])[0]
    io = mlp_io(net, fit_x)
    tr = Tracer(net, build(args.dict, net, io, args.dict_seed), fit_x, io)
    T = lambda i: D.titles[int(i)] or f"item {int(i)}"
    nm = names(args, tr.nE)
    lab = lambda j: tr.describe(j, x[0], D.titles) + (f" ({nm[j]})" if j in nm else "")

    with torch.no_grad():
        s0 = net.score(run(net, x))
    t = mask_seen(s0, x).argmax(1)
    ours = rank.ig(tr, x)
    keep = tr.topk(ours, args.k)
    full, circ = top3(s0, x), top3(tr.run_kept(x, keep), x)
    top = ours[0].argsort(descending=True)[:args.k].tolist()
    feats = [j for j in top if j >= tr.nE]
    S0, Z0 = off(tr, x, t)
    MN = torch.cat(tr.MN)
    nodes, arrows = [], []
    for j in top:
        s1, z1 = off(tr, x, t, j)
        dz = {f: float(Z0[f - tr.nE] - z1[f - tr.nE]) for f in feats}
        nodes.append({"node": j, "label": lab(j), "ig": float(ours[0, j]), "drop": S0 - s1,
                      "dz": {lab(f): v for f, v in dz.items()}})
        z0 = lambda f: float(Z0[f - tr.nE])
        arrows += [(lab(j), lab(f)) for f, v in dz.items() if z0(f) != 0 and abs(v) >= ARROW * abs(z0(f))]
    R = {"args": vars(args), "held_index": u, "user": D.held[u], "last12": [T(i) for i in x[0, -12:] if i], "target": T(t),
         "full_top3": [(T(i), v) for i, v in full], "circuit_top3": [(T(i), v) for i, v in circ], "nodes": nodes,
         "feats": {lab(f): {"act": float(Z0[f - tr.nE]), "mean": float(MN[f - tr.nE])} for f in feats}, "arrows": arrows,
         "E2": None}
    if int((x > 0).sum()) >= LAST:    # as E2: users with >= LAST items
        R["E2"] = e2(tr, x, t, ours, args.k, torch.Generator(device=dev).manual_seed(0))

    print(f"\n{args.data} held user {u} (user {D.held[u]}), {args.dict}, K = {args.k}\nlast 12 items:")
    print("".join(f"  {i + 1:2d}. {h}\n" for i, h in enumerate(R["last12"])), end="")
    print(f"top 3 (score - mean score)\n  {'full model':48s} circuit K={args.k}")
    for (f, v), (c, w) in zip(R["full_top3"], R["circuit_top3"]):
        print(f"  {f[:40]:40s} {v:6.2f}  {c[:40]:40s} {w:6.2f}")
    print(f"top {args.k} nodes: IG, score drop when the node alone goes to its mean")
    for n in nodes:
        print(f"  {n['label'][:70]:70s} {n['ig']:6.3f} {n['drop']:+7.3f}")
    print("features: value / mean")
    print("".join(f"  {k:40s} {v['act']:.3f} / {v['mean']:.3f}\n" for k, v in R["feats"].items()), end="")
    print(f"arrows (active feature changes >= {ARROW:.0%} when the source goes to its mean):")
    print("".join(f"  {s} -> {d}\n" for s, d in arrows) or "  none\n", end="")
    E = R["E2"] or {"share": {}}
    print(f"E2: skipped, fewer than {LAST} items" if not R["E2"] else
          f"E2: delete {T(E['deleted'])} ({E['pos_from_end']} from the end): {E['intact']:.2f} -> {E['deleted_score']:.2f}; "
          f"top {args.k} back ({E['n_edges']} edges, {E['n_own']} own): {E['whole']:.2f}")
    for k, v in E["share"].items():
        print(f"  recovery {k:14s} {v:6.1%}")
    out = OUT / f"trace_{args.data}_u{u}_k{args.k}.json"
    OUT.mkdir(exist_ok=True)
    json.dump(R, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
