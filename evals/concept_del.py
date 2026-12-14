"""Concept level: are the explanation's concepts the ones the recommendation rests on, and do they look like it?
Concepts = dictionary units at the last position (the concept layer of recircuit/explain.py). Per held user, t = top-1.
A. DEL@K: the top-K units of a ranking go to their mean over fit users in the real model (MLP output + decoder change, so
   the dictionary's reconstruction error stays and deleting nothing is the model exactly); does t lose top-1?
B. type match: each unit is labelled on half A of the users (genre / category of the model's top-1 with the highest lift
   among the 5% of users where the unit is largest, as in trace.py); on half B, is the recommended item of that genre?
Rankings: ours = signed IG on active tc features (= explain.py), tc_act = largest active tc features, tc_random = random
active tc features, neurons_ig = signed IG on MLP neurons, neurons_random. python -m evals.concept_del ml1m [--seed 0]"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from evals.concept import labels
from recircuit import data
from recircuit.circuit import Tracer, val
from recircuit.config import BATCH, N_USERS
from recircuit.dicts import build, mlp_io
from recircuit.metrics import bootstrap_ci
from recircuit.model import dev, load_model, mask_seen, mlp, run

KS = (1, 3, 5, 10)
TOP = .05            # labelling: the 5% of half-A users where a unit is largest
OUT = Path(__file__).resolve().parent.parent / "out"


def rankings(tr, x, kind, gen):
    """name -> users x units scores (higher = first). Sparse dictionaries: inactive units never ranked first."""
    ig = tr.attribute(x, "rank1", signed=True)[:, tr.nE:].detach()
    z = torch.cat(tr.capture(x).z, 1)
    rnd = torch.rand(z.shape, generator=gen).to(dev)
    if not tr.dic[0].sparse:
        return {f"{kind}_ig": ig, f"{kind}_random": rnd}, z
    off = z <= 0
    m = lambda s: s.masked_fill(off, -float("inf"))
    return {"ours": m(ig), f"{kind}_act": m(z.clone()), f"{kind}_random": m(rnd)}, z


def delete(tr, x, off):
    """Item scores of the real model with the units in off (users x nl*n0, bool) at their fit-user mean."""
    out = []
    for i in range(0, len(x), BATCH):
        b, ob = x[i:i + BATCH], off[i:i + BATCH]

        def ff(k, v):
            h = mlp(tr.layers[k], v)
            d = tr.dic[k]
            z = d.enc(v[:, -1])
            return torch.cat([h[:, :-1], (h[:, -1] + d.dec(torch.where(tr.feats(ob, k), tr.MN[k], z)) - d.dec(z))[:, None]], 1)
        out.append(tr.scores(b, None, ff))
    return torch.cat(out)


def unit_labels(Z, Y, rows):
    """Per unit: label index with the highest lift among the TOP share of `rows` where it is largest (label on >= 5% of
    them and >= 2% of all rows), or -1 (unit never active there / no label passes)."""
    Z, Y = Z[rows], Y[rows]
    n = max(1, int(len(rows) * TOP))
    top = np.argsort(-Z, 0)[:n]                                          # n x units
    there = Y[top].mean(0)                                               # units x labels
    base = Y.mean(0)
    lift = np.where((there >= .05) & (base[None] >= .02), there / np.maximum(base[None], 1e-9), 0)
    lab = lift.argmax(1)
    dead = (np.take_along_axis(Z, top, 0) <= 0).all(0) & (Z.min() >= 0)  # sparse unit never active in half A
    return np.where((lift.max(1) > 0) & ~dead, lab, -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", choices=list(data.DATASETS))
    ap.add_argument("--seed", type=int, default=0, help="model seed (also seeds random)")
    ap.add_argument("--n-users", type=int, default=N_USERS)
    args = ap.parse_args()
    t0 = time.time()

    D = data.load(args.data)
    net = load_model(D, args.seed)
    fit_x = data.xy(D, D.fit, 2)[0]
    io = mlp_io(net, fit_x)
    U = np.random.default_rng(0).permutation(len(D.held))[:args.n_users]
    x = data.xy(D, [D.held[i] for i in U])[0]
    with torch.no_grad():
        s0 = mask_seen(net.score(run(net, x)), x)
    t = s0.argmax(1)
    lab = labels(D, args.data, False)
    G = sorted({g for i in t.tolist() for g in lab[i]})
    Y = np.array([[g in lab[i] for g in G] for i in t.tolist()], float)       # users x labels (of the top-1)
    half = np.arange(len(U)) < len(U) // 2                                    # A = labelling, B = testing

    M, gen = {}, torch.Generator().manual_seed(args.seed)
    for kind in ("tc", "neurons"):
        tr = Tracer(net, build(kind, net, io, 0), fit_x, io)
        R, z = rankings(tr, x, kind, gen)
        ul = unit_labels(z.cpu().numpy(), Y, np.flatnonzero(half))
        with torch.no_grad():
            full = mask_seen(delete(tr, x, torch.zeros(len(x), tr.nl * tr.n0, dtype=torch.bool, device=dev)), x)
        assert (full - s0).abs().max() < 1e-3, "deleting nothing must be the model"
        for name, sc in R.items():
            order = sc.topk(max(KS), 1).indices
            for K in KS:
                off = torch.zeros(len(x), tr.nl * tr.n0, dtype=torch.bool, device=dev).scatter_(1, order[:, :K], True)
                with torch.no_grad():
                    s = mask_seen(delete(tr, x, off), x)
                M[name, f"del_flip@{K}"] = (s.argmax(1) != t).float().cpu().numpy()
                M[name, f"del_drop@{K}"] = (val(full, t) - val(s, t)).cpu().numpy()
                M[name, f"del_rank@{K}"] = (1 + (s > s.gather(1, t[:, None])).sum(1)).float().cpu().numpy()
            for k in (1, 3):                                                  # type match on half B
                L = ul[order[:, :k].cpu().numpy()]                            # users x k label ids (-1 = none)
                hit = np.array([any(l >= 0 and Y[u, l] for l in L[u]) for u in range(len(U))], float)
                M[name, f"match@{k}"] = hit[~half]
            M[name, "labelled"] = (ul >= 0).mean() * np.ones(1)
        print(f"{kind} done, {time.time() - t0:.0f}s", flush=True)

    maj = Y[half].mean(0).argmax()                                            # reference: always the most common label
    M["majority_label", "match@1"] = M["majority_label", "match@3"] = Y[~half, maj]
    names = list(dict.fromkeys(n for n, _ in M))
    metrics = list(dict.fromkeys(k for _, k in M))
    R = {"args": vars(args), "n_users": len(U), "labels": G,
         "rows": {n: {k: bootstrap_ci(M[n, k]) for k in metrics if (n, k) in M} for n in names},
         "diff_ours_minus": {n: {k: bootstrap_ci(M["ours", k] - M[n, k]) for k in metrics if (n, k) in M and k != "labelled"}
                             for n in names if n != "ours"}}
    out = OUT / f"concept_del_{args.data}_s{args.seed}.json"
    json.dump(R, open(out, "w"), indent=1)
    for k in ("del_flip@1", "del_flip@5", "del_drop@5", "match@1", "match@3"):
        print(f"{k:12s}" + "".join(f"{n:>16s} {(1 if 'drop' in k else 100) * R['rows'][n][k][0]:6.2f}"
                                   for n in names if k in R["rows"][n]))
    print(f"-> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
