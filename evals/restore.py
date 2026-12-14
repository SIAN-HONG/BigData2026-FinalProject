"""E2 score recovery: delete one of a user's last 12 items (default: the one whose deletion lowers the score of the
model's top-1 item most), then run the deleted history with the top-K nodes of the INTACT history's circuit put back to
their intact values. Recovery = 1 - mean|val intact - val restored| / mean|val intact - val deleted|.
Every row is reported with and without the deleted item's own edges (its attention paths into the last position).
python -m evals.restore ml1m [--dict tc,sae] [--rank ig,grad] [--delete max|random] [--target rank1] [--base mean] [--k 16,32]
Default: every dictionary with ig (whole circuit, random, features only, edges only), and the other rankings on tc."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from recircuit import data, rank
from recircuit.circuit import Tracer, cut, own_edges, pick_deletion, restore, val
from recircuit.config import BATCH, LAST, N_USERS, OURS
from recircuit.dicts import KINDS, build, mlp_io
from recircuit.metrics import bootstrap_ci
from recircuit.model import dev, load_model, mask_seen

DICTS = [k for k in KINDS if k != "random"]                      # random directions are an E3 control only
PER_DICT = ["ig", "random", "features_only", "edges_only"]       # rows for every dictionary; the rest on tc only
RANKS = PER_DICT + [r for r in rank.NAMES if r not in PER_DICT]
NOTHING_TOL = 2e-2    # nothing restored must equal the deleted run up to this
CI_K = (16, 32)       # K values with a paired bootstrap CI of ours - row
key = "_".join        # row (dictionary, ranking) -> json key "tc_ig"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", choices=list(data.DATASETS))
    ap.add_argument("--seed", type=int, default=0, help="model seed")
    ap.add_argument("--dict-seed", type=int, default=0)
    ap.add_argument("--dict", default=",".join(DICTS))
    ap.add_argument("--rank", default=",".join(RANKS))
    ap.add_argument("--delete", default="max", choices=["max", "random"], help=f"which of the last {LAST} items to delete")
    ap.add_argument("--target", default="rank1", choices=["rank1", "top10", "kl"], help="IG objective")
    ap.add_argument("--base", default="mean", choices=["mean", "zero", "resample"], help="IG baseline (ig, random, *_only rows)")
    ap.add_argument("--k", default="16,32")
    args = ap.parse_args()
    dicts, ranks, ks = args.dict.split(","), args.rank.split(","), [int(k) for k in args.k.split(",")]
    if bad := [d for d in dicts if d not in DICTS] + [r for r in ranks if r not in RANKS]:
        ap.error(f"unknown {bad}; dictionaries {DICTS}, rankings {RANKS}")
    run_ = lambda kind: [r for r in ranks if kind == OURS[0] or r in PER_DICT]
    explicit = (args.dict, args.rank) != (ap.get_default("dict"), ap.get_default("rank"))     # the default table needs no note
    if explicit and (skip := {d: [r for r in ranks if r not in run_(d)] for d in dicts if len(run_(d)) < len(ranks)}):
        print(f"skipped (rankings other than {','.join(PER_DICT)} run on {OURS[0]} only):",
              "; ".join(f"{d} {','.join(r)}" for d, r in skip.items()))
    t0 = time.time()

    D = data.load(args.data)
    net = load_model(D, args.seed)
    fit_x, Hx = data.xy(D, D.fit, 2)[0], data.xy(D, D.held)[0]
    U = np.random.default_rng(0).permutation(np.flatnonzero(((Hx > 0).sum(1) >= LAST).cpu().numpy()))[:N_USERS]
    X = Hx[torch.tensor(U, device=dev)]
    io = mlp_io(net, fit_x)
    split = lambda *ts: zip(*(q.split(BATCH) for q in ts))

    err, rows, info, p = {}, {}, {}, None
    for kind in dicts:
        tr = Tracer(net, build(kind, net, io, args.dict_seed), fit_x, io)
        if p is None:     # deletion and reference scores do not depend on the dictionary
            with torch.no_grad():
                t = torch.cat([mask_seen(tr.scores(b), b).argmax(1) for b in X.split(BATCH)])
                s0 = torch.cat([val(tr.scores(b), tb) for b, tb in split(X, t)])
                p = pick_deletion(tr, X, t, LAST, args.delete, torch.Generator(device=dev).manual_seed(0))
                sd = torch.cat([val(tr.scores(cut(b, pb)), tb) for b, pb, tb in split(X, p, t)])
            ref = (s0 - sd).abs()
        gap = lambda keep: (s0 - restore(tr, X, p, keep, t)).abs()
        none = torch.zeros(len(X), tr.n_nodes, dtype=torch.bool, device=dev)
        nothing = float((restore(tr, X, p, none, t) - sd).abs().max())
        assert nothing < NOTHING_TOL, f"{kind}: nothing restored differs from the deleted run by {nothing}"
        own = own_edges(tr, p)
        vis, act = rank.eligible(tr, X)
        gen = torch.Generator(device=dev).manual_seed(0)
        ours = rank.ig(tr, X, args.target, args.base)
        for r in run_(kind):
            s = rank.scores(r, tr, X, args.target, ours)
            for K in ks:
                w = tr.topk(s, K)
                if r == "random":
                    rows[(kind, r), K] = (gap(rank.draw(w, vis, act, gen, tr.nE)),
                                          gap(rank.draw(w & ~own, vis & ~own[:, :tr.nE], act, gen, tr.nE)))
                else:
                    rows[(kind, r), K] = gap(w), gap(w & ~own)
                if r == "ig":
                    info[(kind, r), K] = dict(n_edges=float(w[:, :tr.nE].sum(1).float().mean()),
                                              own_edges=float((w & own).sum(1).float().mean()))
        err[kind] = nothing
        print(f"{kind} done (nothing restored vs deleted run: max diff {nothing:.1e}), {time.time() - t0:.0f}s", flush=True)
        del tr

    npy = lambda v: v.cpu().double().numpy()
    names = list(dict.fromkeys(n for n, _ in rows))       # tc_ig first (dictionary order, then ranking order)
    cols = ("with_own", "without_own")
    rec = lambda e: bootstrap_ci(np.stack([npy(ref), npy(e)], 1), lambda m: 1 - m[1] / m[0])
    minus = lambda eo, e: bootstrap_ci(np.stack([npy(ref), npy(eo), npy(e)], 1), lambda m: (m[2] - m[1]) / m[0])
    R = {"args": vars(args), "n_users": len(X), "K": ks, "drop": float((s0 - sd).mean()), "nothing_max_diff": err,
         "rows": {key(n): {c: [rec(rows[n, K][j]) for K in ks] for j, c in enumerate(cols)} for n in names},
         "ig_nodes": {f"{key(n)}|{K}": v for (n, K), v in info.items()}}
    if OURS in names:
        R[f"diff_{key(OURS)}_minus"] = {f"{key(n)}|{K}": {c: minus(rows[OURS, K][j], rows[n, K][j]) for j, c in enumerate(cols)}
                                        for K in CI_K if K in ks for n in names if n != OURS}

    print(f"\nE2 {args.data}: {len(X)} held users with >= {LAST} items, delete {args.delete}, IG target {args.target}; "
          f"deletion lowers val(top-1) by {R['drop']:.3f} on average")
    print(f"recovery with own edges [95% CI] / without own edges [95% CI]; ours ({key(OURS)}) - row, with / without")
    f3 = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    for i, K in enumerate(ks):
        print(f"K = {K}" + "".join(f"   {key(n)}: {v['n_edges']:.1f} edges, {v['own_edges']:.2f} own"
                                   for (n, k), v in info.items() if k == K and n == OURS))
        for n in map(key, names):
            dd = R.get(f"diff_{key(OURS)}_minus", {}).get(f"{n}|{K}")
            ci = "   " + "  ".join(f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for v in dd.values()) if dd else ""
            print(f"  {n:22s} {f3(R['rows'][n]['with_own'][i])}  {f3(R['rows'][n]['without_own'][i])}{ci}")
    tag = ("" if args.delete == "max" else "_random") + ("" if args.base == "mean" else f"_{args.base}")
    out = Path(__file__).resolve().parent.parent / "out" / f"restore_{args.data}_s{args.seed}_d{args.dict_seed}_{args.target}{tag}.json"
    out.parent.mkdir(exist_ok=True)
    json.dump(R, open(out, "w"), indent=1)
    print(f"-> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
