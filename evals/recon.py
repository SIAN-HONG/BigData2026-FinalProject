"""E1 ranking reconstruction: keep the top-K nodes of a user's circuit (others at their mean) and compare the
recommendations with the full model. python -m evals.recon ml1m [--dict tc,sae] [--rank ig,grad] [--target rank1] [--abl mean] [--k 16,32]
--abl sets both how non-kept nodes are ablated and where IG starts (mean, zero, or a resampled fit user).
Default = the main table: every dictionary ranked by ig, and every ranking on tc (config.OURS)."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from recircuit import data, rank
from recircuit.circuit import Tracer, val
from recircuit.config import BATCH, K_LIST, N_USERS, OURS
from recircuit.dicts import KINDS, build, mlp_io
from recircuit.metrics import bootstrap_ci
from recircuit.model import dev, load_model, mask_seen, run

DICTS = [k for k in KINDS if k != "random"]       # random directions are an E3 control only
RANKS = list(rank.NAMES)                          # all but ig on tc only
METRICS = ("top10", "rank1", "kl", "share")
CI_K = (16, 32)                                   # K values with a paired bootstrap CI of ours - row
key = "_".join                                    # row (dictionary, ranking) -> json key "tc_ig"


@torch.no_grad()
def measure(s0, s, x):
    """Per user: |val gap| of the full model's top-1, top-1 kept, top-10 overlap, KL(full || circuit)."""
    o = []
    for a0, a1, b in zip(s0.split(BATCH), s.split(BATCH), x.split(BATCH)):
        m0, m1 = mask_seen(a0, b), mask_seen(a1, b)
        t = m0.argmax(1)
        lp0, lp1 = m0.log_softmax(1), m1.log_softmax(1)
        top10 = (m0.topk(10, 1).indices[:, :, None] == m1.topk(10, 1).indices[:, None]).any(2).float().mean(1)
        kl = torch.where(m0 > -1e8, lp0.exp() * (lp0 - lp1), 0.).sum(1)
        o.append(torch.stack([(val(a0, t) - val(a1, t)).abs(), (m1.argmax(1) == t).float(), top10, kl], 1))
    return dict(zip(("gap", "rank1", "top10", "kl"), torch.cat(o).cpu().numpy().T.astype(np.float64)))


def stat(v, ref):
    return {"top10": v["top10"].mean(), "rank1": v["rank1"].mean(), "kl": v["kl"].mean(),
            "share": 1 - v["gap"].mean() / ref["gap"].mean()}


def diff(a, ra, b, rb, m):
    """ours - row with a paired bootstrap 95% CI."""
    if m == "share":
        return bootstrap_ci(np.stack([a["gap"], ra["gap"], b["gap"], rb["gap"]], 1), lambda q: q[2] / q[3] - q[0] / q[1])
    return bootstrap_ci(np.stack([a[m], b[m]], 1), lambda q: q[0] - q[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", choices=list(data.DATASETS))
    ap.add_argument("--seed", type=int, default=0, help="model seed")
    ap.add_argument("--dict-seed", type=int, default=0)
    ap.add_argument("--dict", default=",".join(DICTS))
    ap.add_argument("--rank", default=",".join(RANKS))
    ap.add_argument("--target", default="rank1", choices=["rank1", "top10", "kl"], help="IG objective")
    ap.add_argument("--abl", default="mean", choices=["mean", "zero", "resample"], help="ablation of non-kept nodes = IG baseline")
    ap.add_argument("--k", default=",".join(map(str, K_LIST)))
    args = ap.parse_args()
    dicts, ranks, ks = args.dict.split(","), args.rank.split(","), [int(k) for k in args.k.split(",")]
    if bad := [d for d in dicts if d not in DICTS] + [r for r in ranks if r not in RANKS]:
        ap.error(f"unknown {bad}; dictionaries {DICTS}, rankings {RANKS}")
    run_ = lambda kind: [r for r in ranks if kind == OURS[0] or r == OURS[1]]      # rankings other than ig: on tc only
    explicit = (args.dict, args.rank) != (ap.get_default("dict"), ap.get_default("rank"))     # the default table needs no note
    if explicit and (skip := {d: [r for r in ranks if r not in run_(d)] for d in dicts if len(run_(d)) < len(ranks)}):
        print(f"skipped (rankings other than {OURS[1]} run on {OURS[0]} only):",
              "; ".join(f"{d} {','.join(r)}" for d, r in skip.items()))
    t0 = time.time()

    D = data.load(args.data)
    net = load_model(D, args.seed)
    fit_x = data.xy(D, D.fit, 2)[0]
    U = np.random.default_rng(0).permutation(len(D.held))[:N_USERS]
    X = data.xy(D, [D.held[i] for i in U])[0]
    with torch.no_grad():
        s0 = torch.cat([net.score(run(net, b)) for b in X.split(BATCH)])
    io = mlp_io(net, fit_x)

    per, refs, alls = {}, {}, {}
    for kind in dicts:
        tr = Tracer(net, build(kind, net, io, args.dict_seed), fit_x, io)
        keep0 = torch.zeros(len(X), tr.n_nodes, dtype=torch.bool, device=dev)
        kept = lambda keep: tr.run_kept(X, keep, abl=args.abl)
        refs[kind], alls[kind] = measure(s0, kept(keep0), X), measure(s0, kept(~keep0), X)
        ours = rank.ig(tr, X, args.target, args.abl)
        for r in run_(kind):
            s = rank.scores(r, tr, X, args.target, ours)
            if r == "random":
                gen, ok = torch.Generator(device=dev).manual_seed(0), rank.eligible(tr, X)
                keeps = [rank.draw(tr.topk(s, K), *ok, gen, tr.nE) for K in ks]
            else:
                keeps = [tr.topk(s, K) for K in ks]
            for K, keep in zip(ks, keeps):
                per[(kind, r), K] = measure(s0, kept(keep), X)
        print(f"{kind} done, {time.time() - t0:.0f}s", flush=True)
        del tr

    rows = sorted({n for n, _ in per}, key=lambda n: (n != OURS, key(n)))
    R = {"args": vars(args), "n_users": len(X), "K": ks,
         "rows": {key(n): {m: [float(stat(per[n, K], refs[n[0]])[m]) for K in ks] for m in METRICS} for n in rows},
         "none": {d: {m: float(refs[d][m].mean()) for m in ("top10", "rank1", "kl")} for d in dicts},
         "all": {d: {m: float(v) for m, v in stat(alls[d], refs[d]).items()} for d in dicts}}
    if OURS in rows:
        R[f"diff_{key(OURS)}_minus"] = {f"{key(n)}|{K}": {m: diff(per[OURS, K], refs[OURS[0]], per[n, K], refs[n[0]], m)
                                                         for m in METRICS}
                                        for K in CI_K if K in ks for n in rows if n != OURS}

    print(f"\nE1 {args.data}: {len(X)} held users, target {args.target}; top-10 overlap / rank-1 kept / KL / score share")
    for d in dicts:
        none = " ".join(f"{R['none'][d][m]:.3f}" for m in ("top10", "rank1", "kl"))
        print(f"  {d:8s} nothing kept {none}   everything kept", " ".join(f"{R['all'][d][m]:.3f}" for m in METRICS))
    for i, K in enumerate(ks):
        print(f"K = {K}")
        for n in map(key, rows):
            dd = R.get(f"diff_{key(OURS)}_minus", {}).get(f"{n}|{K}")
            ci = f"   ours - row top10 {dd['top10'][0]:+.3f} [{dd['top10'][1]:+.3f}, {dd['top10'][2]:+.3f}]" if dd else ""
            print(f"  {n:20s}", " ".join(f"{R['rows'][n][m][i]:.3f}" for m in METRICS) + ci)
    out = Path(__file__).resolve().parent.parent / "out" / f"recon_{args.data}_s{args.seed}_d{args.dict_seed}_{args.target}{'' if args.abl == 'mean' else '_' + args.abl}.json"
    out.parent.mkdir(exist_ok=True)
    json.dump(R, open(out, "w"), indent=1)
    print(f"-> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
