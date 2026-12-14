"""E-concept: do dictionary units match real genres / categories? (no LLM)
Per held user, last position; label = genres of the model's top-1 item. M1 recovery: per label, pick the best unit on
half A, report its AUC (max(AUC, 1-AUC)) on half B; probe = logistic regression A -> B (upper bound).
M2 purity (mean over units of the best label AUC) is also written but biased toward dense units; use M1.
python -m evals.concept ml1m [--seed 0] [--d 64] [--dict-size 512 --dict-k 16] [--label coarse|fine] [--kinds tc,sae]"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from recircuit import config, data
from recircuit.dicts import KINDS, build, mlp_io
from recircuit.model import load_model, mask_seen, mlp, run

N_USERS = 3000          # held users (same as config.N_USERS)
MIN_POS = 50            # a label needs >= 50 positives and >= 50 negatives
MIN_ACTIVE = .01        # sparse dictionaries: units active for >= 1% of users


def auc(Z, Y):
    """AUC of every unit (columns of Z) for every label (columns of Y), ties averaged; max(AUC, 1 - AUC)."""
    R = np.apply_along_axis(rankdata, 0, Z)
    n1 = Y.sum(0)
    n0 = len(Y) - n1
    a = (R.T @ Y - n1 * (n1 + 1) / 2) / (n1 * n0)
    return np.maximum(a, 1 - a)


def labels(D, name, fine):
    """Label set per item. ml1m: genres (fine: genre x decade); Amazon: category (fine: 4th level, else 3rd)."""
    if name == "ml1m":
        def lab(t):
            m, y = re.search(r"\[(.*)\]$", t), re.search(r"\((\d{4})\) \[", t)
            gs = set(m.group(1).split("/")) if m else set()
            return {f"{g} {y.group(1)[:3]}0s" for g in gs} if fine and y else gs
        return [lab(t) for t in D.texts]
    if fine:
        cats = json.load(open(f"data/{name}/items.json"))["cats"]
        return [{c[3] if len(c) > 3 else (c[2] if len(c) > 2 else "")} for c in cats]
    return [{c} for c in D.cats]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", choices=list(data.DATASETS))
    ap.add_argument("--seed", type=int, default=0, help="model seed")
    ap.add_argument("--d", type=int, default=config.MODEL["d"], help="model width")
    ap.add_argument("--dict-size", type=int, default=config.DICT["size"])
    ap.add_argument("--dict-k", type=int, default=config.DICT["topk"])
    ap.add_argument("--label", default="coarse", choices=["coarse", "fine"])
    ap.add_argument("--kinds", default=",".join(KINDS))
    args = ap.parse_args()
    kinds = args.kinds.split(",")
    if bad := [k for k in kinds if k not in KINDS]:
        ap.error(f"unknown {bad}; dictionaries {KINDS}")

    D = data.load(args.data)
    net = load_model(D, args.seed, args.d)
    default = (args.dict_size, args.dict_k) == (config.DICT["size"], config.DICT["topk"])
    if not default:
        config.DICT = {**config.DICT, "size": args.dict_size, "topk": args.dict_k}
        net.tag += f"_n{args.dict_size}k{args.dict_k}"          # separate dictionary cache for this shape
    io = mlp_io(net, data.xy(D, D.fit, 2)[0])
    U = np.random.default_rng(0).permutation(len(D.held))[:N_USERS]
    x = data.xy(D, [D.held[i] for i in U])[0]

    layers = list(net.tf.layers)
    cap = [None] * len(layers)
    def grab(k):
        def f(h):
            cap[k] = h[:, -1].clone()
            return mlp(layers[k], h)
        return f
    with torch.no_grad():
        top1 = mask_seen(net.score(run(net, x, ff=[grab(k) for k in range(len(layers))])), x).argmax(1).cpu().numpy()

    gen = labels(D, args.data, args.label == "fine")
    G = sorted({g for i in top1 for g in gen[i] if g})
    Y = np.array([[g in gen[i] for g in G] for i in top1])
    keep = (Y.sum(0) >= MIN_POS) & (Y.sum(0) <= len(Y) - MIN_POS)
    G, Y = [g for g, k in zip(G, keep) if k], Y[:, keep]
    A = np.arange(len(Y)) < len(Y) // 2

    R = {"args": vars(args), "labels": len(G), "pos_min": int(Y.sum(0).min())}
    for kind in kinds:
        dic = build(kind, net, io, 0)
        with torch.no_grad():
            Z = np.concatenate([d.enc(c).cpu().numpy() for d, c in zip(dic, cap)], 1)
        act = (Z != 0).mean(0) >= MIN_ACTIVE if dic[0].sparse else np.ones(Z.shape[1], bool)
        Z = Z[:, act]
        aA, aB = auc(Z[A], Y[A]), auc(Z[~A], Y[~A])
        R[kind] = {"units": int(act.sum()), "M1_recovery": round(float(aB[aA.argmax(0), np.arange(len(G))].mean()) * 100, 1),
                   "M2_purity": round(float(auc(Z, Y).max(1).mean()) * 100, 1)}
        print(f"{kind:8s} units {R[kind]['units']:4d}  M1 {R[kind]['M1_recovery']:.1f}  M2 {R[kind]['M2_purity']:.1f}", flush=True)

    H = torch.cat(cap, 1).cpu().numpy()
    def probe(j):
        p = LogisticRegression(max_iter=2000).fit(H[A], Y[A, j]).decision_function(H[~A])
        y = Y[~A, j]
        a = (rankdata(p)[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
        return max(a, 1 - a)
    R["probe_M1"] = round(float(np.mean([probe(j) for j in range(len(G))])) * 100, 1)
    print(f"probe    M1 {R['probe_M1']:.1f}   ({len(G)} labels)")

    d = net.item.weight.shape[1]
    tag = f"{args.data}_s{args.seed}{'' if d == config.MODEL['d'] else f'_d{d}'}{'' if default else f'_n{args.dict_size}k{args.dict_k}'}"
    out = Path(__file__).resolve().parent.parent / "out" / f"concept_{tag}{'_fine' if args.label == 'fine' else ''}.json"
    out.parent.mkdir(exist_ok=True)
    json.dump(R, open(out, "w"), indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
