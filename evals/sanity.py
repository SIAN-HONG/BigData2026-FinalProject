"""Model-randomization sanity check (Adebayo 2018; Heap 2025): do concept AUC and E2 recovery separate a trained SASRec
from an untrained one of the same architecture? The untrained net gets its own dictionaries (cache tag ..._untrained_s<seed>).
python -m evals.sanity ml1m [--seed 0]   -> out/sanity_<data>_s<seed>.json"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from evals import concept, restore
from recircuit import config, data
from recircuit.dicts import build, mlp_io
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from recircuit.model import SASRec, dev, load_model, mask_seen, mlp, run

OUT = Path(__file__).resolve().parent.parent / "out"
KINDS = ["tc", "neurons", "random"]


def untrained(D, seed):
    torch.manual_seed(seed)
    net = SASRec(D.n, D.L).to(dev)
    net.tag = f"{D.name}_untrained_s{seed}"
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval()


def capture(net, D):
    """Held users x (last-position MLP inputs per layer), top-1 item, history, dictionary-fit io."""
    io_ = mlp_io(net, data.xy(D, D.fit, 2)[0])
    U = np.random.default_rng(0).permutation(len(D.held))[:concept.N_USERS]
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
    return io_, cap, top1, x.cpu().numpy()


def make_labels(items, gen):
    G = sorted({g for i in items for g in gen[i] if g})
    Y = np.array([[g in gen[i] for g in G] for i in items])
    keep = (Y.sum(0) >= concept.MIN_POS) & (Y.sum(0) <= len(Y) - concept.MIN_POS)
    return [g for g, k in zip(G, keep) if k], Y[:, keep]


def m1(net, io_, cap, Y, tag):
    """M1 recovery (%) of tc / neurons / random units and the linear probe, same recipe as concept.main."""
    R = {}
    if Y.shape[1] == 0:
        return {k: None for k in KINDS + ["probe"]}
    A = np.arange(len(Y)) < len(Y) // 2
    for kind in KINDS:
        dic = build(kind, net, io_, 0)
        with torch.no_grad():
            Z = np.concatenate([d.enc(c).cpu().numpy() for d, c in zip(dic, cap)], 1)
        act = (Z != 0).mean(0) >= concept.MIN_ACTIVE if dic[0].sparse else np.ones(Z.shape[1], bool)
        Z = Z[:, act]
        aA, aB = concept.auc(Z[A], Y[A]), concept.auc(Z[~A], Y[~A])
        R[kind] = round(float(aB[aA.argmax(0), np.arange(Y.shape[1])].mean()) * 100, 1)
    H = torch.cat(cap, 1).cpu().numpy()
    def probe(j):
        p = LogisticRegression(max_iter=2000).fit(H[A], Y[A, j]).decision_function(H[~A])
        y = Y[~A, j]
        a = (rankdata(p)[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
        return max(a, 1 - a)
    R["probe"] = round(float(np.mean([probe(j) for j in range(Y.shape[1])])) * 100, 1)
    print(tag, R, flush=True)
    return R


def concept_all(D, name, seed, net_u):
    """Labels fixed by the TRAINED model's top-1 (and by the last history item); units from trained and untrained net."""
    gen = concept.labels(D, name, False)
    net_t = load_model(D, seed)
    cT, cU = capture(net_t, D), capture(net_u, D)
    assert (cT[3] == cU[3]).all()
    G1, Y1 = make_labels(cT[2], gen)
    G2, Y2 = make_labels(cU[3][:, -1], gen)
    R = {"labels_trained_top1": len(G1), "labels_last_item": len(G2),
         "untrained_top1_distinct": int(len(set(cU[2]))), "trained_top1_distinct": int(len(set(cT[2])))}
    for lab, Y in (("label_trained_top1", Y1), ("label_last_item", Y2)):
        R[lab] = {w: m1(n, c[0], c[1], Y, f"{lab} {w}") for w, n, c in (("trained", net_t, cT), ("untrained", net_u, cU))}
    return R


def e2(net, name, seed):
    """restore.main on the untrained net (load_model and the output file are swapped out; the trained json is untouched)."""
    cap = {}
    restore.load_model = lambda *a, **k: net
    restore.open = lambda *a, **k: io.StringIO()
    restore.json = type("J", (), {"dump": staticmethod(lambda R, f, **k: cap.update(R))})
    argv = sys.argv
    sys.argv = ["restore", name, "--seed", str(seed), "--dict", "tc,neurons", "--rank", "ig", "--k", "16"]
    try:
        restore.main()
    finally:
        sys.argv = argv
        del restore.load_model, restore.open
        restore.json = json
    return {k: {c: v[0] for c, v in cap["rows"][k].items()} | {"drop": cap["drop"]} for k in ("tc_ig", "neurons_ig")}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", choices=list(data.DATASETS))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()  # noqa
    t0 = time.time()
    D = data.load(a.data)
    net = untrained(D, a.seed)
    R = {"data": a.data, "seed": a.seed, "concept": concept_all(D, a.data, a.seed, net)}
    r = json.load(open(OUT / f"restore_{a.data}_s{a.seed}_d0_rank1.json"))
    tr = {k: {c: v[0] for c, v in r["rows"][k].items()} | {"drop": r["drop"]} for k in ("tc_ig", "neurons_ig")}
    un = e2(net, a.data, a.seed)
    bad = un["tc_ig"]["drop"] < 0.05
    R["e2"] = {"trained": tr, "untrained": un, "untrained_status": "ill-defined (deletion drop ~0)" if bad else "ok"}
    R["seconds"] = round(time.time() - t0)
    json.dump(R, open(OUT / f"sanity_{a.data}_s{a.seed}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
