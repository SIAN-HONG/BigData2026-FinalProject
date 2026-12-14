"""Stage C of the path baselines: E1 / E2 of the deck for PGPR and PEARLM (the knowledge-graph path explainers the
instructor suggested), on the SAME SASRec, users and protocol as eval_baselines.py (ML-1M only).

Each history position gets the strength of its best PGPR / PEARLM path to SASRec's top-1 (path_scores.py, hopwise
env); positions with a path come first in that order, the rest (film not in the KG, or no path) follow by
leave-one-out influence, as for TRACE in eval_baselines.py. rank.from_items turns item scores into edge scores.
Rows: tc_ig (ours, must equal baselines_ml1m.json), loo, pgpr, pearlm, rand_items (random order of the positions).
python eval_paths.py [--k 4,8,16,32,64,128]"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                    # repo root (recircuit/, evals/)
sys.path.insert(1, str(HERE))

from recircuit import data, rank                                          # noqa: E402
from recircuit.circuit import Tracer, cut, own_edges, pick_deletion, restore, val   # noqa: E402
from recircuit.config import BATCH, LAST, OURS                            # noqa: E402
from recircuit.dicts import build, mlp_io                                 # noqa: E402
from recircuit.metrics import bootstrap_ci                                # noqa: E402
from recircuit.model import dev, load_model, mask_seen, run                  # noqa: E402
from evals.recon import measure, stat                                     # noqa: E402
from eval_baselines import loo_scores                                     # noqa: E402
from export_targets import raw_ids                                        # noqa: E402

OUT = HERE / "out"
PATHS = ("pgpr", "pearlm")


def path_rows(S_path, loo):
    """Path positions first (by within-user rank of path strength, in (2, 3]), then the rest by normalised loo."""
    S = loo / (loo.max(1, keepdim=True).values + 1e-9)                 # [0, 1], pads < 0
    P = torch.tensor(S_path, device=dev, dtype=torch.float64)
    ok = torch.isfinite(P)
    r = torch.where(ok, P, torch.tensor(-1e300, device=dev, dtype=torch.float64)).argsort(1).argsort(1).double()
    n_bad = (~ok).sum(1, keepdim=True)
    n_ok = ok.sum(1, keepdim=True).clamp(min=1)
    pr = (r - n_bad + 1) / n_ok                                       # 1..n_ok -> (0, 1]
    return torch.where(ok, 2 + pr.float(), S), {"positions_with_path": float(ok.sum() / (loo >= 0).sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", default="4,8,16,32,64,128")
    ap.add_argument("--paths", default=",".join(PATHS))
    args = ap.parse_args()
    paths = tuple(args.paths.split(","))
    ks, t0 = [int(k) for k in args.k.split(",")], time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)

    T = np.load(OUT / "path_targets_ml1m.npz")
    PS = {m: np.load(OUT / f"path_scores_{m}.npz") for m in paths}
    D = data.load("ml1m")
    net = load_model(D, 0)
    fit_x = data.xy(D, D.fit, 2)[0]
    io = mlp_io(net, fit_x)
    tr = Tracer(net, build(OURS[0], net, io, 0), fit_x, io)
    items, users = raw_ids()

    n = len(T["E1_user"])
    U1 = np.random.default_rng(0).permutation(len(D.held))[:n]
    X1 = data.xy(D, [D.held[i] for i in U1])[0]
    Hx = data.xy(D, D.held)[0]
    U2 = np.random.default_rng(0).permutation(np.flatnonzero(((Hx > 0).sum(1) >= LAST).cpu().numpy()))[:n]
    X2 = Hx[torch.tensor(U2, device=dev)]

    R = {"cfg": dict(users=n, K=ks), "E1": {}, "E2": {}, "coverage": {}}
    rows = {}
    for name, X in (("E1", X1), ("E2", X2)):
        assert np.array_equal(items[X.cpu().numpy()], T[f"{name}_seq"]), f"{name}: sequences differ from stage A"
        with torch.no_grad():
            t = torch.cat([mask_seen(tr.scores(b), b).argmax(1) for b in X.split(BATCH)])
        assert np.array_equal(items[t.cpu().numpy()], T[f"{name}_top1"]), f"{name}: top-1 differs from stage A"
        loo = loo_scores(net, X)
        ours = rank.ig(tr, X, "rank1")
        g = torch.Generator(device=dev).manual_seed(0)
        rnd = torch.where(X > 0, torch.rand(X.shape, generator=g, device=dev), torch.full_like(loo, -1.))
        rows[name] = {"tc_ig": ours, "loo": rank.from_items(tr, loo), "rand_items": rank.from_items(tr, rnd)}
        for m in paths:
            s, cov = path_rows(PS[m][f"{name}_score"], loo)
            rows[name][m] = rank.from_items(tr, s)
            R["coverage"][f"{m}_{name}"] = cov
        log(f"{name}: scores done {R['coverage']}")

    # ---- E1
    X = X1
    with torch.no_grad():
        s0 = torch.cat([net.score(run(net, b)) for b in X.split(BATCH)])
        ref = measure(s0, tr.run_kept(X, torch.zeros(len(X), tr.n_nodes, dtype=torch.bool, device=dev)), X)
    for r, s in rows["E1"].items():
        R["E1"][r] = {m: [] for m in ("top10", "rank1", "kl", "share")}
        for K in ks:
            st = stat(measure(s0, tr.run_kept(X, tr.topk(s, K)), X), ref)
            for m in st:
                R["E1"][r][m].append(float(st[m]))
    log("E1 done")

    # ---- E2 (K = 16, 32), same protocol as eval_baselines.py
    X, k2 = X2, [K for K in ks if K in (16, 32)]
    R["E2_K"] = k2
    with torch.no_grad():
        t = torch.cat([mask_seen(tr.scores(b), b).argmax(1) for b in X.split(BATCH)])
        s0 = torch.cat([val(tr.scores(b), tb) for b, tb in zip(X.split(BATCH), t.split(BATCH))])
        p = pick_deletion(tr, X, t, LAST, "max")
        Xd = torch.cat([cut(b, pb) for b, pb in zip(X.split(BATCH), p.split(BATCH))])
        sd = torch.cat([val(tr.scores(b), tb) for b, tb in zip(Xd.split(BATCH), t.split(BATCH))])
    refgap = (s0 - sd).abs().cpu().double().numpy()
    own = own_edges(tr, p)
    rec = lambda g: bootstrap_ci(np.stack([refgap, g.cpu().double().numpy()], 1), lambda m: 1 - m[1] / m[0])
    gaps = {}
    for r, s in rows["E2"].items():
        for K in k2:
            w = tr.topk(s, K)
            gaps[r, K] = ((s0 - restore(tr, X, p, w, t)).abs(), (s0 - restore(tr, X, p, w & ~own, t)).abs())
    R["E2"] = {r: {"with_own": [rec(gaps[r, K][0]) for K in k2], "without_own": [rec(gaps[r, K][1]) for K in k2]}
               for r in rows["E2"]}
    R["E2_diff_tc_ig_minus"] = {
        f"{r}|{K}": bootstrap_ci(np.stack([refgap, gaps["tc_ig", K][0].cpu().double().numpy(),
                                           gaps[r, K][0].cpu().double().numpy()], 1), lambda m: (m[2] - m[1]) / m[0])
        for r in rows["E2"] if r != "tc_ig" for K in k2}
    # does the deleted (most important) position rank high for each method? share of users where it is in the top 3
    pos_rank = {}
    for r in ("loo", "rand_items", *paths):
        s_item = rows["E2"][r][:, :X.shape[1]]                          # layer 0 / head 0 block = item score
        pos_rank[r] = float(((s_item > s_item.gather(1, p[:, None])).sum(1) < 3).float().mean())
    R["E2_deleted_in_top3"] = pos_rank
    log("E2 done")

    print("\nE1 ML-1M top-10 overlap at K =", ks)
    for r, v in R["E1"].items():
        print(f"  {r:11s} " + " ".join(f"{x:.3f}" for x in v["top10"]))
    print("\nE2 ML-1M recovery (with own [95% CI] / without own), K =", k2)
    for r, v in R["E2"].items():
        print(f"  {r:11s} " + "  ".join(f"{a[0]:.3f} [{a[1]:.3f},{a[2]:.3f}] / {b[0]:.3f}"
                                        for a, b in zip(v["with_own"], v["without_own"])))
    print("\nE2 ours minus row (recovery points, 95% CI):")
    for k, v in R["E2_diff_tc_ig_minus"].items():
        print(f"  {k:14s} {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]")
    print("\ncoverage", R["coverage"], "\ndeleted position in a method's top 3:", R["E2_deleted_in_top3"])
    fo = OUT / ("paths_ml1m.json" if set(paths) == set(PATHS) else f"paths_ml1m_{'_'.join(paths)}.json")
    json.dump(R, open(fo, "w"), indent=1)
    log(f"-> {fo}")


if __name__ == "__main__":
    main()
