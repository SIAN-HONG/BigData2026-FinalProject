"""Concept steering: turn one concept up at the last position and watch the top-10 move toward its genre.
Per label g (genre / category of the model's top-1; units labelled on half A of the users as in evals.concept_del): the tc
unit with the highest lift for g is set to its 99th percentile over half A (how strongly it fires for its most typical
users) for every half-B user whose top-1 is not g; metric = share of the top-10 items with label g, before and after, and
how often the new top-1 has label g. References, each set to its own 99th percentile: the MLP neuron with the highest lift
for g, a random alive tc unit of the same layer, and genre_dir (supervised diff-in-means direction of g, evals.concept_del.GD,
layer picked by lift on half A; its projection is set to its 99th percentile over the FIT users). Real model + decoder change, as in evals.concept_del.
python -m evals.steer ml1m [--seed 0] [--suffix _gd]"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from evals.concept import labels
from evals.concept_del import GD
from recircuit import data
from recircuit.circuit import Tracer
from recircuit.config import BATCH, N_USERS
from recircuit.dicts import build, mlp_io
from recircuit.metrics import bootstrap_ci
from recircuit.model import dev, load_model, mask_seen, mlp, run

TOP, Q = .05, 99     # labelling share (as evals.concept_del), steering value percentile
OUT = Path(__file__).resolve().parent.parent / "out"


def lift(Z, Y):
    """units x labels: share of the label among the TOP share of rows where the unit is largest / share overall
    (0 unless the label is on >= 5% of those rows and >= 2% of all; 0 for a sparse unit never active there)."""
    n = max(1, int(len(Z) * TOP))
    top = np.argsort(-Z, 0)[:n]
    there, base = Y[top].mean(0), Y.mean(0)
    L = np.where((there >= .05) & (base[None] >= .02), there / np.maximum(base[None], 1e-9), 0)
    L[(np.take_along_axis(Z, top, 0) <= 0).all(0) & (Z.min() >= 0)] = 0
    return L


def steer(tr, x, unit, value, rec=None):
    """Item scores of the real model with unit (index over nl x n0) set to value at the last position."""
    k0, j = divmod(unit, tr.n0)
    out = []
    for i in range(0, len(x), BATCH):
        def ff(k, v):
            h = mlp(tr.layers[k], v)
            if k != k0:
                return h
            d = tr.dic[k]
            z = d.enc(v[:, -1])
            zm = z.clone()
            zm[:, j] = value
            dl = d.dec(zm) - d.dec(z)
            if rec is not None:                                           # rec: squared L2 norm of the edit per user
                rec[i] = dl.pow(2).sum(1)
            return torch.cat([h[:, :-1], (h[:, -1] + dl)[:, None]], 1)
        out.append(tr.scores(x[i:i + BATCH], None, ff))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", choices=list(data.DATASETS))
    ap.add_argument("--seed", type=int, default=0, help="model seed (also seeds the random unit)")
    ap.add_argument("--suffix", default="", help="output file suffix")
    ap.add_argument("--n-users", type=int, default=N_USERS)
    args = ap.parse_args()
    t0, rng = time.time(), np.random.default_rng(args.seed)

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
    Y = np.array([[g in lab[i] for g in G] for i in t.tolist()], float)
    A, B = np.arange(len(U)) < len(U) // 2, np.arange(len(U)) >= len(U) // 2

    tr, Ls, Qs = {}, {}, {}
    for kind in ("tc", "neurons"):
        tr[kind] = Tracer(net, build(kind, net, io, 0), fit_x, io)
        Z = torch.cat(tr[kind].capture(x).z, 1).cpu().numpy()
        Ls[kind], Qs[kind] = lift(Z[A], Y[A]), np.percentile(Z[A], Q, axis=0)

    gd = GD(tr["tc"], fit_x, lab, G)
    gdh = GD(tr["tc"], fit_x, lab, G, hist=True)                               # control: labels = majority genre of the history
    LH = lift(gdh.capture(x)[1].cpu().numpy()[A], Y[A])
    LG = lift(gd.capture(x)[1].cpu().numpy()[A], Y[A])                         # nl*G units x labels
    nl = tr["tc"].nl
    R = {"args": vars(args), "labels": {}, "skipped_genre_dir": []}
    for gi, g in enumerate(G):
        if Ls["tc"][:, gi].max() <= 0 or Ls["neurons"][:, gi].max() <= 0:
            continue
        if not gd.ok[gi].item():
            R["skipped_genre_dir"].append(g)
            continue
        users = np.flatnonzero(B & (Y[:, gi] == 0))
        xb = x[torch.as_tensor(users, device=dev)]
        has_g = torch.tensor([g in lab[i] for i in range(len(lab))], device=dev)
        ut = int(Ls["tc"][:, gi].argmax())
        n0 = tr["tc"].n0
        alive = [u for u in range(ut // n0 * n0, (ut // n0 + 1) * n0) if Qs["tc"][u] > 0 and u != ut]
        ur = int(rng.choice(alive))
        un = int(Ls["neurons"][:, gi].argmax())
        ug = max((k * len(G) + gi for k in range(nl)), key=lambda u: LG[u, gi])
        ugh = max((k * len(G) + gi for k in range(nl)), key=lambda u: LH[u, gi])
        rt, rg = {}, {}
        n_ = lambda r: torch.cat([r[i] for i in sorted(r)]).sqrt()
        runs = {"before": s0[torch.as_tensor(users, device=dev)],
                "tc": steer(tr["tc"], xb, ut, float(Qs["tc"][ut]), rt),
                "tc_random": steer(tr["tc"], xb, ur, float(Qs["tc"][ur])),
                "neurons": steer(tr["neurons"], xb, un, float(Qs["neurons"][un])),
                "genre_dir": gd.steer(xb, ug, float(gd.q99[ug // len(G)][gi]), rec=rg)}
        with torch.no_grad():       # controls: genre_dir_nm = genre_dir edit scaled per user to the norm of the tc edit (never up)
            sc_ = gd.nm_scale(n_(rt), n_(rg))
            rn = {}
            runs["genre_dir_nm"] = gd.steer(xb, ug, float(gd.q99[ug // len(G)][gi]), sc_, rn)
            nm = {"frac_ours_larger": float((n_(rt) > n_(rg)).float().mean()), "mean_norm_tc": float(n_(rt).mean()),
                  "mean_norm_gd": float(n_(rg).mean()), "mean_norm_gd_scaled": float(n_(rn).mean())}
            if gdh.ok[gi].item():   # genre_dir_hist: skipped for a label with < 5 fit users in the history labelling
                runs["genre_dir_hist"] = gdh.steer(xb, ugh, float(gdh.q99[ugh // len(G)][gi]))
        row = {"n_users": len(users), "units": {"tc": f"L{ut // n0 + 1} F{ut % n0}", "tc_random": f"L{ur // n0 + 1} F{ur % n0}",
                                                "neurons": f"L{un // tr['neurons'].n0 + 1} N{un % tr['neurons'].n0}",
                                                "genre_dir": f"L{ug // len(G) + 1} {g}", "genre_dir_hist": f"L{ugh // len(G) + 1} {g}"},
               "lift": {"tc": float(Ls["tc"][ut, gi]), "genre_dir": float(LG[ug, gi]), "neurons": float(Ls["neurons"][un, gi])}}
        for name, s in runs.items():
            with torch.no_grad():
                s = mask_seen(s, xb)
                top10 = s.topk(10, 1).indices
            row[name] = {"top10_share": bootstrap_ci(has_g[top10].float().mean(1).cpu().numpy()),
                         "top1": bootstrap_ci(has_g[top10[:, 0]].float().cpu().numpy())}
        row["nm_norms"] = nm
        R["labels"][g] = row
        print(f"{g[:22]:22s} n={len(users):4d}  top-10 share of {g[:10]}: " + "  ".join(
            f"{n} {100 * row[n]['top10_share'][0]:5.1f}" for n in runs), flush=True)
    names = ["before", "tc", "tc_random", "neurons", "genre_dir", "genre_dir_nm", "genre_dir_hist"]
    R["mean"] = {n: {m: float(np.mean([r[n][m][0] for r in R["labels"].values() if n in r])) for m in ("top10_share", "top1")}
                 for n in names}
    out = OUT / f"steer_{args.data}_s{args.seed}{args.suffix}.json"
    json.dump(R, open(out, "w"), indent=1, ensure_ascii=False)
    print("mean over labels, top-10 share: " + "  ".join(f"{n} {100 * R['mean'][n]['top10_share']:.1f}" for n in names))
    print(f"-> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
