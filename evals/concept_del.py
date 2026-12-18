"""Concept level: are the explanation's concepts the ones the recommendation rests on, and do they look like it?
Concepts = dictionary units at the last position (the concept layer of recircuit/explain.py). Per held user, t = top-1.
A. DEL@K: the top-K units of a ranking go to their mean over fit users in the real model (MLP output + decoder change, so
   the dictionary's reconstruction error stays and deleting nothing is the model exactly); does t lose top-1?
B. type match: each unit is labelled on half A of the users (genre / category of the model's top-1 with the highest lift
   among the 5% of users where the unit is largest, as in trace.py); on half B, is the recommended item of that genre?
genre_dir (supervised baseline, diff-in-means): per layer and label g, v_g = unit(mean MLP output at the last position over fit users
whose model top-1 has g - mean over all fit users). A "concept" = one (layer, g) direction; deleting it sets its projection to
the fit-user mean projection (h -= (p_g - m_g) v_g, all selected directions at once; same real-model MLP-output edit, so the
reconstruction error is untouched). genre_dir = signed IG over the directions (path: all projections from their means to their
actual values, other nodes fixed as for tc), genre_dir_act = largest p_g - m_g, genre_dir_random. Their type match is by
construction (the unit's label is g): listed for completeness only.
Rankings: ours = signed IG on active tc features (= explain.py), tc_act = largest active tc features, tc_random = random
active tc features, neurons_ig = signed IG on MLP neurons, neurons_random. python -m evals.concept_del ml1m [--seed 0] [--suffix _gd]   (--suffix: write concept_del_<data>_s<seed><suffix>.json)"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from evals.concept import labels
from recircuit import data
from recircuit.circuit import Tracer, val
from recircuit.config import BATCH, IG_STEPS, N_USERS
from recircuit.dicts import build, mlp_io
from recircuit.metrics import bootstrap_ci
from recircuit.model import dev, load_model, mask_seen, mlp, run

KS = (1, 3, 5, 10)
Q99 = 99           # steering value percentile (evals.steer)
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


def delete(tr, x, off, rec=None):
    """Item scores of the real model with the units in off (users x nl*n0, bool) at their fit-user mean."""
    out = []
    for i in range(0, len(x), BATCH):
        b, ob = x[i:i + BATCH], off[i:i + BATCH]

        def ff(k, v):
            h = mlp(tr.layers[k], v)
            d = tr.dic[k]
            z = d.enc(v[:, -1])
            dl = d.dec(torch.where(tr.feats(ob, k), tr.MN[k], z)) - d.dec(z)
            if rec is not None:                                           # rec: squared L2 norm of the total edit, per user
                rec[i] = rec.get(i, 0) + dl.pow(2).sum(1)
            return torch.cat([h[:, :-1], (h[:, -1] + dl)[:, None]], 1)
        out.append(tr.scores(b, None, ff))
    return torch.cat(out)


class GD:
    """Genre directions (diff-in-means) of both MLP outputs at the last position; units = nl x G, index k * G + g.
    ok[u] False = fewer than MIN_FIT fit users with that label (never ranked, never steered)."""
    MIN_FIT = 5

    @torch.no_grad()
    def __init__(self, tr, fit_x, lab, G, hist=False):
        self.tr, self.G, nl = tr, len(G), tr.nl
        H, T = [[] for _ in range(nl)], []
        for b in fit_x.split(BATCH):
            cap = {}

            def grab(k):
                def f(v):
                    h = mlp(tr.layers[k], v)
                    cap[k] = h[:, -1]
                    return h
                return f
            s = tr.net.score(run(tr.net, b, ff=[grab(k) for k in range(nl)]))
            T.append(mask_seen(s, b).argmax(1))
            for k in range(nl):
                H[k].append(cap[k])
        H, T = [torch.cat(h) for h in H], torch.cat(T).tolist()
        if hist:             # genre_dir_hist: label = majority genre of the last 12 history items (ties: first in G), not the model top-1
            cnt = [[sum(g in lab[j] for j in r if j > 0) for g in G] for r in fit_x[:, -12:].tolist()]
            Y = torch.zeros(len(cnt), len(G), device=dev)
            for u, c in enumerate(cnt):
                if max(c) > 0:
                    Y[u, c.index(max(c))] = 1
        else:
            Y = torch.tensor([[g in lab[i] for g in G] for i in T], dtype=torch.float, device=dev)      # fit users x G
        pos = Y.sum(0) >= self.MIN_FIT
        self.V, self.m, self.q99 = [], [], []
        for h in H:
            v = (Y.T @ h) / Y.sum(0).clamp(min=1)[:, None] - h.mean(0)                                # G x d
            v = torch.where(pos[:, None], v, torch.zeros_like(v))
            v = v / v.norm(dim=1, keepdim=True).clamp(min=1e-12)
            P = h @ v.T
            self.V.append(v)
            self.m.append(P.mean(0))
            self.q99.append(torch.quantile(P, Q99 / 100, dim=0))
        self.ok = torch.cat([pos] * nl)

    @torch.no_grad()
    def capture(self, x):
        """Original last-position MLP outputs (list over layers) and their projections on the directions (users x nl*G)."""
        tr, h = self.tr, {}

        def grab(k, v):
            y = mlp(tr.layers[k], v)
            h[k] = y[:, -1]
            return y
        tr.scores(x, None, grab)
        h = [h[k] for k in range(tr.nl)]
        return h, torch.cat([a @ v.T for a, v in zip(h, self.V)], 1)

    def edit(self, x, change, scale=None, rec=None):
        """Item scores of the real model, BATCH users at a time, with h_k (last-position MLP output of layer k) replaced by
        h_k + change(i, k, P_k) @ V_k (i = first user of the batch, P_k = users x G projections; None = no change).
        scale (users,): per-user factor on the whole edit; rec: dict i -> squared L2 norm of the (scaled) edit summed over layers."""
        tr, out = self.tr, []
        for i in range(0, len(x), BATCH):
            def ff(k, v):
                h = mlp(tr.layers[k], v)
                c = change(i, k, h[:, -1] @ self.V[k].T)
                if c is None:
                    return h
                dl = c @ self.V[k]
                if scale is not None:
                    dl = dl * scale[i:i + BATCH, None]
                if rec is not None:
                    rec[i] = rec.get(i, 0) + dl.pow(2).sum(1)
                return torch.cat([h[:, :-1], (h[:, -1] + dl)[:, None]], 1)
            out.append(tr.scores(x[i:i + BATCH], None, ff))
        return torch.cat(out)

    def delete(self, x, off, scale=None, rec=None):
        """off: users x nl*G bool; the projection of each selected direction -> its fit-user mean."""
        G = self.G
        return self.edit(x, lambda i, k, P: -(P - self.m[k]) * off[i:i + BATCH, k * G:(k + 1) * G], scale, rec)

    def steer(self, x, unit, value, scale=None, rec=None):
        """Projection of direction `unit` (k * G + g) -> value for every user."""
        k0, g = divmod(unit, self.G)
        def change(i, k, P):
            if k != k0:
                return None
            c = torch.zeros_like(P)
            c[:, g] = value - P[:, g]
            return c
        return self.edit(x, change, scale, rec)

    def rankings(self, x, gen):
        """genre_dir (signed IG), genre_dir_act (p - mean projection), genre_dir_random; unavailable units -inf."""
        tr, ig, act = self.tr, [], []
        for b in x.split(BATCH):
            with torch.no_grad():
                t = mask_seen(tr.scores(b), b).argmax(1)
            h0, P = self.capture(b)
            D = [P[:, k * self.G:(k + 1) * self.G] - self.m[k] for k in range(tr.nl)]
            Dh = [d @ v for d, v in zip(D, self.V)]
            acc, alphas = [0.] * tr.nl, (np.arange(IG_STEPS) + .5) / IG_STEPS
            for a in alphas:
                hl = [(h - (1 - float(a)) * d).detach().requires_grad_() for h, d in zip(h0, Dh)]

                def ff(k, v):
                    return torch.cat([mlp(tr.layers[k], v)[:, :-1], hl[k][:, None]], 1)
                g = torch.autograd.grad(val(tr.scores(b, None, ff), t).sum(), hl)
                acc = [u + w / len(alphas) for u, w in zip(acc, g)]
            ig.append(torch.cat([d * (a_ @ v.T) for d, a_, v in zip(D, acc, self.V)], 1).detach())
            act.append(torch.cat(D, 1))
        ig, act = torch.cat(ig), torch.cat(act)
        rnd = torch.rand(ig.shape, generator=gen).to(dev)
        m = lambda s: s.masked_fill(~self.ok, -float("inf"))
        return {"genre_dir": m(ig), "genre_dir_act": m(act), "genre_dir_random": m(rnd)}

    def nm_scale(self, target, norm):
        """Per-user factor min(1, target / norm) (norm-matched control: never scale up)."""
        return (target / norm.clamp(min=1e-12)).clamp(max=1.)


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
    ap.add_argument("--suffix", default="", help="output file suffix")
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

    M, gen, NT = {}, torch.Generator().manual_seed(args.seed), {}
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
                rec = {}
                with torch.no_grad():
                    s = mask_seen(delete(tr, x, off, rec if name == "ours" else None), x)
                if name == "ours":
                    NT[K] = torch.cat([rec[i] for i in sorted(rec)]).sqrt()   # L2 norm of our tc edit per user and K
                M[name, f"del_flip@{K}"] = (s.argmax(1) != t).float().cpu().numpy()
                M[name, f"del_drop@{K}"] = (val(full, t) - val(s, t)).cpu().numpy()
                M[name, f"del_rank@{K}"] = (1 + (s > s.gather(1, t[:, None])).sum(1)).float().cpu().numpy()
            for k in (1, 3):                                                  # type match on half B
                L = ul[order[:, :k].cpu().numpy()]                            # users x k label ids (-1 = none)
                hit = np.array([any(l >= 0 and Y[u, l] for l in L[u]) for u in range(len(U))], float)
                M[name, f"match@{k}"] = hit[~half]
            M[name, "labelled"] = (ul >= 0).mean() * np.ones(1)
        print(f"{kind} done, {time.time() - t0:.0f}s", flush=True)

    tr = Tracer(net, build("tc", net, io, 0), fit_x, io)                      # only for its hooks / scores
    gd = GD(tr, fit_x, lab, G)
    nU = tr.nl * len(G)
    ul = np.tile(np.arange(len(G)), tr.nl)                                    # the unit's label is its genre
    ul[~gd.ok.cpu().numpy()] = -1
    with torch.no_grad():
        full = mask_seen(gd.delete(x, torch.zeros(len(x), nU, dtype=torch.bool, device=dev)), x)
    assert (full - s0).abs().max() < 1e-3, "deleting nothing must be the model"
    for name, sc in gd.rankings(x, torch.Generator().manual_seed(args.seed + 1000)).items():
        order = sc.topk(min(max(KS), nU), 1).indices
        for K in KS:
            off = torch.zeros(len(x), nU, dtype=torch.bool, device=dev).scatter_(1, order[:, :K], True)
            with torch.no_grad():
                s = mask_seen(gd.delete(x, off), x)
            M[name, f"del_flip@{K}"] = (s.argmax(1) != t).float().cpu().numpy()
            M[name, f"del_drop@{K}"] = (val(full, t) - val(s, t)).cpu().numpy()
            M[name, f"del_rank@{K}"] = (1 + (s > s.gather(1, t[:, None])).sum(1)).float().cpu().numpy()
        for k in (1, 3):
            L = ul[order[:, :k].cpu().numpy()]
            M[name, f"match@{k}"] = np.array([any(l >= 0 and Y[u, l] for l in L[u]) for u in range(len(U))], float)[~half]
        M[name, "labelled"] = gd.ok.float().mean().item() * np.ones(1)
    print(f"genre_dir done, {time.time() - t0:.0f}s", flush=True)

    # controls: genre_dir_nm (genre_dir ranking, edit scaled per user and K to the norm of our tc edit, never scaled up);
    # genre_dir_hist (labels = majority genre of the last 12 history items, IG-ranked as genre_dir)
    NM = {}
    gdh = GD(tr, fit_x, lab, G, hist=True)
    ulh = np.tile(np.arange(len(G)), tr.nl)
    ulh[~gdh.ok.cpu().numpy()] = -1
    rk = gd.rankings(x, torch.Generator().manual_seed(args.seed + 1000))["genre_dir"]
    rkh = gdh.rankings(x, torch.Generator().manual_seed(args.seed + 1000))["genre_dir"]
    with torch.no_grad():
        for name, g_, sc, ulx in (("genre_dir_nm", gd, rk, ul), ("genre_dir_hist", gdh, rkh, ulh)):
            order = sc.topk(min(max(KS), nU), 1).indices
            for K in KS:
                off = torch.zeros(len(x), nU, dtype=torch.bool, device=dev).scatter_(1, order[:, :K], True)
                if name == "genre_dir_nm":
                    rec = {}
                    g_.delete(x, off, rec=rec)                                   # unscaled edit norm
                    n0 = torch.cat([rec[i] for i in sorted(rec)]).sqrt()
                    sc_ = g_.nm_scale(NT[K], n0)
                    rec = {}
                    s = mask_seen(g_.delete(x, off, sc_, rec), x)
                    NM[K] = {"frac_ours_larger": (NT[K] > n0).float().mean().item(), "mean_ratio_scale": sc_.mean().item(),
                             "mean_norm_ours": NT[K].mean().item(), "mean_norm_gd_unscaled": n0.mean().item(),
                             "mean_norm_gd_scaled": torch.cat([rec[i] for i in sorted(rec)]).sqrt().mean().item()}
                else:
                    s = mask_seen(g_.delete(x, off), x)
                M[name, f"del_flip@{K}"] = (s.argmax(1) != t).float().cpu().numpy()
                M[name, f"del_drop@{K}"] = (val(full, t) - val(s, t)).cpu().numpy()
                M[name, f"del_rank@{K}"] = (1 + (s > s.gather(1, t[:, None])).sum(1)).float().cpu().numpy()
            for k in (1, 3):
                L = ulx[order[:, :k].cpu().numpy()]
                M[name, f"match@{k}"] = np.array([any(l >= 0 and Y[u, l] for l in L[u]) for u in range(len(U))], float)[~half]
            M[name, "labelled"] = g_.ok.float().mean().item() * np.ones(1)
    print(f"controls done, {time.time() - t0:.0f}s", flush=True)

    maj = Y[half].mean(0).argmax()                                            # reference: always the most common label
    M["majority_label", "match@1"] = M["majority_label", "match@3"] = Y[~half, maj]
    names = list(dict.fromkeys(n for n, _ in M))
    metrics = list(dict.fromkeys(k for _, k in M))
    R = {"args": vars(args), "n_users": len(U), "labels": G, "nm_norms": NM,
         "rows": {n: {k: bootstrap_ci(M[n, k]) for k in metrics if (n, k) in M} for n in names},
         "diff_ours_minus": {n: {k: bootstrap_ci(M["ours", k] - M[n, k]) for k in metrics if (n, k) in M and k != "labelled"}
                             for n in names if n != "ours"}}
    out = OUT / f"concept_del_{args.data}_s{args.seed}{args.suffix}.json"
    json.dump(R, open(out, "w"), indent=1)
    for k in ("del_flip@1", "del_flip@5", "del_drop@5", "match@1", "match@3"):
        print(f"{k:12s}" + "".join(f"{n:>16s} {(1 if 'drop' in k else 100) * R['rows'][n][k][0]:6.2f}"
                                   for n in names if k in R["rows"][n]))
    print(f"-> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
