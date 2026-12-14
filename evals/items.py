"""E4 film-level explanations: which of a user's last 12 films does the model's top-1 item t depend on?
Every explainer scores the candidates (the last --last films); the score is tested by deleting films from the history
(earlier films shift right, pads enter on the left; deleted films stay non-recommendable).
  DEL@K  delete the top-K candidates: share of users whose top-1 is no longer t, mean rank of t (higher = better),
         mean drop of val(t).
  INS@K  keep only the top-K candidates (the other candidates are deleted, older films stay): share of users whose top-1
         is t, mean rank of t (lower = better).
Methods: random, latest, attention, rollout, grad_sam, grad_x_input, ig_input (zero baseline), spinrec (IG from real-user baselines,
best of 8 by deletion fidelity), loo, kernel_shap (exact
Shapley over all coalitions of the candidates, value = val(t) with the others deleted), ours (tc circuit: sum of the
edge IG scores from a film over layers and heads). LXR (a trained explainer network) is not included.
python -m evals.items ml1m [--seed 0] [--methods ...] [--last 12] [--n-users N]"""
import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from recircuit import data
from recircuit.circuit import Tracer, val
from recircuit.config import BATCH, LAST, N_USERS, OURS
from recircuit.dicts import build, mlp_io
from recircuit.metrics import bootstrap_ci
from recircuit.model import dev, load_model, mask_seen, run

METHODS = ["random", "latest", "attention", "rollout", "grad_sam", "grad_x_input", "ig_input", "loo", "kernel_shap", "ours", "spinrec"]
KS = (1, 2, 3, 5)
IG_STEPS = 20
SPIN_BASE, SPIN_STEPS = 8, 10   # SPINRec: baselines per user, path steps (80 grads vs ig_input 20, kernel_shap 4096 forwards)
npy = lambda v: v.cpu().double().numpy()


def drop(x, rm):
    """x without the films where rm (users x L, bool) is set; the rest keeps its order and moves right, pads on the left."""
    return (x * ~rm).gather(1, ((x > 0) & ~rm).long().argsort(dim=1, stable=True))


def cand_mask(x, sel, last):
    """users x L bool: the candidate films selected by sel (users x last, bool)."""
    return torch.cat([torch.zeros(len(x), x.shape[1] - last, dtype=torch.bool, device=x.device), sel.expand(len(x), -1)], 1)


def topk_mask(s, K):
    return torch.zeros_like(s, dtype=torch.bool).scatter_(1, s.topk(K, 1).indices, True)


class Embed:
    """Context: the item embedding of net is replaced by E (users x L x d), so gradients reach the embeddings."""
    def __init__(self, net, E):
        self.m, self.E = net.item, E

    def __enter__(self):
        self.h = self.m.register_forward_hook(lambda m, i, o: self.E)

    def __exit__(self, *a):
        self.h.remove()


def model_val(net, x, t, E=None):
    if E is None:
        return val(net.score(run(net, x)), t)
    with Embed(net, E):
        return val(net.score(run(net, x)), t)


def emb_grad(net, x, t, E):
    E = E.detach().requires_grad_()
    return torch.autograd.grad(model_val(net, x, t, E).sum(), E)[0]


@torch.no_grad()
def evaluate(net, x, xd, t):
    """Per user for the history xd (a deleted version of x): rank of t (1 = top; films of x stay masked), val(t)."""
    R, V = [], []
    for a, b, tb in zip(x.split(BATCH), xd.split(BATCH), t.split(BATCH)):
        s = net.score(run(net, b))
        m = mask_seen(s, a)
        R.append(1 + (m > m.gather(1, tb[:, None])).sum(1))
        V.append(val(s, tb))
    return torch.cat(R), torch.cat(V)


def attn_maps(tr, b, t=None, grad=False):
    """Attention weights p (users x heads x L x L) of every layer; grad=True also returns d val(t) / d p."""
    ps = []
    hook = lambda k, C, p: (ps.append(p), C)[1]
    if not grad:
        with torch.no_grad():
            tr.scores(b, attn=hook)
        return ps
    E = tr.net.item(b).detach().requires_grad_()
    with Embed(tr.net, E):
        s = tr.scores(b, attn=hook)
    return ps, torch.autograd.grad(val(s, t).sum(), ps)


def shapley_coef(n):
    """2^n x n matrix: Shapley values = coalition values (index = bitmask of kept candidates) @ coef."""
    w = [math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n) for s in range(n)]
    bits = torch.tensor([[(m >> i) & 1 for i in range(n)] for m in range(2 ** n)], dtype=torch.bool)
    size = bits.sum(1)
    wt = torch.tensor(w)
    c = torch.where(bits, wt[(size - 1).clamp(min=0)][:, None], -wt[size.clamp(max=n - 1)][:, None])
    return c, bits


@torch.no_grad()
def kernel_shap(net, x, t, last):
    """Exact Shapley values of the candidates, v(S) = val(t) with only S of the candidates kept."""
    coef, bits = shapley_coef(last)
    coef, bits = coef.to(dev), bits.to(dev)
    out = []
    for i in range(len(x)):
        xb = x[i:i + 1].expand(len(bits), -1)
        v = model_val(net, drop(xb, cand_mask(xb, ~bits, last)), t[i:i + 1].expand(len(bits)))
        out.append(v @ coef)
    return torch.stack(out)


def spinrec(net, b, tb, last, fit_x, g):
    """SPINRec (Barkan et al. 2026): IG along the straight path from a baseline history sampled from real users to the
    user's own, in item-embedding space; SPIN_BASE baselines, keep the attribution map with the best deletion fidelity
    (largest mean drop of val(t) when its top-k candidates, k = 1..5, are deleted)."""
    e = net.item(b)
    best, bs = None, None
    for _ in range(SPIN_BASE):
        z = net.item(fit_x[torch.randint(len(fit_x), (len(b),), device=dev, generator=g)])
        grad = sum(emb_grad(net, b, tb, z + (a + .5) / SPIN_STEPS * (e - z)) for a in range(SPIN_STEPS)) / SPIN_STEPS
        m = ((grad * (e - z)).sum(-1))[:, -last:].detach()
        with torch.no_grad():
            v0 = model_val(net, b, tb)
            fid = sum(v0 - model_val(net, drop(b, cand_mask(b, topk_mask(m, k), last)), tb) for k in range(1, 6))
        if best is None:
            best, bs = m, fid
        else:
            u = fid > bs
            best, bs = torch.where(u[:, None], m, best), torch.where(u, fid, bs)
    return best


def explain(name, net, tr, x, t, last, seed, fit_x=None):
    """users x last scores of one method (higher = more important for t)."""
    n, L = x.shape
    if name == "random":
        return torch.rand(n, last, device=dev, generator=torch.Generator(device=dev).manual_seed(seed))
    if name == "latest":
        return torch.arange(last, device=dev).float().expand(n, last).clone()
    out = []
    for b, tb in zip(x.split(BATCH), t.split(BATCH)):
        if name == "attention":
            s = attn_maps(tr, b)[-1][:, :, -1].mean(1)
        elif name == "rollout":
            I = torch.eye(L, device=dev)
            R = torch.eye(L, device=dev).expand(len(b), -1, -1)
            for p in attn_maps(tr, b):
                R = ((p.mean(1) + I) / 2) @ R
            s = R[:, -1]
        elif name == "grad_sam":
            ps, gs = attn_maps(tr, b, tb, grad=True)
            s = sum((g[:, :, -1] * p[:, :, -1].detach()).relu().sum(1) for p, g in zip(ps, gs))
        elif name == "grad_x_input":
            e = net.item(b)
            s = (emb_grad(net, b, tb, e) * e).sum(-1)
        elif name == "ig_input":
            e = net.item(b)
            g = sum(emb_grad(net, b, tb, (a + .5) / IG_STEPS * e) for a in range(IG_STEPS)) / IG_STEPS
            s = (g * e).sum(-1)
        elif name == "spinrec":
            out.append(spinrec(net, b, tb, last, fit_x, torch.Generator(device=dev).manual_seed(seed + len(out))))
            continue
        elif name == "loo":
            with torch.no_grad():
                v0 = model_val(net, b, tb)
                s = torch.stack([v0 - model_val(net, drop(b, cand_mask(b, torch.arange(last, device=dev)[None] == j, last)), tb)
                                 for j in range(last)], 1)
            out.append(s)
            continue
        elif name == "kernel_shap":
            s = kernel_shap(net, b, tb, last)
            out.append(s)
            continue
        elif name == "ours":
            s = tr.attribute(b, "rank1", signed=True)[:, :tr.nE].view(len(b), tr.nl, tr.H, L).sum((1, 2))
        else:
            raise ValueError(name)
        out.append(s.detach()[:, -last:])
    return torch.cat(out)


def self_check(net, X, t, last):
    r, _ = evaluate(net, X, X, t)
    assert (r == 1).all(), "t must be top-1 of the intact history"
    r, _ = evaluate(net, X, drop(X, torch.zeros_like(X, dtype=torch.bool)), t)
    assert (r == 1).all(), "deleting nothing must leave ranks unchanged"
    rm = torch.zeros_like(X, dtype=torch.bool)
    rm[:, -1] = True
    xd = drop(X, rm)
    assert (xd[:, 1:] == X[:, :-1]).all() and (xd[:, 0] == 0).all(), "drop shifts right and pads on the left"
    s = torch.arange(last, device=dev).float().expand(len(X), last)
    assert (s.topk(1, 1).indices == last - 1).all(), "latest ranks the last film first"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", choices=list(data.DATASETS))
    ap.add_argument("--seed", type=int, default=0, help="model seed (also seeds random)")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--last", type=int, default=LAST, help="candidates: the last films of the history")
    ap.add_argument("--n-users", type=int, default=N_USERS)
    args = ap.parse_args()
    methods, last = args.methods.split(","), args.last
    if bad := [m for m in methods if m not in METHODS]:
        ap.error(f"unknown {bad}; methods {METHODS}")
    assert last <= 14, "kernel_shap enumerates 2^last coalitions"
    t0 = time.time()

    D = data.load(args.data)
    net = load_model(D, args.seed)
    fit_x, Hx = data.xy(D, D.fit, 2)[0], data.xy(D, D.held)[0]
    U = np.random.default_rng(0).permutation(np.flatnonzero(((Hx > 0).sum(1) >= LAST).cpu().numpy()))[:args.n_users]
    X = Hx[torch.tensor(U, device=dev)]
    with torch.no_grad():
        t = torch.cat([mask_seen(net.score(run(net, b)), b).argmax(1) for b in X.split(BATCH)])
        v0 = torch.cat([model_val(net, b, tb) for b, tb in zip(X.split(BATCH), t.split(BATCH))])
    self_check(net, X, t, last)
    tr = None
    if {"attention", "rollout", "grad_sam", "ours"} & set(methods):
        io = mlp_io(net, fit_x)
        tr = Tracer(net, build(OURS[0], net, io, 0), fit_x, io)

    M = {}      # (method, metric) -> per-user array
    for m in methods:
        s = explain(m, net, tr, X, t, last, args.seed, fit_x)
        for K in KS:
            sel = topk_mask(s, K)
            r, v = evaluate(net, X, drop(X, cand_mask(X, sel, last)), t)
            M[m, f"del_flip@{K}"], M[m, f"del_rank@{K}"], M[m, f"del_drop@{K}"] = npy(r > 1), npy(r), npy(v0 - v)
            r, _ = evaluate(net, X, drop(X, cand_mask(X, ~sel, last)), t)
            M[m, f"ins_top1@{K}"], M[m, f"ins_rank@{K}"] = npy(r == 1), npy(r)
        print(f"{m} done, {time.time() - t0:.0f}s", flush=True)

    metrics = sorted({k for _, k in M})
    R = {"args": vars(args), "n_users": len(X), "last": last,
         "rows": {m: {k: bootstrap_ci(M[m, k]) for k in metrics} for m in methods}}
    if OURS[1] and "ours" in methods:
        R["diff_ours_minus"] = {m: {k: bootstrap_ci(M["ours", k] - M[m, k]) for k in metrics} for m in methods if m != "ours"}

    print(f"\nE4 {args.data}: {len(X)} held users, candidates = last {last} films; ranks: DEL higher = better, INS lower = better")
    cols = [f"del_flip@{K}" for K in KS] + ["del_rank@3", "del_drop@3"] + [f"ins_top1@{K}" for K in KS] + ["ins_rank@3"]
    print(f"{'method':14s}" + "".join(f"{c:>13s}" for c in cols))
    for m in methods:
        print(f"{m:14s}" + "".join(f"{R['rows'][m][c][0]:13.3f}" for c in cols))
    if "diff_ours_minus" in R:
        print("\nours - method, [95% CI]")
        for m, d in R["diff_ours_minus"].items():
            print(f"{m:14s}" + "  ".join(f"{c} {d[c][0]:+.3f} [{d[c][1]:+.3f}, {d[c][2]:+.3f}]" for c in ("del_flip@3", "ins_top1@3")))
    if "spinrec" in methods:
        R["diff_spinrec_minus"] = {m: {k: bootstrap_ci(M["spinrec", k] - M[m, k]) for k in metrics} for m in methods if m != "spinrec"}
    out = Path(__file__).resolve().parent.parent / "out" / f"items_{args.data}_s{args.seed}.json"
    out.parent.mkdir(exist_ok=True)
    if out.exists() and set(methods) < set(METHODS):    # partial run: merge into the existing json, report drift of re-run rows
        old = json.load(open(out))
        for m in methods:
            if m in old["rows"]:
                print(f"{m}: max |new - old| over metrics = {max(abs(R['rows'][m][k][0] - old['rows'][m][k][0]) for k in metrics):.2e}")
        old["rows"].update(R["rows"])
        for key in ("diff_ours_minus", "diff_spinrec_minus"):
            if key in R:
                old.setdefault(key, {}).update(R[key])
        R = old
    json.dump(R, open(out, "w"), indent=1)
    print(f"-> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
