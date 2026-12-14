"""E1 / E2 of the deck for two outside methods, on the SAME SASRec, users and protocol as code/evals (ML-1M only).

Rows (K = number of kept units):
  ours        tc_ig, tc_edges_only          recomputed with the group's code (sanity: must equal code/out JSONs)
  trace       TRACE (RecSys '26) push-out explanation of the top-1 -> item scores -> attention edges (rank.from_items)
  loo         leave-one-out occlusion of each history item (TRACE's own position-influence score) -> edges
  recsae_act  RecSAE-style TopK SAE on the final user state, latents ranked by activation (as in the RecSAE paper)
  recsae_ig   same SAE, latents ranked by IG from the mean (our ranking rule, applied to RecSAE's units)

TRACE runs through its own BeamSearchExplainer (baselines/TRACE) with the settings of our reproduction run.
Item rows keep the K highest edges (every layer x head of a position counts separately), features never kept.
RecSAE rows patch the final user state: h = dec(z with non-kept latents at their mean) (E1) or
h_deleted + dec(z_d with kept latents at intact values) - dec(z_d) (E2), the same rules as our features.
python eval_baselines.py [--k 4,8,16,32,64,128] [--users 3000]"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                    # repo root (recircuit/, evals/)
BASELINES = Path(__import__("os").environ.get("RECCIRCUIT_BASELINES", HERE.parents[1] / "baselines"))  # external repos (README)
sys.path.insert(1, str(BASELINES / "TRACE"))

from recircuit import data, rank                                          # noqa: E402
from recircuit.circuit import Tracer, cut, own_edges, pick_deletion, restore, val   # noqa: E402
from recircuit.config import BATCH, LAST, OURS                            # noqa: E402
from recircuit.dicts import build, mlp_io                                 # noqa: E402
from recircuit.metrics import bootstrap_ci                                # noqa: E402
from recircuit.model import dev, load_model, mask_seen, run               # noqa: E402
from evals.recon import measure, stat                                     # noqa: E402

OUT = HERE / "out"
import os; os.environ.setdefault("CF_DISABLE_AMP", "1")
SAE_CFG = dict(k=8, scale=16, steps=8000, bs=2048, lr=1e-3, dead_after=300, seed=0)   # RecSAE paper: k=8, 16 x d latents


# ---------------------------------------------------------------- TRACE
class TraceAdapter(torch.nn.Module):
    """Our SASRec behind the black-box interface TRACE's beam explainer uses (predict, item_emb)."""

    def __init__(self, net, n):
        super().__init__()
        self.net, self.num_items, self.item_emb, self.pos_emb, self.hidden_dim = net, n, net.item, net.pos, net.item.weight.shape[1]

    @torch.no_grad()
    def predict(self, x):
        return self.net.score(run(self.net, x))


def margin(s, t):
    """TRACE push-out margin for top-1 t: best other item - score of t (scores already masked)."""
    o = s.scatter(1, t[:, None], -1e9)
    return o.max(1).values - s.gather(1, t[:, None])[:, 0]


@torch.no_grad()
def loo_scores(net, X):
    """|margin change| when each history item is replaced by padding in place (TRACE's 'influence' positions)."""
    out = []
    for b in X.split(BATCH):
        s0 = mask_seen(net.score(run(net, b)), b)
        t = s0.argmax(1)
        m0, S = margin(s0, t), torch.full(b.shape, -1., device=dev)
        for j in range(b.shape[1]):
            ok = b[:, j] > 0
            if not ok.any():
                continue
            bj = b.clone()
            bj[:, j] = 0
            sj = net.score(run(net, bj)).scatter(1, b, -1e9).index_fill(1, torch.tensor([0], device=dev), -1e9)
            S[:, j] = torch.where(ok, (m0 - margin(sj, t)).abs(), -1.)
        out.append(S)
    return torch.cat(out)


def trace_scores(net, n, X, loo, log):
    """TRACE push-out of each user's top-1: edited positions first, then the rest by loo influence."""
    from explainers.beam_explainer import BeamSearchExplainer
    from explainers.base import RankConstraint
    ex = BeamSearchExplainer(model=TraceAdapter(net, n), num_items=n, beam_width=5, k_context=6, k_target_nn=3, k_local_nn=3,
                             candidate_strategy="pacer_lite", position_strategy="influence", position_top_m=5,
                             pacer_shortlist_size=12, max_edits=5, query_budget=10000, device=str(dev))
    with torch.no_grad():
        t = torch.cat([mask_seen(net.score(run(net, b)), b).argmax(1) for b in X.split(BATCH)]).tolist()
    S = loo / (loo.max(1, keepdim=True).values + 1e-9)          # in [0, 1], pads stay < 0
    stats = dict(valid=0, edits=[], queries=[])
    allitems = list(range(1, n + 1))
    for u in range(len(X)):
        seq = X[u].tolist()
        pos = [p for p, i in enumerate(seq) if i]
        seen = set(seq)
        pool = [i for i in allitems if i not in seen]
        cf, info = ex.explain(seq, t[u], pos, dict.fromkeys(pos, pool), rank_constraint=RankConstraint.push_out(t[u], 1))
        stats["queries"].append(info.get("queries_used", 0))
        if cf is not None and info.get("valid"):
            ed = [p for p in pos if cf[p] != seq[p]]
            stats["valid"] += 1
            stats["edits"].append(len(ed))
            S[u, ed] += 2.
        if u % 500 == 0:
            log(f"  trace {u}/{len(X)}")
    stats = dict(validity=stats["valid"] / len(X), hamming=float(np.mean(stats["edits"])) if stats["edits"] else None,
                 queries=float(np.mean(stats["queries"])))
    return S, stats


# ---------------------------------------------------------------- RecSAE-style SAE on the final user state
class StateSAE:
    """TopK SAE (RecSAE architecture: tied init, unit-norm decoder, pre-encoder decoder bias, AuxK) on h = SASRec output."""

    def __init__(self, E, be, D, bd, k):
        self.E, self.be, self.D, self.bd, self.k, self.size = E, be, D, bd, k, len(E)

    def enc(self, h):
        v, i = ((h - self.bd) @ self.E.T + self.be).relu().topk(self.k, -1)
        return torch.zeros(*h.shape[:-1], self.size, device=h.device).scatter_(-1, i, v)

    def dec(self, z):
        return z @ self.D + self.bd


def train_state_sae(H, c):
    torch.manual_seed(c["seed"])
    d, m, k = H.shape[1], H.shape[1] * c["scale"], c["k"]
    E = (torch.rand(m, d, device=dev) * 2 - 1).mul_(d ** -.5).requires_grad_()   # nn.Linear default range
    D = F.normalize(E.detach().clone(), dim=1).requires_grad_()
    be, bd = torch.zeros(m, device=dev, requires_grad=True), H.mean(0).clone().requires_grad_()
    opt, last = torch.optim.Adam([E, be, D, bd], c["lr"]), torch.zeros(m, device=dev)
    tv = (H - H.mean(0)).pow(2).sum(1).mean()
    for step in range(c["steps"]):
        for g in opt.param_groups:
            g["lr"] = c["lr"] * min(1, (c["steps"] - step) / (.2 * c["steps"]))
        x = H[torch.randint(len(H), (c["bs"],), device=dev)]
        a = ((x - bd) @ E.T + be).relu()
        v, i = a.topk(k, 1)
        e = torch.zeros_like(a).scatter_(1, i, v) @ D + bd - x
        loss = e.pow(2).sum(1).mean() / tv
        last += 1
        last[i[v > 0].unique()] = 0
        dead = last > c["dead_after"]
        if dead.any():
            ka = min(d // 2, int(dead.sum()))
            vv, ii = a.masked_fill(~dead, -1e9).topk(ka, 1)
            eh = torch.zeros_like(a).scatter_(1, ii, vv.relu()) @ D
            loss = loss + min(int(dead.sum()) / (d // 2), 1.) * (eh + e.detach()).pow(2).sum(1).mean() / tv
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            D.copy_(F.normalize(D, dim=1))
    for p in (E, be, D, bd):
        p.requires_grad_(False)
    return StateSAE(E, be, D, bd, k)


@torch.no_grad()
def states(net, x):
    return torch.cat([run(net, b) for b in x.split(BATCH)])


def sae_ig(net, sae, MN, X, steps=10):
    """|IG| of each latent for val(top-1), from the mean latent vector to the actual one (10 midpoints)."""
    out = []
    for b in X.split(BATCH):
        with torch.no_grad():
            h = run(net, b)
            t = mask_seen(net.score(h), b).argmax(1)
            z = sae.enc(h)
        g = 0.
        for a in (np.arange(steps) + .5) / steps:
            za = (MN + float(a) * (z - MN)).requires_grad_()
            g = g + torch.autograd.grad(val(net.score(sae.dec(za)), t).sum(), za)[0] / steps
        out.append(((z - MN) * g).abs())
    return torch.cat(out)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", default="4,8,16,32,64,128")
    ap.add_argument("--users", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0, help="model seed (ckpt/sasrec_ml1m_s<seed>.pt); also the RecSAE-style SAE seed")
    args = ap.parse_args()
    ks, t0 = [int(k) for k in args.k.split(",")], time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    OUT.mkdir(exist_ok=True)
    SAE_CFG["seed"] = args.seed
    has_trace = (BASELINES / "TRACE").exists()       # external repo; without it the trace row is skipped

    D = data.load("ml1m")
    net = load_model(D, args.seed)
    fit_x = data.xy(D, D.fit, 2)[0]
    io = mlp_io(net, fit_x)
    tr = Tracer(net, build(OURS[0], net, io, 0), fit_x, io)

    # same users as evals.recon / evals.restore
    U1 = np.random.default_rng(0).permutation(len(D.held))[:args.users]
    X1 = data.xy(D, [D.held[i] for i in U1])[0]
    Hx = data.xy(D, D.held)[0]
    U2 = np.random.default_rng(0).permutation(np.flatnonzero(((Hx > 0).sum(1) >= LAST).cpu().numpy()))[:args.users]
    X2 = Hx[torch.tensor(U2, device=dev)]

    # RecSAE-style SAE on final user states of fit users (every non-pad position)
    with torch.no_grad():
        Hfit = torch.cat([net(b)[b > 0] for b in fit_x.split(BATCH)])
    sae = train_state_sae(Hfit, SAE_CFG)
    with torch.no_grad():
        Zf = torch.cat([sae.enc(h) for h in Hfit.split(65536)])
        MN = Zf.mean(0)
        hh = Hfit[:50000]
        fvu = float((sae.dec(sae.enc(hh)) - hh).pow(2).sum() / (hh - hh.mean(0)).pow(2).sum())
        alive = int((Zf > 0).any(0).sum())
    log(f"state SAE: {sae.size} latents, k={sae.k}, FVU {fvu:.4f}, alive {alive}")

    R = {"cfg": dict(seed=args.seed, trace=has_trace, users=args.users, K=ks, sae=SAE_CFG, sae_fvu=fvu, sae_alive=alive), "E1": {}, "E2": {}}
    item_rows = {}
    for name, X in (("E1", X1), ("E2", X2)):
        loo = loo_scores(net, X)
        log(f"{name}: loo done")
        if has_trace:
            tsc, tst = trace_scores(net, D.n, X, loo, log)
            R[f"trace_stats_{name}"] = tst
            log(f"{name}: trace done {tst}")
        ours = rank.ig(tr, X, "rank1")
        item_rows[name] = {"tc_ig": ours, "tc_edges_only": rank.only(tr, ours, "edges"),
                           **({"trace": rank.from_items(tr, tsc)} if has_trace else {}), "loo": rank.from_items(tr, loo)}

    # ---- E1
    X = X1
    with torch.no_grad():
        s0 = torch.cat([net.score(run(net, b)) for b in X.split(BATCH)])
        keep0 = torch.zeros(len(X), tr.n_nodes, dtype=torch.bool, device=dev)
        ref = measure(s0, tr.run_kept(X, keep0), X)
    P = {}
    for r, s in item_rows["E1"].items():
        R["E1"][r] = {m: [] for m in ("top10", "rank1", "kl", "share")}
        for K in ks:
            v = measure(s0, tr.run_kept(X, tr.topk(s, K)), X)
            P[r, K] = v["top10"]
            st = stat(v, ref)
            for m in st:
                R["E1"][r][m].append(float(st[m]))
    h1 = states(net, X)
    z1 = sae.enc(h1)
    with torch.no_grad():
        sref = measure(s0, net.score(sae.dec(MN.expand_as(z1))), X)
    R["E1_recsae_nothing"] = {m: float(sref[m].mean()) for m in ("top10", "rank1", "kl")}
    with torch.no_grad():
        sall = stat(measure(s0, net.score(sae.dec(z1)), X), sref)
    R["E1_recsae_all"] = {m: float(v) for m, v in sall.items()}
    for r, s in (("recsae_act", (z1 - MN).abs()), ("recsae_ig", sae_ig(net, sae, MN, X))):
        R["E1"][r] = {m: [] for m in ("top10", "rank1", "kl", "share")}
        for K in ks:
            w = Tracer.topk(s, K)
            with torch.no_grad():
                v = measure(s0, net.score(sae.dec(torch.where(w, z1, MN))), X)
                P[r, K] = v["top10"]
                st = stat(v, sref)
            for m in st:
                R["E1"][r][m].append(float(st[m]))
    R["E1_diff_tc_ig_minus"] = {f"{r}|{K}": bootstrap_ci(np.stack([P["tc_ig", K], P[r, K]], 1), lambda q: q[0] - q[1])
                                for r in R["E1"] if r != "tc_ig" for K in ks}      # paired, top-10 overlap
    log("E1 done")

    # ---- E2 (K = 16, 32)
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
    for r, s in item_rows["E2"].items():
        for K in k2:
            w = tr.topk(s, K)
            gaps[r, K] = ((s0 - restore(tr, X, p, w, t)).abs(), (s0 - restore(tr, X, p, w & ~own, t)).abs())
    hi, hd = states(net, X), states(net, Xd)
    zi, zd = sae.enc(hi), sae.enc(hd)
    for r, s in (("recsae_act", (zi - MN).abs()), ("recsae_ig", sae_ig(net, sae, MN, X))):
        for K in k2:
            w = Tracer.topk(s, K)
            with torch.no_grad():
                h = hd + sae.dec(torch.where(w, zi, zd)) - sae.dec(zd)
                g = (s0 - val(net.score(h), t)).abs()
            gaps[r, K] = (g, g)        # latents carry no position, so there are no "own edges" to remove
    R["E2"] = {r: {"with_own": [rec(gaps[r, K][0]) for K in k2], "without_own": [rec(gaps[r, K][1]) for K in k2]}
               for r in dict.fromkeys(r for r, _ in gaps)}
    R["E2_diff_tc_ig_minus"] = {
        f"{r}|{K}": bootstrap_ci(np.stack([refgap, gaps["tc_ig", K][0].cpu().double().numpy(),
                                           gaps[r, K][0].cpu().double().numpy()], 1), lambda m: (m[2] - m[1]) / m[0])
        for r in R["E2"] if r != "tc_ig" for K in k2}
    log("E2 done")

    i16 = ks.index(16)
    print("\nE1 ML-1M, top-10 overlap / rank-1 kept / KL / share at K =", ks)
    for r, v in R["E1"].items():
        print(f"  {r:14s} top10 " + " ".join(f"{x:.3f}" for x in v["top10"]) + f"   K=16: r1 {v['rank1'][i16]:.3f} kl {v['kl'][i16]:.3f}")
    print("\nE2 ML-1M recovery (with own / without own), K =", k2)
    for r, v in R["E2"].items():
        print(f"  {r:14s} " + "  ".join(f"{a[0]:.3f} [{a[1]:.3f},{a[2]:.3f}] / {b[0]:.3f}" for a, b in zip(v["with_own"], v["without_own"])))
    json.dump(R, open(OUT / f"baselines_ml1m_s{args.seed}.json", "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
