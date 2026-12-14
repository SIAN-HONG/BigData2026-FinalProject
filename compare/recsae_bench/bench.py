"""Ours vs RecSAE on RecSAE's own benchmark: their data (ML_1MTOPK), their trained SASRec, their trained SAEs.

Cases: the 2,874 test rows (226 users), history = the 20 items before the row (ReChorus).
Our dictionaries / means: fit inputs = up to 50 train-row histories per user (all 6,032 users, like RecSAE's SAE),
MLP input / output at the last position only (the only user vector of this model); dictionary config = config.DICT.
Rows (K kept units per case):
  tc_ig        ours: transcoder features + attention edges ranked by IG from the mean
  neurons_ig   our ranking on raw MLP neurons (reference)
  recsae_act   RecSAE's SAE (their checkpoint, k=8, 1024 latents) on the final user vector, latents by activation
  recsae_ig    same SAE, latents by IG from the mean latent vector (our ranking rule on their units)
  recsae32_*   their k=32 / 2048-latent checkpoint (the repo script's config)
  loo          leave-one-out item influence -> edges (what TRACE reduces to on our model)
  rand_items   random order of history positions -> edges (floor)
Metrics: RecSAE's own (test NDCG@10 / HR@10, full ranking with ReChorus' mask) with only the K units kept (others at
their mean) and with every unit kept (full replacement), E1 (top-10 overlap, rank-1 kept) and E2 (recovery after deleting
the most important of the last 12 items, K = 16 / 32; E2_not_last: the most important of the last 12 except the
most recent one) of the deck, 95% bootstrap CIs resampling users (cases of one user move together).
python bench.py"""
import json
import time

import numpy as np
import torch

from common import OUT, FIT_PER_USER, cases, load_model, load_sae, ndcg_hr, tensor
from recircuit import rank
from recircuit.circuit import Tracer, cut, own_edges, pick_deletion, restore, val
from recircuit.config import BATCH, K_LIST, LAST
from recircuit.dicts import build
from recircuit.metrics import bootstrap_ci
from recircuit.model import dev, mask_seen, mlp, run
from evals.recon import measure, stat
from eval_baselines import loo_scores, sae_ig, states


def by_user(uid, cols):
    """Cluster bootstrap input: per-user sums of the case columns plus the case count (resample users, not cases;
    the 2,874 test cases come from 226 users)."""
    u, inv = np.unique(uid, return_inverse=True)
    d = np.zeros((len(u), len(cols) + 1))
    for j, c in enumerate(cols):
        np.add.at(d[:, j], inv, c)
    np.add.at(d[:, -1], inv, 1.)
    return d


def fit_inputs(C):
    g = np.random.default_rng(0)
    by_user = {}
    for u, h, _ in C.rows["train"]:
        if len(h):
            by_user.setdefault(u, []).append(h)
    hs = []
    for u in sorted(by_user):
        q = by_user[u]
        hs += [q[j] for j in sorted(g.choice(len(q), min(FIT_PER_USER, len(q)), replace=False))]
    return tensor(hs)


@torch.no_grad()
def pick_not_last(tr, x, t, last=LAST):
    """pick_deletion's max rule among the last `last` items except the most recent one (the query item itself, whose
    own residual stream is not a circuit node, so no circuit can restore it)."""
    L, out = x.shape[1], []
    for b, tb in zip(x.split(BATCH), t.split(BATCH)):
        d = torch.stack([val(tr.scores(cut(b, torch.full_like(tb, L - last + j))), tb) for j in range(last - 1)], 1)
        out.append(L - last + d.argmin(1))
    return torch.cat(out)


def mlp_io_last(net, X):
    """(MLP input, MLP output) at the last position of every input, per layer."""
    layers = list(net.tf.layers)
    io = [[] for _ in layers]
    for b in X.split(BATCH):
        def grab(k):
            def f(x):
                y = mlp(layers[k], x)
                io[k].append((x[:, -1], y[:, -1]))
                return y
            return f
        run(net, b, ff=[grab(k) for k in range(len(layers))])
    return [tuple(torch.cat(t) for t in zip(*q)) for q in io]


def main():
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    OUT.mkdir(exist_ok=True)
    C = cases()
    net = load_model(C.n)
    fit_x = fit_inputs(C)
    io = mlp_io_last(net, fit_x)
    log(f"fit inputs {len(fit_x)}, test cases {len(C.rows['test'])}")
    trs = {"tc": Tracer(net, build("tc", net, io, 0), fit_x, io), "neurons": Tracer(net, build("neurons", net, io, 0), fit_x, io)}
    with torch.no_grad():
        Hfit = states(net, fit_x)
    saes = {}
    for k, tag in ((8, "recsae"), (32, "recsae32")):
        sae = load_sae(k)
        with torch.no_grad():
            Z = torch.cat([sae.enc(h) for h in Hfit.split(65536)])
            fvu = float((sae.dec(Z[:50000]) - Hfit[:50000]).pow(2).sum() / (Hfit[:50000] - Hfit[:50000].mean(0)).pow(2).sum())
        saes[tag] = (sae, Z.mean(0))
        log(f"{tag}: {sae.size} latents, k={k}, FVU on fit states {fvu:.4f}, alive {int((Z > 0).any(0).sum())}")

    rows_all = C.rows["test"]
    uid1 = np.array([r[0] for r in rows_all])
    X1 = tensor([h for _, h, _ in rows_all])
    keep2 = [j for j, (_, h, _) in enumerate(rows_all) if len(h) >= LAST]
    X2 = X1[torch.tensor(keep2, device=dev)]
    uid2 = np.array([rows_all[j][0] for j in keep2])
    R = {"cfg": dict(cases=len(X1), e2_cases=len(X2), users=len({r[0] for r in rows_all}), K=K_LIST, fit=len(fit_x)),
         "native": {}, "E1": {}, "E2": {}}
    tr = trs["tc"]

    def item_rows(X):
        loo = loo_scores(net, X)
        g = torch.Generator(device=dev).manual_seed(0)
        rnd = torch.where(X > 0, torch.rand(X.shape, generator=g, device=dev), torch.full_like(loo, -1.))
        return {"tc_ig": (tr, rank.ig(tr, X, "rank1")), "neurons_ig": (trs["neurons"], rank.ig(trs["neurons"], X, "rank1")),
                "loo": (tr, rank.from_items(tr, loo)), "rand_items": (tr, rank.from_items(tr, rnd))}

    # ---- native metric + E1 on all test cases
    PC = {}
    X = X1
    with torch.no_grad():
        s0 = torch.cat([net.score(run(net, b)) for b in X.split(BATCH)])
    R["native"]["sasrec"] = ndcg_hr(s0, C, rows_all)
    rows = item_rows(X)
    for r, (t, s) in rows.items():
        with torch.no_grad():
            ref = measure(s0, t.run_kept(X, torch.zeros(len(X), t.n_nodes, dtype=torch.bool, device=dev)), X)
        R["E1"][r] = {m: [] for m in ("top10", "rank1", "kl", "share")}
        R["native"][r] = []
        for K in K_LIST:
            sk = t.run_kept(X, t.topk(s, min(K, t.n_nodes)))   # neurons: 84 units in all
            st = stat(measure(s0, sk, X), ref)
            for m in st:
                R["E1"][r][m].append(float(st[m]))
            R["native"][r].append(ndcg_hr(sk, C, rows_all))
            PC[r, K] = ndcg_hr(sk, C, rows_all, per_case=True)
        if r in ("tc_ig", "neurons_ig"):
            R["native"][r + "_all_units"] = ndcg_hr(t.run_kept(X, torch.ones(len(X), t.n_nodes, dtype=torch.bool, device=dev)), C, rows_all)
    h1 = states(net, X)
    for tag, (sae, MN) in saes.items():
        z1 = sae.enc(h1)
        with torch.no_grad():
            sref = measure(s0, net.score(sae.dec(MN.expand_as(z1))), X)
            R["native"][tag + "_all_units"] = ndcg_hr(net.score(sae.dec(z1)), C, rows_all)
        for name, s in ((f"{tag}_act", (z1 - MN).abs()), (f"{tag}_ig", sae_ig(net, sae, MN, X))):
            R["E1"][name] = {m: [] for m in ("top10", "rank1", "kl", "share")}
            R["native"][name] = []
            for K in K_LIST:
                w = Tracer.topk(s, K)
                with torch.no_grad():
                    sk = net.score(sae.dec(torch.where(w, z1, MN)))
                st = stat(measure(s0, sk, X), sref)
                for m in st:
                    R["E1"][name][m].append(float(st[m]))
                R["native"][name].append(ndcg_hr(sk, C, rows_all))
                PC[name, K] = ndcg_hr(sk, C, rows_all, per_case=True)
    R["native_diff_tc_ig_minus"] = {      # paired bootstrap over test cases, NDCG@10 points x 100
        f"{r}|{K}": bootstrap_ci(by_user(uid1, [PC["tc_ig", K], PC[r, K]]), lambda m: 100 * (m[0] - m[1]) / m[2])
        for r in dict.fromkeys(a for a, _ in PC) if r != "tc_ig" for K in K_LIST}
    log("native + E1 done")

    # ---- E2 (K = 16, 32)
    X, k2 = X2, [16, 32]
    rows = item_rows(X)
    with torch.no_grad():
        t = torch.cat([mask_seen(tr.scores(b), b).argmax(1) for b in X.split(BATCH)])
        s0 = torch.cat([val(tr.scores(b), tb) for b, tb in zip(X.split(BATCH), t.split(BATCH))])
    sae_ig_X = {tag: sae_ig(net, sae, MN, X) for tag, (sae, MN) in saes.items()}
    for variant, p in (("E2", pick_deletion(tr, X, t, LAST, "max")), ("E2_not_last", pick_not_last(tr, X, t))):
        with torch.no_grad():
            Xd = torch.cat([cut(b, pb) for b, pb in zip(X.split(BATCH), p.split(BATCH))])
            sd = torch.cat([val(tr.scores(b), tb) for b, tb in zip(Xd.split(BATCH), t.split(BATCH))])
        refgap = (s0 - sd).abs().cpu().double().numpy()
        R[variant + "_deleted_last_share"] = float((p == X.shape[1] - 1).float().mean())
        rec = lambda g: bootstrap_ci(by_user(uid2, [refgap, g.cpu().double().numpy()]), lambda m: 1 - m[1] / m[0])
        gaps = {}
        for r, (trr, s) in rows.items():
            own = own_edges(trr, p)
            for K in k2:
                w = trr.topk(s, K)
                gaps[r, K] = ((s0 - restore(trr, X, p, w, t)).abs(), (s0 - restore(trr, X, p, w & ~own, t)).abs())
            if r == "tc_ig":     # every unit restored: how much the circuit can bring back at all
                a = torch.ones_like(s, dtype=torch.bool)
                R[variant + "_tc_all_units"] = rec((s0 - restore(trr, X, p, a, t)).abs())
        hi, hd = states(net, X), states(net, Xd)
        for tag, (sae, MN) in saes.items():
            zi, zd = sae.enc(hi), sae.enc(hd)
            for name, s in ((f"{tag}_act", (zi - MN).abs()), (f"{tag}_ig", sae_ig_X[tag])):
                for K in k2:
                    w = Tracer.topk(s, K)
                    with torch.no_grad():
                        g = (s0 - val(net.score(hd + sae.dec(torch.where(w, zi, zd)) - sae.dec(zd)), t)).abs()
                    gaps[name, K] = (g, g)
        names = list(dict.fromkeys(r for r, _ in gaps))
        R[variant] = {r: {"with_own": [rec(gaps[r, K][0]) for K in k2], "without_own": [rec(gaps[r, K][1]) for K in k2]}
                      for r in names}
        R[variant + "_diff_tc_ig_minus"] = {
            f"{r}|{K}": bootstrap_ci(by_user(uid2, [refgap, gaps["tc_ig", K][0].cpu().double().numpy(),
                                                    gaps[r, K][0].cpu().double().numpy()]), lambda m: (m[2] - m[1]) / m[0])
            for r in names if r != "tc_ig" for K in k2}
    log("E2 done")

    i16 = K_LIST.index(16)
    print(f"\nRecSAE benchmark: {R['cfg']}")
    print(f"native NDCG@10 / HR@10: SASRec {R['native']['sasrec'][0]:.4f} / {R['native']['sasrec'][1]:.4f}; all units kept: "
          + ", ".join(f"{k[:-10]} {v[0]:.4f}" for k, v in R["native"].items() if k.endswith("_all_units")))
    print("native NDCG@10 with K kept units, K =", K_LIST)
    for r, v in R["native"].items():
        if isinstance(v, list) and r != "sasrec":
            print(f"  {r:13s} " + " ".join(f"{x[0]:.4f}" for x in v))
    print("native NDCG@10 x 100, ours minus row [95% CI], K =", K_LIST)
    for r in dict.fromkeys(k.split("|")[0] for k in R["native_diff_tc_ig_minus"]):
        print(f"  {r:13s} " + "  ".join("{:+.2f} [{:+.2f},{:+.2f}]".format(*R["native_diff_tc_ig_minus"][f"{r}|{K}"]) for K in K_LIST))
    print("E1 top-10 overlap, K =", K_LIST)
    for r, v in R["E1"].items():
        print(f"  {r:13s} " + " ".join(f"{x:.3f}" for x in v["top10"]) + f"   K=16 rank1 {v['rank1'][i16]:.3f}")
    for variant in ("E2", "E2_not_last"):
        print(f"{variant} recovery (with own [95% CI] / without own), K = {k2}; deleted item is the last one in "
              f"{100 * R[variant + '_deleted_last_share']:.0f}% of cases; ours with every unit restored "
              f"{R[variant + '_tc_all_units'][0]:.3f}")
        for r, v in R[variant].items():
            print(f"  {r:13s} " + "  ".join(f"{a[0]:.3f} [{a[1]:.3f},{a[2]:.3f}] / {b[0]:.3f}"
                                            for a, b in zip(v["with_own"], v["without_own"])))
        print(f"{variant} ours minus row:")
        for k, v in R[variant + "_diff_tc_ig_minus"].items():
            print(f"  {k:16s} {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]")
    json.dump(R, open(OUT / "bench.json", "w"), indent=1)
    log(f"-> {OUT / 'bench.json'}")


if __name__ == "__main__":
    main()
