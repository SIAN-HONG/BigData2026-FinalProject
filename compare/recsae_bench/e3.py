"""E3 (name validity) of ours vs RecSAE on RecSAE's benchmark, with evals/naming.py's stages 2-4 unchanged.

This SASRec is trained and read at the last position only, so a unit's activation for a context is taken by running
the model on that context's history itself (the user's last <= 20 items up to that point) and reading the unit at the
last position, for every unit kind alike:
  tc       our transcoder features of the MLP at the last position (sign +1, sparse)
  recsae   RecSAE's own SAE (k=8, 1024 latents, their checkpoint) on the final user vector
  recsae32 their k=32 / 2048-latent checkpoint
Naming histories come from users with no test row, test histories from the 226 test users (disjoint users).
Node choice, context picking, sizes and seeds follow naming.contexts: eligible = in the top 8 units by |IG| of >= 1% of the
test cases, 60 drawn with rng(0); naming: 10 contexts from the top 400 positions vs 10 random (one per user); test: the
top 0.5% positions vs positions below the median (one per user, at most 100 each side).
python e3.py [--shard i/n]"""
import sys

import numpy as np
import torch

from common import HERE, cases, load_model, load_sae, tensor
from bench import fit_inputs, mlp_io_last
from recircuit import data
from recircuit.circuit import Tracer
from recircuit.config import BATCH
from recircuit.dicts import build
from recircuit.model import dev, run
from evals import naming
from evals.naming import CTX, ELIGIBLE, N_NAME, N_NAME_TOP, N_NAME_USERS, N_NODES, N_TEST, TEST_TOP, TOP, save
from eval_baselines import sae_ig, states

OUT = HERE / "out_e3"
KINDS = ("tc", "recsae", "recsae32")


def prefixes(his, users):
    """Every history end with >= CTX items: (owner user, input of the last <= 20 items)."""
    own, hs = [], []
    for u in users:
        h = his[u]
        for e in range(CTX - 1, len(h)):
            own.append(u)
            hs.append(h[max(0, e - 19):e + 1])
    return np.array(own), tensor(hs)


def pick(owner, order, X, n):
    """One context (its last CTX items) per owner user, in the given order."""
    seen, o = set(), []
    for i in order.tolist():
        if owner[i] not in seen:
            seen.add(owner[i])
            o.append(X[i, -CTX:].tolist())
        if len(o) == n:
            break
    return o


@torch.no_grad()
def unit_acts(kind, X, net, tr, saes):
    out = []
    for b in X.split(BATCH):
        if kind == "tc":
            out.append(tr.capture(b).z[0].cpu())
        else:
            out.append(saes[kind][0].enc(run(net, b)).cpu())
    return torch.cat(out)


def nodes_for(kind, net, tr, saes, XU, P, H):
    (oP, XP), (oH, XH) = P, H
    if kind == "tc":
        A, mean, desc = tr.attribute(XU, "rank1")[:, tr.nE:], tr.MN[0].cpu(), lambda j: tr.describe(tr.nE + j)
    else:
        sae, MN = saes[kind]
        A, mean, desc = sae_ig(net, sae, MN, XU), MN.cpu(), lambda j: f"{kind} latent {j}"
    t = A.topk(TOP, 1).indices
    ok = torch.nonzero(torch.bincount(t.flatten(), minlength=A.shape[1]) >= ELIGIBLE * len(A))[:, 0].cpu().numpy()
    sel = [int(j) for j in np.random.default_rng(0).permutation(ok)[:N_NODES]]
    aP, aH = unit_acts(kind, XP, net, tr, saes)[:, sel], unit_acts(kind, XH, net, tr, saes)[:, sel]
    XP, XH = XP.cpu(), XH.cpu()
    nodes = []
    for c, j in enumerate(sel):
        p, h = aP[:, c] - mean[j], aH[:, c] - mean[j]
        tp, low = h.topk(max(10, int(TEST_TOP * len(h)))).indices, torch.nonzero(h <= h.median())[:, 0]
        g = torch.Generator().manual_seed(j + 7)
        tp, low = tp[torch.randperm(len(tp), generator=g)], low[torch.randperm(len(low), generator=g)]
        rnd = torch.randperm(len(p), generator=torch.Generator().manual_seed(j))[:200]
        nodes.append({"kind": kind, "k": c, "node": j, "desc": desc(j), "sign": 1, "freq": float((aH[:, c] > 0).float().mean()),
                      "name_pos": pick(oP, p.topk(min(N_NAME_TOP, len(p))).indices, XP, N_NAME),
                      "name_neg": pick(oP, rnd, XP, N_NAME),
                      "test_pos": pick(oH, tp, XH, N_TEST), "test_neg": pick(oH, low, XH, N_TEST)})
    np_, nn_ = [len(q["test_pos"]) for q in nodes], [len(q["test_neg"]) for q in nodes]
    print(f"{kind}: {len(ok)} eligible of {A.shape[1]}, {len(nodes)} nodes, naming positions {len(XP)}, test positions {len(XH)}, "
          f"positives min/median {min(np_)}/{int(np.median(np_))}, negatives min {min(nn_)}", flush=True)
    return nodes


def main():
    OUT.mkdir(exist_ok=True)
    tag = "naming_ml1m_s0_d0_rank1"
    todo = [k for k in KINDS if not (OUT / f"{tag}_ctx_{k}.json").exists()]
    if todo:
        C = cases()
        net = load_model(C.n)
        fit_x = fit_inputs(C)
        io = mlp_io_last(net, fit_x)
        tr = Tracer(net, build("tc", net, io, 0), fit_x, io)
        Hfit = states(net, fit_x)
        saes = {}
        for k, name in ((8, "recsae"), (32, "recsae32")):
            sae = load_sae(k)
            with torch.no_grad():
                saes[name] = (sae, torch.cat([sae.enc(h) for h in Hfit.split(65536)]).mean(0))
        test_users = sorted({r[0] for r in C.rows["test"]})
        others = sorted(set(C.his) - set(test_users))
        name_users = [others[i] for i in np.random.default_rng(0).permutation(len(others))[:N_NAME_USERS]]
        P, H = prefixes(C.his, name_users), prefixes(C.his, test_users)
        XU = tensor([h for _, h, _ in C.rows["test"]])
        for k in todo:
            save(OUT / f"{tag}_ctx_{k}.json", {"items": C.texts, "nodes": nodes_for(k, net, tr, saes, XU, P, H)})
        del net, tr
        torch.cuda.empty_cache()
    naming.OUT = OUT
    naming.DICTS.extend(k for k in KINDS if k not in naming.DICTS)
    sys.argv = [sys.argv[0], "ml1m", "--dict", ",".join(KINDS)] + sys.argv[1:]
    naming.main()


if __name__ == "__main__":
    main()
