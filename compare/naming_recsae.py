"""E3 (name validity) for RecSAE's units, with the group's evals/naming.py protocol unchanged.

Units: the latents of the RecSAE-style TopK SAE on SASRec's final user state, trained exactly as in eval_baselines.py
(same data, config and seed). Stage 1 is redone here for those latents with naming.py's rules:
  * eligible = in held users' top-8 latents for >= 1% of the E1 users, ranked by |IG| from the mean latent vector
    (sae_ig, the same IG rule the group uses for its own dictionaries); 60 eligible latents drawn with rng(0)
  * the activation at a position = the latent at that position's user state (every position with >= 5 items)
  * naming / test contexts, sign (+1: sparse), cache layout: as in naming.contexts
Stages 2-4 (naming LLM, blind judge, AUC) are naming.main itself, with outputs in compare/out.
python naming_recsae.py [--shard i/n] [naming.py options]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                    # repo root (recircuit/, evals/)
sys.path.insert(1, str(HERE))

from recircuit import data                                    # noqa: E402
from recircuit.config import BATCH, CHUNK, N_USERS            # noqa: E402
from recircuit.model import dev, load_model                  # noqa: E402
from evals import naming                                      # noqa: E402
from evals.naming import CTX, ELIGIBLE, N_NAME, N_NAME_TOP, N_NAME_USERS, N_NODES, N_TEST, TEST_TOP, TOP, pick, save  # noqa: E402
from eval_baselines import SAE_CFG, sae_ig, train_state_sae   # noqa: E402

OUT = HERE / "out"
KIND = "recsae"


@torch.no_grad()
def acts(net, sae, X, cols):
    """Positions (user, pos) with >= CTX items up to pos, and latents cols of the SAE on the user state there."""
    ok = (X > 0).cumsum(1) >= CTX
    w = torch.nonzero(ok).cpu()
    A = []
    for b, ob in zip(X.split(BATCH), ok.split(BATCH)):
        h = net(b)[ob]
        A.append(torch.cat([sae.enc(q)[:, cols] for q in h.split(CHUNK)]).cpu())
    return torch.cat(A), w


def contexts(D, net, fit_x):
    torch.manual_seed(0)
    with torch.no_grad():
        Hfit = torch.cat([net(b)[b > 0] for b in fit_x.split(BATCH)])
    sae = train_state_sae(Hfit, SAE_CFG)
    with torch.no_grad():
        MN = torch.cat([sae.enc(h) for h in Hfit.split(65536)]).mean(0)
    rg = np.random.default_rng(0)
    XH = data.xy(D, D.held)[0]
    XU = XH[torch.tensor(np.random.default_rng(0).permutation(len(XH))[:N_USERS], device=dev)]   # E1's users
    A = sae_ig(net, sae, MN, XU)
    t = A.topk(TOP, 1).indices
    ok = torch.nonzero(torch.bincount(t.flatten(), minlength=A.shape[1]) >= ELIGIBLE * len(A))[:, 0].cpu().numpy()
    sel = [int(j) for j in rg.permutation(ok)[:N_NODES]]
    XP = fit_x[torch.randperm(len(fit_x), generator=torch.Generator().manual_seed(0))[:N_NAME_USERS].to(dev)]
    (aP, wP), (aH, wH) = acts(net, sae, XP, sel), acts(net, sae, XH, sel)
    XP, XH, mean = XP.cpu(), XH.cpu(), MN.cpu()
    nodes = []
    for c, j in enumerate(sel):
        p, h = aP[:, c] - mean[j], aH[:, c] - mean[j]
        tp, low = h.topk(max(10, int(TEST_TOP * len(h)))).indices, torch.nonzero(h <= h.median())[:, 0]
        g = torch.Generator().manual_seed(j + 7)
        tp, low = tp[torch.randperm(len(tp), generator=g)], low[torch.randperm(len(low), generator=g)]
        rnd = torch.randperm(len(p), generator=torch.Generator().manual_seed(j))[:200]
        nodes.append({"kind": KIND, "k": c, "node": j, "desc": f"RecSAE latent {j}", "sign": 1,
                      "freq": float((aH[:, c] > 0).float().mean()),
                      "name_pos": pick(wP, p.topk(min(N_NAME_TOP, len(p))).indices, XP, N_NAME),
                      "name_neg": pick(wP, rnd, XP, N_NAME),
                      "test_pos": pick(wH, tp, XH, N_TEST), "test_neg": pick(wH, low, XH, N_TEST)})
    np_, nn_ = [len(q["test_pos"]) for q in nodes], [len(q["test_neg"]) for q in nodes]
    print(f"{KIND}: {len(ok)} eligible of {sae.size}, {len(nodes)} nodes, naming positions {len(wP)}, test positions "
          f"{len(wH)}, positives min/median {min(np_)}/{int(np.median(np_))}, negatives min {min(nn_)}", flush=True)
    return nodes


def main():
    OUT.mkdir(exist_ok=True)
    f = OUT / f"naming_ml1m_s0_d0_rank1_ctx_{KIND}.json"
    if not f.exists():
        D = data.load("ml1m")
        net = load_model(D, 0)
        fit_x = data.xy(D, D.fit, 2)[0]
        save(f, {"items": D.texts, "nodes": contexts(D, net, fit_x)})
        del net
        torch.cuda.empty_cache()
        print("stage 1 done ->", f, flush=True)
    naming.OUT = OUT
    naming.DICTS.append(KIND)
    sys.argv = [sys.argv[0], "ml1m", "--dict", KIND] + sys.argv[1:]
    naming.main()


if __name__ == "__main__":
    main()
