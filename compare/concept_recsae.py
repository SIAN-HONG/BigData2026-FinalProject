"""Concept AUC (evals/concept.py M1 protocol, coarse genre labels) for the RecSAE-style SAE latents on the final user state.
python compare/concept_recsae.py --seed 0   -> compare/out/concept_recsae_ml1m_s<seed>.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from recircuit import config, data                      # noqa: E402
from recircuit.model import dev, load_model, mask_seen  # noqa: E402
from evals.concept import MIN_ACTIVE, MIN_POS, N_USERS, auc, labels   # noqa: E402
import eval_baselines as eb                              # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
D = data.load("ml1m"); net = load_model(D, a.seed)
eb.SAE_CFG["seed"] = a.seed
fit_x = data.xy(D, D.fit, 2)[0]
with torch.no_grad():
    Hfit = torch.cat([net(b)[b > 0] for b in fit_x.split(eb.BATCH)])
sae = eb.train_state_sae(Hfit, eb.SAE_CFG)
U = np.random.default_rng(0).permutation(len(D.held))[:N_USERS]
x = data.xy(D, [D.held[i] for i in U])[0]
with torch.no_grad():
    h = eb.states(net, x); top1 = mask_seen(net.score(h), x).argmax(1).cpu().numpy()
    Z = sae.enc(h).cpu().numpy()
gen = labels(D, "ml1m", False)
G = sorted({g for i in top1 for g in gen[i] if g})
Y = np.array([[g in gen[i] for g in G] for i in top1])
keep = (Y.sum(0) >= MIN_POS) & (Y.sum(0) <= len(Y) - MIN_POS); Y = Y[:, keep]
Z = Z[:, (Z != 0).mean(0) >= MIN_ACTIVE]
A = np.arange(len(Y)) < len(Y) // 2
aA, aB = auc(Z[A], Y[A]), auc(Z[~A], Y[~A])
R = {"seed": a.seed, "labels": int(keep.sum()), "units": Z.shape[1],
     "M1_recovery": round(float(aB[aA.argmax(0), np.arange(Y.shape[1])].mean()) * 100, 1),
     "M2_purity": round(float(auc(Z, Y).max(1).mean()) * 100, 1)}
print(R)
json.dump(R, open(HERE / "out" / f"concept_recsae_ml1m_s{a.seed}.json", "w"))
