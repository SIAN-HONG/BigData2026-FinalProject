"""Train SASRec: python train.py ml1m [--seed 0] -> ckpt/sasrec_ml1m_s0.pt. Next-item loss at every position, best
validation NDCG@10 (all users' second-to-last item) kept; prints the held users' test NDCG@10 and the popularity baseline.
A new model invalidates what was derived from the old one: its cached dictionaries ckpt/dicts/<data>_s<seed>_* are deleted;
E3's caches out/naming_<data>_s<seed>_* must be deleted by hand (they may hold finished LLM results)."""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from recircuit import data
from recircuit.config import LR, N_VALID, TRAIN
from recircuit.metrics import ndcg
from recircuit.model import CKPT, SASRec, ckpt_name, dev, pad

OUT = Path(__file__).resolve().parent / "out"
EVAL_BS = 512     # users per NDCG pass


@torch.no_grad()
def ndcg_of(net, x, y):
    net.eval()
    return float(torch.cat([ndcg(net.score(net(a)[:, -1]), a, b)
                            for a, b in zip(x.split(EVAL_BS), y.split(EVAL_BS))]).mean())


def train(D, seed, bs, epochs, every, patience, d=None):
    torch.manual_seed(seed)
    X = pad([s[:-2] for s in D.seqs if len(s) > 3], D.L + 1)          # inputs X[:, :-1], next items X[:, 1:]
    vx, vy = data.xy(D, torch.randperm(len(D.seqs), generator=torch.Generator().manual_seed(2))[:N_VALID].tolist(), 2)
    net = SASRec(D.n, D.L, **({"d": d} if d else {})).to(dev)
    opt = torch.optim.Adam(net.parameters(), LR)
    best, bad, state = -1, 0, None
    for ep in range(epochs):
        net.train()
        for i in torch.randperm(len(X), device=dev).split(bs):
            x, y = X[i, :-1], X[i, 1:]
            m = (x > 0) & (y > 0)
            lg = net.score(net(x)[m])
            lg[:, 0] = -1e9
            loss = F.cross_entropy(lg, y[m])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (ep + 1) % every == 0 or ep == epochs - 1:
            v = ndcg_of(net, vx, vy)
            print(f"epoch {ep + 1} loss {loss.item():.3f} valid NDCG@10 {v:.4f}", flush=True)
            if v > best:
                best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    net.load_state_dict(state)
    return net.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", choices=list(data.DATASETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, help="model width (default config.MODEL); a non-default width gets its own ckpt file")
    args = ap.parse_args()
    D = data.load(args.data)
    print(f"{args.data}: {len(D.seqs)} users, {D.n} items, L {D.L}, {len(D.fit)} fit / {len(D.held)} held users", flush=True)
    net = train(D, args.seed, **TRAIN[D.family], d=args.d)
    CKPT.mkdir(exist_ok=True)
    tag = ckpt_name(args.data, args.seed, args.d)
    torch.save(net.state_dict(), CKPT / f"sasrec_{tag}.pt")
    for f in (CKPT / "dicts").glob(f"{tag}_*.pt"):     # dictionaries of the old model
        f.unlink()
        print(f"deleted {f}")
    if any(OUT.glob(f"naming_{tag}_*")):
        print(f"note: delete out/naming_{tag}_* (E3 caches of the old model) before running E3 again")
    tx, ty = data.xy(D, D.held)
    pop = torch.bincount(torch.tensor(np.concatenate([s[:-2] for s in D.seqs])), minlength=D.n + 1).float().to(dev)
    p = float(torch.cat([ndcg(pop.expand(len(x), -1), x, y) for x, y in zip(tx.split(EVAL_BS), ty.split(EVAL_BS))]).mean())
    print(f"held users' test NDCG@10: SASRec {ndcg_of(net, tx, ty):.4f}, popularity {p:.4f}")


if __name__ == "__main__":
    main()
