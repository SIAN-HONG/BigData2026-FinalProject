"""Stage A of the path baselines (PGPR / PEARLM): export, for the E1 and E2 users of eval_baselines.py, each user's
raw ML-1M user id, the input sequence as raw movie ids (0 = padding, same left-padded layout as X) and SASRec's
top-1 (raw movie id). Stage B (path_scores.py, hopwise env) scores every history position; stage C (eval_paths.py)
turns the scores into edges and runs E1 / E2.
python export_targets.py [--users 3000]"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                    # repo root (recircuit/, evals/)

from recircuit import data                                   # noqa: E402
from recircuit.config import BATCH, LAST                      # noqa: E402
from recircuit.model import dev, load_model, mask_seen, run  # noqa: E402


def raw_ids():
    """Our item index -> raw movie id (index 0 = padding) and user index -> raw user id, as in data.ml1m."""
    d = data.ROOT / "ml1m/ml-1m"
    r = pd.read_csv(d / "ratings.dat", sep="::", engine="python", names=["u", "i", "r", "t"])
    cnt = r.i.value_counts()
    r = r[r.i.isin(cnt.index[cnt >= 5])]
    items = np.concatenate([[0], np.sort(r.i.unique())])
    users = np.array(sorted(r.u.unique()))
    return items, users


def users_e1_e2(D, n):
    """The same user draws as eval_baselines.py / evals.recon / evals.restore."""
    U1 = np.random.default_rng(0).permutation(len(D.held))[:n]
    Hx = data.xy(D, D.held)[0]
    U2 = np.random.default_rng(0).permutation(np.flatnonzero(((Hx > 0).sum(1) >= LAST).cpu().numpy()))[:n]
    return [D.held[i] for i in U1], [D.held[i] for i in U2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--users", type=int, default=3000)
    args = ap.parse_args()
    D = data.load("ml1m")
    net = load_model(D, 0)
    items, users = raw_ids()
    assert len(items) == D.n + 1 and len(users) == len(D.seqs)
    out = {}
    for name, U in zip(("E1", "E2"), users_e1_e2(D, args.users)):
        X = data.xy(D, U)[0]
        with torch.no_grad():
            t = torch.cat([mask_seen(net.score(run(net, b)), b).argmax(1) for b in X.split(BATCH)])
        Xc = X.cpu().numpy()
        out[f"{name}_user"] = users[U]
        out[f"{name}_seq"] = items[Xc]
        out[f"{name}_top1"] = items[t.cpu().numpy()]
        print(name, len(U), "users, mean history", float((Xc > 0).sum(1).mean()))
    (HERE / "out").mkdir(exist_ok=True)
    np.savez(HERE / "out" / "path_targets_ml1m.npz", **out)
    print("->", HERE / "out" / "path_targets_ml1m.npz")


if __name__ == "__main__":
    main()
