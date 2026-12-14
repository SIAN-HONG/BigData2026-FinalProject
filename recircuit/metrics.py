"""Metrics shared by train.py and the evals: NDCG@k and a paired bootstrap CI."""
import numpy as np
import torch


def ndcg(s, x, y, k=10):
    """Per-user NDCG@k of target y from scores s (users x items); items in x (history) and the padding item 0 are not
    candidates (a full-length history has no 0 in x, so item 0 must be masked explicitly)."""
    s = s.scatter(1, x, -1e9).index_fill(1, torch.tensor([0], device=s.device), -1e9)
    r = (s > s.gather(1, y[:, None])).sum(1)
    return torch.where(r < k, 1 / torch.log2(r.float() + 2), torch.zeros_like(r.float()))


def bootstrap_ci(d, stat=None, B=1000, seed=0):
    """[value, 2.5%, 97.5%] of a per-user quantity, resampling users (paired: one weight vector for all columns).
    d: users (mean) or users x columns; stat(m) turns the weighted column means m into the value, e.g. a share or a difference."""
    d = np.asarray(d, np.float64)
    stat = stat or (lambda m: m)
    W = np.random.default_rng(seed).multinomial(len(d), np.ones(len(d)) / len(d), B) / len(d)
    return [float(stat(d.mean(0)))] + np.percentile([stat(w @ d) for w in W], [2.5, 97.5]).tolist()


if __name__ == "__main__":
    s = torch.tensor([[0., 3, 2, 1]])
    assert float(ndcg(s, torch.tensor([[0, 1]]), torch.tensor([2]))) == 1.0       # item 1 seen -> item 2 is first
    assert abs(float(ndcg(s, torch.tensor([[0, 0]]), torch.tensor([2]))) - 1 / np.log2(3)) < 1e-6
    s0 = torch.tensor([[5., -1, -2, -3]])                                          # padding item 0 scores highest
    assert float(ndcg(s0, torch.tensor([[1, 3]]), torch.tensor([2]))) == 1.0       # full history (no 0): 0 not a candidate
    v, lo, hi = bootstrap_ci(np.r_[np.zeros(500), np.ones(500)])
    assert v == .5 and lo < .5 < hi
    print("ok")
