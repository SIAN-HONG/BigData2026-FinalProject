"""Circuits of SASRec at the last position. Nodes per user: [edges of layer 1 (heads x source positions) | ... | edges of
the last layer | features of layer 1 | ... | features of the last layer]; an edge is one head's attention contribution from
one source position to the last position, a feature is one dictionary feature of the MLP at the last position. Every node
has a mean (over fit users); patching sets non-kept nodes to their mean. Only paths into the last position are modelled
(edges of later layers are direct paths). Also the E2 / trace.py tools for a history with one item deleted (cut, restore)."""
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from .config import BATCH, CHUNK, IG_STEPS, N_MEAN
from .model import dev, mask_seen, mlp, run

REWRITE_TOL = 1e-2     # max |score| difference of the edge rewrite vs the model (checked on 64 users)


def val(s, t):
    """Score of item t relative to the mean score (the quantity the circuit explains)."""
    return s.gather(1, t[:, None])[:, 0] - s.mean(1)


class Tracer:
    def __init__(self, net, dic, fit_x, io):
        """net: frozen SASRec, dic: one dictionary per layer (dicts.build), fit_x: fit users' validation inputs,
        io: dicts.mlp_io(net, fit_x)."""
        self.net, self.dic, self.layers = net, dic, list(net.tf.layers)
        assert len({d.size for d in dic}) == 1, "every layer's dictionary needs the same size"
        self.nl, self.H, self.L, self.n0 = len(self.layers), net.heads, net.L, dic[0].size
        self.nE = self.nl * self.H * self.L                    # edges; then nl x n0 features
        self.n_nodes = self.nE + self.nl * self.n0
        with torch.no_grad():
            px = fit_x[torch.randperm(len(fit_x), generator=torch.Generator().manual_seed(0))[:N_MEAN].to(dev)]
            acc = [0] * self.nl

            def grab(k, C, p):
                acc[k] = acc[k] + C.sum(0)
                return C
            for b in px.split(BATCH):
                self.scores(b, attn=grab)
            self.px = px                                                                  # resample baseline pool
            self.ME = [a / len(px) for a in acc]                                          # edge means: heads x sources x d
            self.MN = [torch.cat([d.enc(q) for q in X.split(CHUNK)]).mean(0) for d, (X, _) in zip(dic, io)]   # feature means
            err = float((self.scores(px[:64], attn=lambda k, C, p: C) - self.scores(px[:64])).abs().max())
            assert err < REWRITE_TOL, f"edge rewrite differs from the model by {err}"

    def feats(self, f, k):
        """Layer k's part of a users x (nl x n0) feature tensor."""
        return f[:, k * self.n0:(k + 1) * self.n0]

    def _edges(self, k, hook):
        """Attention block of layer k with the last position's output written as a sum of per-(head, source) contributions
        C (users x heads x sources x d); hook(k, C, p) may edit them (p = attention weights, users x heads x L x L).
        Assumes the model passes attn_mask of shape (users x heads, L, L) (boolean or additive), as SASRec.forward does;
        key_padding_mask and is_causal are ignored."""
        m = self.layers[k].self_attn

        def f(x, attn_mask, key_padding_mask=None, is_causal=False):
            B, N, D = x.shape
            H, dh = self.H, D // self.H
            qkv = F.linear(x, m.in_proj_weight, m.in_proj_bias).chunk(3, -1)
            q, ke, v = [t.view(B, N, H, dh).transpose(1, 2) for t in qkv]
            am = attn_mask.view(B, H, N, N)
            s = q @ ke.transpose(-1, -2) / dh ** .5
            p = (s.masked_fill(am, -1e9) if am.dtype == torch.bool else s + am).softmax(-1)
            y = m.out_proj((p @ v).transpose(1, 2).reshape(B, N, D))
            C = torch.einsum("bhj,bhji,dhi->bhjd", p[:, :, -1], v, m.out_proj.weight.view(D, H, dh))
            last = hook(k, C, p).sum((1, 2)) + m.out_proj.bias
            return torch.cat([y[:, :-1], last[:, None]], 1)
        return f

    def scores(self, x, attn=None, mlp=None):
        """Item scores at the last position for at most BATCH users. attn(k, C, p) -> edited edge contributions of layer k;
        mlp(k, v) -> replacement MLP output of layer k for the MLP input v (users x positions x d). None = original."""
        sa = [self._edges(k, attn) for k in range(self.nl)] if attn else None
        ff = [(lambda v, k=k: mlp(k, v)) for k in range(self.nl)] if mlp else None
        return self.net.score(run(self.net, x, sa, ff))

    @torch.no_grad()
    def capture(self, x):
        """Original model, per layer: edge contributions C[k], last-position attention weights p[k] (users x heads x L)
        and features z[k]."""
        out = []
        for b in x.split(BATCH):
            C, p, z = {}, {}, {}

            def attn(k, C_, p_):
                C[k], p[k] = C_, p_[:, :, -1]
                return C_

            def ff(k, v):
                z[k] = self.dic[k].enc(v[:, -1])
                return mlp(self.layers[k], v)
            self.scores(b, attn, ff)
            out.append([[C[k] for k in range(self.nl)], [p[k] for k in range(self.nl)], [z[k] for k in range(self.nl)]])
        C, p, z = ([torch.cat([o[j][k] for o in out]) for k in range(self.nl)] for j in range(3))
        return SimpleNamespace(C=C, p=p, z=z)

    def attribute(self, x, target="rank1", alphas=None, base="mean", signed=False):
        """|IG| of every node: path from all nodes at the baseline (alpha 0) to the actual values (alpha 1), IG_STEPS midpoints.
        base: mean = node means over fit users, zero = all nodes 0, resample = one random fit user's values per user (seed 0).
        signed=True keeps the sign (positive = pushes the target up) instead of |IG|.
        target: rank1 = val of the model's top-1 item, top10 = mean score of its top 10 - mean, kl = -cross-entropy to its
        item distribution. alphas=[1.] gives gradient x (actual - mean) without the integral."""
        alphas = (np.arange(IG_STEPS) + .5) / IG_STEPS if alphas is None else alphas
        nl, out, gen = self.nl, [], torch.Generator().manual_seed(0)
        for b in x.split(BATCH):
            with torch.no_grad():
                m0 = mask_seen(self.scores(b), b)
                t, T10, p0 = m0.argmax(1), m0.topk(10, 1).indices, m0.softmax(1)
                obj = {"rank1": lambda s: val(s, t), "top10": lambda s: s.gather(1, T10).mean(1) - s.mean(1),
                       "kl": lambda s: (p0 * mask_seen(s, b).log_softmax(1)).sum(1)}[target]
                c = self.capture(b)
                if base == "mean":
                    BC, BZ = self.ME, self.MN
                elif base == "zero":
                    BC, BZ = [0 * q for q in c.C], [0 * q for q in c.z]
                else:
                    assert base == "resample", base
                    r = self.capture(self.px[torch.randint(len(self.px), (len(b),), generator=gen).to(dev)])
                    BC, BZ = r.C, r.z
            acc = [0.] * (2 * nl)
            for a in alphas:
                Cl = [(BC[k] + float(a) * (c.C[k] - BC[k])).detach().requires_grad_() for k in range(nl)]
                zl = [(BZ[k] + float(a) * (c.z[k] - BZ[k])).detach().requires_grad_() for k in range(nl)]

                def ff(k, v):
                    return torch.cat([mlp(self.layers[k], v)[:, :-1], self.dic[k].dec(zl[k])[:, None]], 1)
                s = self.scores(b, lambda k, C, p: Cl[k], ff)
                g = torch.autograd.grad(obj(s).sum(), Cl + zl)
                acc = [u + v / len(alphas) for u, v in zip(acc, g)]
            out.append(torch.cat([((c.C[k] - BC[k]) * acc[k]).sum(-1).flatten(1) for k in range(nl)]
                                 + [(c.z[k] - BZ[k]) * acc[nl + k] for k in range(nl)], 1))
            out[-1] = out[-1] if signed else out[-1].abs()
        return torch.cat(out)

    @staticmethod
    def topk(scores, K):
        """Keep mask of the K highest-scoring nodes per user."""
        return torch.zeros_like(scores, dtype=torch.bool).scatter_(1, scores.topk(K, 1).indices, True)

    @torch.no_grad()
    def run_kept(self, x, keep, frozen=False, abl="mean"):
        """Item scores with only the kept nodes (users x nodes, bool) at their actual values, all others ablated:
        abl = mean (node means over fit users), zero, or resample (one random fit user's values per user, seed 0).
        Kept features are recomputed from the patched run, or frozen=True: fixed to their values in the original run."""
        out, gen = [], torch.Generator().manual_seed(0)
        for i in range(0, len(x), BATCH):
            b, kb = x[i:i + BATCH], keep[i:i + BATCH]
            q, f = kb[:, :self.nE].view(-1, self.nl, self.H, self.L, 1), kb[:, self.nE:]
            z0 = self.capture(b).z if frozen else None
            if abl == "resample":
                r = self.capture(self.px[torch.randint(len(self.px), (len(b),), generator=gen).to(dev)])
                AC, AZ = r.C, r.z
            else:
                assert abl in ("mean", "zero"), abl
                AC, AZ = (self.ME, self.MN) if abl == "mean" else ([0.] * self.nl, [0.] * self.nl)

            def ff(k, v):
                z = z0[k] if frozen else self.dic[k].enc(v[:, -1])
                y = self.dic[k].dec(torch.where(self.feats(f, k), z, AZ[k]))
                return torch.cat([mlp(self.layers[k], v)[:, :-1], y[:, None]], 1)
            out.append(self.scores(b, lambda k, C, p: torch.where(q[:, k], C, AC[k]), ff))
        return torch.cat(out)

    def describe(self, i, x=None, titles=None):
        """Node i as text: "L1 H0 <- <title of the source item>" (or "<- pos j") / "L2 F762"."""
        if i < self.nE:
            li, r = divmod(i, self.H * self.L)
            h, pos = divmod(r, self.L)
            return f"L{li + 1} H{h} <- " + (titles[int(x[pos])] if x is not None and titles else f"pos {pos}")
        li, j = divmod(i - self.nE, self.n0)
        return f"L{li + 1} F{j}"


# ---------- deleted histories (E2, trace.py)
def cut(x, p):
    """x with the item at position p (one per user) removed; earlier items move one step right, a pad enters at 0."""
    pos = torch.arange(x.shape[1], device=x.device)[None]
    return torch.where(pos <= p[:, None], F.pad(x, (1, 0))[:, :-1], x)


def own_edges(tr, p):
    """Mask over all nodes: the edges from source position p (the deleted item), every layer and head."""
    e = (torch.arange(tr.L, device=p.device)[None] == p[:, None])[:, None, None].expand(-1, tr.nl, tr.H, -1).flatten(1)
    return torch.cat([e, torch.zeros(len(p), tr.n_nodes - tr.nE, dtype=torch.bool, device=p.device)], 1)


@torch.no_grad()
def pick_deletion(tr, x, t, last, mode="max", gen=None):
    """Position to delete per user among the last `last` items: max = the one whose deletion lowers val(t) most,
    random = any (gen: a seeded generator on the device)."""
    L = x.shape[1]
    if mode == "random":
        return L - last + torch.randint(last, (len(x),), device=x.device, generator=gen)
    out = []
    for b, tb in zip(x.split(BATCH), t.split(BATCH)):
        d = torch.stack([val(tr.scores(cut(b, torch.full_like(tb, L - last + j))), tb) for j in range(last)], 1)
        out.append(L - last + d.argmin(1))
    return torch.cat(out)


@torch.no_grad()
def restore(tr, x, p, keep, t):
    """val(t) per user for the deleted history cut(x, p) with the kept nodes (node layout of the intact history x) at their
    intact values: kept edges by source item (positions realigned; the deleted item's own edges come back from nothing),
    kept features at the last position (the dictionary's error term stays the deleted run's). Other nodes: deleted run."""
    out, pos = [], torch.arange(x.shape[1], device=x.device)[None]
    for i in range(0, len(x), BATCH):
        b, pb, kb, tb = x[i:i + BATCH], p[i:i + BATCH], keep[i:i + BATCH], t[i:i + BATCH]
        q, f = kb[:, :tr.nE].view(-1, tr.nl, tr.H, tr.L, 1), kb[:, tr.nE:]
        c = tr.capture(b)
        idx = torch.where(pos < pb[:, None], pos + 1, pos)[:, None, :, None]      # intact position -> deleted-run position
        gone = (pos == pb[:, None])[:, None, :, None]

        def attn(k, C, _):
            moved = torch.where(gone, 0., C.gather(2, idx.expand(-1, tr.H, -1, C.shape[-1])))
            e = torch.where(q[:, k], c.C[k], moved)
            e[:, :, 0] += C[:, :, 0]      # deleted-run position 0 (the new pad) has no intact counterpart
            return e

        def ff(k, v):
            d, z = tr.dic[k], tr.dic[k].enc(v[:, -1])
            y = mlp(tr.layers[k], v)
            y[:, -1] += d.dec(torch.where(tr.feats(f, k), c.z[k], z)) - d.dec(z)
            return y
        out.append(val(tr.scores(cut(b, pb), attn, ff), tb))
    return torch.cat(out)


if __name__ == "__main__":    # self-check: python -m recircuit.circuit ml1m
    import sys

    from . import data
    from .dicts import build, mlp_io
    from .model import load_model
    D = data.load(sys.argv[1] if len(sys.argv) > 1 else "ml1m")
    net, fit_x, x = load_model(D), data.xy(D, D.fit, 2)[0], data.xy(D, D.held[:BATCH])[0]
    io = mlp_io(net, fit_x)
    with torch.no_grad():
        s = net.score(run(net, x))
    for kind in ("pca", "neurons"):
        tr = Tracer(net, build(kind, net, io), fit_x, io)
        with torch.no_grad():
            same = tr.scores(x, attn=lambda k, C, p: C, mlp=lambda k, v: tr.dic[k].dec(tr.dic[k].enc(v)))
        keep = torch.ones(len(x), tr.n_nodes, dtype=torch.bool, device=dev)
        errs = [float((q - s).abs().max()) for q in (same, tr.run_kept(x, keep), tr.run_kept(x, keep, frozen=True))]
        print(kind, "max |score - model| (hooks, run_kept all, frozen):", errs)
        assert max(errs) < 1e-3
        for abl in ("mean", "zero", "resample"):
            assert (tr.run_kept(x, keep, abl=abl) - s).abs().max() < 1e-3      # everything kept = the model
            assert (tr.run_kept(x, ~keep, abl=abl) - s).abs().max() > 1        # nothing kept changes the scores
        for base in ("mean", "zero", "resample"):
            assert tr.attribute(x[:8], base=base).shape == keep[:8].shape
    print("ok")
