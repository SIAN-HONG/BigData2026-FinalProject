"""Per-layer dictionaries of the MLPs. Common interface: enc(mlp_in) -> z, dec(z) -> mlp_out, size, sparse.
tc = transcoder (ours, MLP input -> MLP output); baselines: sae (same architecture, MLP output -> output),
saestd (standard TopK SAE with AuxK, Gao et al. 2024), pca (64 components, exact), neurons (256 hidden units, exact),
random (random rotation of the MLP output; control for naming only).
Trained dictionaries are cached in ckpt/dicts/ as {"cls", "cfg": config.DICT, "state": one state per layer}."""
import torch
import torch.nn.functional as F

from . import config
from .config import BATCH
from .model import CKPT, dev, mlp, run

KINDS = ("tc", "sae", "saestd", "pca", "neurons", "random")
TRAINED = ("tc", "sae", "saestd")


class TopK:
    """tc / sae / saestd: z = top-k relu of ((u - mi) / si - bd) @ E.T + b, dec(z) = (z @ D + bd) * so + mo;
    u = MLP input (src "in", tc) or MLP output (src "out", sae and saestd)."""
    sparse = True

    def __init__(self, layer, src, k, E, b, bd, D, mi, si, mo, so):
        self.layer, self.src, self.k, self.E, self.b, self.bd = layer, src, k, E, b, bd
        self.D, self.mi, self.si, self.mo, self.so, self.size = D, mi, si, mo, so, len(E)

    def enc(self, x):
        u = mlp(self.layer, x) if self.src == "out" else x
        v, i = (((u - self.mi) / self.si - self.bd) @ self.E.T + self.b).topk(self.k, -1)
        return torch.zeros(*u.shape[:-1], self.size, device=u.device).scatter_(-1, i, v.relu())

    def dec(self, z):
        return (z @ self.D + self.bd) * self.so + self.mo

    def state(self):
        return {a: v for a, v in vars(self).items() if a not in ("layer", "size")}


class Basis:
    """pca / random: z = (MLP output - mean) @ V for an orthonormal V (exact)."""
    sparse = False

    def __init__(self, layer, V, mu):
        self.layer, self.V, self.mu, self.size = layer, V, mu, V.shape[1]

    def enc(self, x):
        return (mlp(self.layer, x) - self.mu) @ self.V

    def dec(self, z):
        return z @ self.V.T + self.mu


class Neurons:
    """The MLP's own hidden units (exact)."""
    sparse = False

    def __init__(self, layer):
        self.layer, self.size = layer, layer.linear1.out_features

    def enc(self, x):
        return self.layer.activation(self.layer.linear1(x))

    def dec(self, z):
        return self.layer.linear2(z)


@torch.no_grad()
def mlp_io(net, fit_x):
    """Per layer (MLP inputs after LayerNorm, MLP outputs) at all non-pad positions of fit_x (fit users' validation inputs)."""
    layers = list(net.tf.layers)
    io = [[] for _ in layers]
    for b in fit_x.split(BATCH):
        m = b > 0

        def grab(k):
            def f(x):
                y = mlp(layers[k], x)
                io[k].append((x[m], y[m]))
                return y
            return f
        run(net, b, ff=[grab(k) for k in range(len(layers))])
    return [tuple(torch.cat(t) for t in zip(*q)) for q in io]


def norm(X):
    """Centre and scale to unit mean squared norm per dimension -> (mean, scale)."""
    mu = X.mean(0)
    return mu, (X - mu).pow(2).mean().sqrt()


def train_tc(X, Y, seed):
    """Transcoder X -> Y (sae: X = Y). Mean squared error in units of Y's scale, Adam with the last 20% decaying to 0."""
    size, k, steps, bs, lr = (config.DICT[q] for q in ("size", "topk", "steps", "bs", "lr"))
    torch.manual_seed(seed)
    D = F.normalize(torch.randn(size, X.shape[1], device=dev), dim=1).requires_grad_()    # D drawn before E as in the original runs
    E = F.normalize(torch.randn(size, X.shape[1], device=dev), dim=1).requires_grad_()
    b = torch.zeros(size, device=dev, requires_grad=True)
    (mi, si), (mo, so) = norm(X), norm(Y)
    t = TopK(None, "in", k, E, b, torch.zeros(X.shape[1], device=dev), D, mi, si, mo, so)
    opt = torch.optim.Adam([E, D, b], lr)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (steps - step) / (.2 * steps))
        i = torch.randint(len(X), (bs,), device=dev)
        loss = (t.dec(t.enc(X[i])) - Y[i]).pow(2).mean() / so ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    for p in (E, D, b):
        p.requires_grad_(False)
    return t


def train_saestd(Y, seed, dead_after=300):
    """TopK SAE on the normalised MLP output with decoder bias, unit-norm decoder rows and the AuxK loss on dead features
    (dead = not active for dead_after steps)."""
    size, k, steps, bs, lr = (config.DICT[q] for q in ("size", "topk", "steps", "bs", "lr"))
    mo, so = norm(Y)
    X = (Y - mo) / so
    torch.manual_seed(seed)
    D = F.normalize(torch.randn(size, X.shape[1]), dim=1).to(dev).requires_grad_()     # drawn on the CPU as in the original runs
    E = D.detach().clone().requires_grad_()
    be = torch.zeros(size, device=dev, requires_grad=True)
    bd = torch.zeros(X.shape[1], device=dev, requires_grad=True)
    opt = torch.optim.Adam([D, E, be, bd], lr)
    last = torch.zeros(size, device=dev)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (steps - step) / (0.2 * steps))
        x = X[torch.randint(len(X), (bs,), device=dev)]
        a = (x - bd) @ E.T + be
        v, i = a.topk(k, 1)
        xh = torch.zeros_like(a).scatter_(1, i, v.relu()) @ D + bd
        loss = (x - xh).pow(2).mean()
        last += 1
        last[i[v > 0].unique()] = 0
        dead = last > dead_after
        if dead.any():
            vv, ii = a.masked_fill(~dead, -1e9).topk(min(2 * k, int(dead.sum())), 1)
            loss = loss + ((x - xh).detach() - torch.zeros_like(a).scatter_(1, ii, vv.relu()) @ D).pow(2).mean() / 32
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            D.copy_(F.normalize(D, dim=1))
    for p in (D, E, be, bd):
        p.requires_grad_(False)
    return TopK(None, "out", k, E, be, bd, D, mo, so, mo, so)


def make(kind, layer, k, X, Y, seed):
    if kind == "tc":
        t = train_tc(X, Y, seed)
    elif kind == "sae":
        t = train_tc(Y, Y, seed)
        t.src = "out"
    elif kind == "saestd":
        t = train_saestd(Y, seed)
    elif kind == "pca":
        return Basis(layer, torch.linalg.eigh(torch.cov(Y.T))[1].flip(1), Y.mean(0))
    elif kind == "neurons":
        return Neurons(layer)
    elif kind == "random":    # generator 1 + layer for seed 0, as in the original runs
        g = torch.Generator().manual_seed(1 + k + 2 * seed)
        return Basis(layer, torch.linalg.qr(torch.randn(Y.shape[1], Y.shape[1], generator=g))[0].to(dev), Y.mean(0))
    else:
        raise ValueError(f"unknown dictionary {kind}, one of {KINDS}")
    t.layer = layer
    return t


CLASSES = {"TopK": TopK}     # classes a cache file may name
N_FVU = 50000                # positions for the printed FVU


def build(kind, net, io, seed=0):
    """Dictionaries for every layer (io = mlp_io(...)); trained ones are cached in
    ckpt/dicts/<data>_s<model seed>_<kind>_d<seed>.pt (train.py deletes them when it retrains that model)."""
    layers = list(net.tf.layers)
    path = CKPT / "dicts" / f"{net.tag}_{kind}_d{seed}.pt" if kind in TRAINED and hasattr(net, "tag") else None
    if path and path.exists():
        c = torch.load(path, map_location=dev)
        if c["cfg"] != config.DICT:
            raise RuntimeError(f"config.DICT changed since {path} was trained; delete it")
        dic = [CLASSES[c["cls"]](li, **s) for li, s in zip(layers, c["state"])]
    else:
        dic = [make(kind, li, k, X, Y, seed) for k, (li, (X, Y)) in enumerate(zip(layers, io))]
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"cls": type(dic[0]).__name__, "cfg": config.DICT, "state": [d.state() for d in dic]}, path)
    with torch.no_grad():
        for k, (d, (X, Y)) in enumerate(zip(dic, io)):
            X, Y = X[:N_FVU], Y[:N_FVU]
            z = d.enc(X)
            fvu = float((Y - d.dec(z)).pow(2).sum() / (Y - Y.mean(0)).pow(2).sum())
            alive = f", alive {int((z > 0).any(0).sum())}" if d.sparse else ""
            print(f"{kind} layer {k + 1}: {d.size} features, FVU {fvu:.4f}{alive}", flush=True)
    return dic
