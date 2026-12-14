"""Node rankings: per-user node scores shaped like Tracer.attribute() (higher = keep first).
ig is ours; grad, size, attn_weight, random are outside baselines; edges_only / features_only are ablations of ours.
random has no scores of its own: draw() turns ours' top-K into a random keep mask with the same counts.
Add a ranking: a function (tr, x, target) -> users x tr.n_nodes scores, plus one line in NAMES and in scores().
An item-level explainer (users x L scores of the history items) becomes node scores with from_items()."""
import torch

from .model import dev

NAMES = ("ig", "grad", "size", "attn_weight", "random", "edges_only", "features_only")


def ig(tr, x, target="rank1", base="mean"):
    """Ours: integrated gradients from the baseline, default the mean (circuit.Tracer.attribute)."""
    return tr.attribute(x, target, base=base)


def grad(tr, x, target="rank1"):
    """Gradient x (actual - mean) at the actual point, no integral."""
    return tr.attribute(x, target, alphas=[1.])


def size(tr, x, target=None):
    """Edges: ||C - mean||; features: |z - mean| x norm of the feature's decoder output."""
    c = tr.capture(x)
    with torch.no_grad():
        dn = [(d.dec(torch.eye(d.size, device=dev)) - d.dec(torch.zeros(1, d.size, device=dev))).norm(dim=-1)
              for d in tr.dic]
        return torch.cat([(c.C[k] - tr.ME[k]).norm(dim=-1).flatten(1) for k in range(tr.nl)]
                         + [(c.z[k] - tr.MN[k]).abs() * dn[k] for k in range(tr.nl)], 1)


def attn_weight(tr, x, target=None):
    """Edges by attention weight; features never chosen."""
    c = tr.capture(x)
    return torch.cat([p.flatten(1) for p in c.p] + [torch.full((len(x), tr.n_nodes - tr.nE), -1., device=dev)], 1)


def only(tr, s, part):
    """Ablation of ours: rank only the edges or only the features (the other part is never kept)."""
    assert part in ("edges", "features"), part
    s = s.clone()
    s[:, slice(tr.nE, None) if part == "edges" else slice(0, tr.nE)] = -1
    return s


def from_items(tr, s):
    """Item-level scores (users x L, one per history position) -> node scores: every edge from position j (all layers
    and heads) gets s[:, j]; features get -1 (never kept)."""
    e = s[:, None, None].expand(-1, tr.nl, tr.H, -1).flatten(1)
    return torch.cat([e, torch.full((len(s), tr.n_nodes - tr.nE), -1., device=s.device)], 1)


def scores(name, tr, x, target, ours):
    """Node scores of ranking `name` for users x; ours = ig(tr, x, target), computed once by the caller.
    random returns ours (its keep mask: draw(tr.topk(ours, K), *eligible(tr, x), gen, tr.nE))."""
    if name in ("ig", "random"):
        return ours
    if name in ("edges_only", "features_only"):
        return only(tr, ours, name[:-5])
    return {"grad": grad, "size": size, "attn_weight": attn_weight}[name](tr, x, target)


def eligible(tr, x):
    """(vis, act): edges random may draw (users x nE: non-pad sources) and features (sparse dictionaries: z > 0)."""
    vis = (x > 0)[:, None, None].expand(-1, tr.nl, tr.H, -1).flatten(1)
    z = torch.cat(tr.capture(x).z, 1)
    return vis, z > 0 if tr.dic[0].sparse else torch.ones_like(z, dtype=torch.bool)


def draw(w, vis, act, gen, nE):
    """Random keep mask with, per user, as many edges (from vis) and features (from act) as the keep mask w.
    gen: a seeded torch.Generator on the device; edges are drawn before features."""
    def order(ok):    # random rank of every node per user, eligible ones first
        return torch.where(ok, torch.rand(ok.shape, device=dev, generator=gen), -1.).argsort(1, descending=True).argsort(1)
    e = (order(vis) < w[:, :nE].sum(1, keepdim=True)) & vis
    f = (order(act) < w[:, nE:].sum(1, keepdim=True)) & act
    return torch.cat([e, f], 1)
