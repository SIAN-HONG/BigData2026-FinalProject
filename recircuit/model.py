"""SASRec (pre-LN transformer, full softmax over items), padding helpers, loading a trained checkpoint, hooked forward.

Backbone contract (what circuit.Tracer and dicts.py rely on; another sequential recommender must provide the same):
- net(x): left-padded item ids (users x L, 0 = padding) -> user state at every position; net.score(h) -> item scores;
  net.L (max history length), net.heads.
- net.tf.layers: nn.TransformerEncoderLayer-like blocks (norm_first) whose attention block is self._sa_block(x, attn_mask,
  key_padding_mask, is_causal) with self_attn.in_proj_weight / in_proj_bias / out_proj, called with a boolean (or additive)
  attn_mask of shape (users x heads, L, L) and no key_padding_mask; MLP block self._ff_block(x) = linear2(activation(linear1(x)))
  (dropout is off in eval mode). run() swaps these two blocks per layer.
- every layer's dictionary has the same number of features (circuit.Tracer asserts it)."""
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import MODEL

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT = Path(__file__).resolve().parent.parent / "ckpt"
torch.backends.mha.set_fastpath_enabled(False)   # the fused path skips _sa_block / _ff_block, so hooks would not run


class SASRec(nn.Module):
    def __init__(self, n, L, **kw):
        """n items, max length L; kw overrides config.MODEL (d, layers, heads, drop)."""
        super().__init__()
        c = {**MODEL, **kw}
        d, self.L, self.heads = c["d"], L, c["heads"]
        self.item, self.pos = nn.Embedding(n + 1, d, padding_idx=0), nn.Embedding(L, d)
        nn.init.normal_(self.item.weight, std=0.02)
        enc = nn.TransformerEncoderLayer(d, c["heads"], 4 * d, c["drop"], "gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, c["layers"], enable_nested_tensor=False)
        self.ln, self.drop = nn.LayerNorm(d), nn.Dropout(c["drop"])

    def forward(self, x):  # left-padded item ids (0 = padding) -> user state at every position
        N = x.shape[1]
        causal = torch.triu(torch.ones(N, N, dtype=torch.bool, device=x.device), 1)
        eye = torch.eye(N, dtype=torch.bool, device=x.device)[None]
        mask = (causal[None] | (x == 0)[:, None, :]) & ~eye        # a position always sees itself
        h = self.drop(self.item(x) + self.pos.weight[:N])
        return self.ln(self.tf(h, mask=mask.repeat_interleave(self.heads, 0)))

    def score(self, h):
        return h @ self.item.weight.T


def mlp(layer, x):
    """The original MLP of one encoder layer (eval mode), callable while layer._ff_block is hooked."""
    return layer.linear2(layer.activation(layer.linear1(x)))


def run(net, x, sa=None, ff=None):
    """User state at the last position with per-layer replacements of the attention block sa[li](x, mask, kpm, is_causal)
    and the MLP block ff[li](mlp input) (None, or a None entry = original)."""
    layers = list(net.tf.layers)
    sa, ff = sa or [None] * len(layers), ff or [None] * len(layers)
    assert len(sa) == len(ff) == len(layers), (len(sa), len(ff), len(layers))
    try:
        for li, a, f in zip(layers, sa, ff):
            if a:
                li._sa_block = a
            if f:
                li._ff_block = f
        return net(x)[:, -1]
    finally:
        for li in layers:
            li.__dict__.pop("_sa_block", None)
            li.__dict__.pop("_ff_block", None)


def pad(seqs, L):
    """Left-pad (and cut to the last L items) -> LongTensor users x L on the device."""
    out = np.zeros((len(seqs), L), np.int64)
    for k, s in enumerate(seqs):
        s = s[-L:]
        out[k, L - len(s):] = s
    return torch.tensor(out, device=dev)


def mask_seen(s, x):
    """Scores with the history items and the padding item set to -1e9 (not recommendable)."""
    return s.scatter(1, x, -1e9).index_fill(1, torch.tensor([0], device=s.device), -1e9)


def ckpt_name(name, seed, d=None):
    """ckpt file stem; d = a non-default width (train.py --d) gets its own file."""
    return f"{name}_s{seed}" if d in (None, MODEL["d"]) else f"{name}_d{d}_s{seed}"


def load_model(D, seed=0, d=None):
    """Frozen SASRec from ckpt/sasrec_<ckpt_name>.pt (train.py writes it); the width is read from the file."""
    f = CKPT / f"sasrec_{ckpt_name(D.name, seed, d)}.pt"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: run `python train.py {D.name} --seed {seed}{f' --d {d}' if d else ''}` first")
    sd = torch.load(f, map_location=dev)
    net = SASRec(D.n, D.L, d=sd["item.weight"].shape[1]).to(dev)
    net.load_state_dict(sd)
    net.tag = f"{ckpt_name(D.name, seed, d)}_{hashlib.md5(f.read_bytes()).hexdigest()[:8]}"  # dictionary cache; a retrained model misses it
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval()
