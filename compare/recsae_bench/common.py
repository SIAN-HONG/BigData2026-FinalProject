"""RecSAE's own benchmark (ML_1MTOPK, ReChorus SASRec 1 layer x 1 head, history 20, global time split) in our
framework: data cases as ReChorus builds them, their trained SASRec converted into our SASRec class, their trained SAE.

ReChorus SASRec -> ours: post-LN encoder layer (norm_first=False), ReLU MLP of width 64, no output projection
(out_proj = identity), no final LayerNorm, right padding with positions counted from the most recent item. With our
left padding to L = 20, column c holds the item whose ReChorus position is L - c, so pos.weight[c] = p_embeddings[L - c].
Only the last position is a user vector in this model (ReChorus trains and scores the last one only)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                 # repo root
BASELINES = Path(__import__("os").environ.get("RECCIRCUIT_BASELINES", ROOT.parent / "baselines"))
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(HERE.parent))

from recircuit import dicts                                   # noqa: E402
from recircuit.model import SASRec, dev, pad                  # noqa: E402
from eval_baselines import StateSAE                           # noqa: E402

RS = BASELINES / "RecSAE"
DATA = RS / "data" / "MovieLens_1M" / "ML_1MTOPK"
M_SAS = RS / "model/SASRec/SASRec__ML_1MTOPK__0__lr=0.0001__l2=1e-06__emb_size=64__num_layers=1__num_heads=1.pt"
M_SAE = {k: RS / ("model/SASRec_SAE/SASRec_SAE__ML_1MTOPK__0__lr=0.0001__l2=1e-06__emb_size=64__num_layers=1__num_heads=1"
                  f"__sae_lr=5e-05__sae_k={k}__sae_scale_size={s}__batch_size=16.pt") for k, s in ((8, 16), (32, 32))}
OUT = HERE / "out"
L = 20
FIT_PER_USER = 50          # train-row histories per user for dictionaries / means (last-position MLP io)

dicts.CKPT = OUT           # our dictionaries for this model are cached here, not in the group's ckpt/


def cases():
    """ReChorus SeqReader: rows of train / dev / test sorted by (time, user) -> each row's history = the user's earlier
    items (last 20). Returns a namespace with per-phase (user, history list, target), the user histories, the clicked
    sets ReChorus masks at test time (train | dev | test items of the user), titles / texts and n (items, 0 = padding)."""
    df = {p: pd.read_csv(DATA / f"{p}.csv", sep="\t")[["user_id", "item_id", "time"]] for p in ("train", "dev", "test")}
    for p, d in df.items():
        d["phase"] = p
    a = pd.concat(df.values(), ignore_index=True).sort_values(["time", "user_id"], kind="mergesort")
    his, rows = {}, {p: [] for p in df}
    for u, i, ph in zip(a.user_id, a.item_id, a.phase):
        h = his.setdefault(int(u), [])
        rows[ph].append((int(u), h[-L:].copy(), int(i)))
        h.append(int(i))
    clicked = {u: set(h) for u, h in his.items()}
    meta = pd.read_csv(DATA / "item_meta_all_info.csv", sep="\t").set_index("item_id")
    n = int(a.item_id.max())
    titles, texts = [""] * (n + 1), [""] * (n + 1)
    for i, r in meta.iterrows():
        if 0 < i <= n:
            titles[i] = r.title
            texts[i] = f"{r.title} [{'/'.join(sorted(r.genres.split('|')))}]"
    return SimpleNamespace(rows=rows, his=his, clicked=clicked, n=n, titles=titles, texts=texts)


class BenchSASRec(SASRec):
    """Our SASRec class with ReChorus' layer layout (see the module docstring)."""

    def __init__(self, n):
        super().__init__(n, L, d=64, layers=1, heads=1, drop=0.)
        enc = nn.TransformerEncoderLayer(64, 1, 64, 0., "relu", batch_first=True, norm_first=False)
        self.tf = nn.TransformerEncoder(enc, 1, enable_nested_tensor=False)
        self.ln = nn.Identity()


def load_model(n):
    sd = torch.load(M_SAS, map_location="cpu", weights_only=False)
    net = BenchSASRec(n)
    p = "transformer_block.0."
    a = p + "masked_attn_head."
    li = net.tf.layers[0]
    with torch.no_grad():
        net.item.weight.copy_(sd["i_embeddings.weight"])
        net.pos.weight.copy_(sd["p_embeddings.weight"][L - torch.arange(L)])
        li.self_attn.in_proj_weight.copy_(torch.cat([sd[a + f"{x}_linear.weight"] for x in "qkv"]))
        li.self_attn.in_proj_bias.copy_(torch.cat([sd[a + f"{x}_linear.bias"] for x in "qkv"]))
        li.self_attn.out_proj.weight.copy_(torch.eye(64))
        li.self_attn.out_proj.bias.zero_()
        for ours, theirs in (("linear1", "linear1"), ("linear2", "linear2"), ("norm1", "layer_norm1"), ("norm2", "layer_norm2")):
            getattr(li, ours).weight.copy_(sd[p + theirs + ".weight"])
            getattr(li, ours).bias.copy_(sd[p + theirs + ".bias"])
    net = net.to(dev).eval()
    for q in net.parameters():
        q.requires_grad_(False)
    net.tag = "ml1mtopk_rechorus"
    return net


def load_sae(k=8):
    sd = torch.load(M_SAE[k], map_location=dev, weights_only=False)
    s = "sae_module."
    return StateSAE(sd[s + "encoder.weight"], sd[s + "encoder.bias"], sd[s + "W_dec"], sd[s + "b_dec"], k)


def tensor(hists):
    return pad([h if len(h) else [0] for h in hists], L)


@torch.no_grad()
def ndcg_hr(S, C, rows, k=10, per_case=False):
    """ReChorus full ranking: every item the user clicked in any phase is masked except the target; rank = number of
    items scoring >= the target (ties count against it, as ReChorus' evaluate_method)."""
    t = torch.tensor([r[2] for r in rows], device=S.device)
    st = S.gather(1, t[:, None])
    m = torch.zeros_like(S, dtype=torch.bool)
    for j, (u, _, _) in enumerate(rows):
        m[j, list(C.clicked[u])] = True
    m[:, 0] = True
    S = S.masked_fill(m, -float("inf"))
    rank = (S >= st).sum(1)                       # the target is masked, so rank 0 = first
    hit = rank < k
    nd = hit / torch.log2(rank.float() + 2)
    if per_case:
        return nd.cpu().double().numpy()
    return float(nd.mean()), float(hit.float().mean())
