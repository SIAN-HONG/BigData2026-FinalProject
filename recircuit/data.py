"""Datasets: MovieLens-1M and four Amazon Reviews 2023 categories -> item sequences, titles, categories, fit/held split.

Loader contract: DATASETS maps a name to (family, source); LOADERS[family](name) returns (seqs, titles, cats, texts, L):
  seqs   list of int arrays, one per user, item ids 1..n in time order;
  titles, cats, texts   lists of n + 1 strings (index 0 = padding, ""); texts = what the E3 LLMs read for an item;
  L      max history length of the model.
The family also picks config.TRAIN[family] and evals.naming.WORDS[family]. A new Amazon category = one DATASETS line
(family "amazon", source = the category's file name); a new format = a new loader + a TRAIN and a WORDS entry.
Amazon cache (written on first load from the raw files of download.sh): data/<name>/items.json = {"titles": [...],
"cats": [category path per item], "info": {...}}, then data/<name>/seqs.npz = it (all users' item ids, concatenated, int32)
+ st (start index of each user); seqs.npz is written last, so its presence marks a complete cache."""
import collections
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from .config import MAX_HELD
from .model import dev, pad

ROOT = Path(__file__).resolve().parent.parent / "data"
DATASETS = {"ml1m": ("ml1m", "MovieLens-1M"),       # name -> (family, source); Amazon source = Amazon Reviews 2023 category
            "baby": ("amazon", "Baby_Products"), "pet": ("amazon", "Pet_Supplies"),
            "elec": ("amazon", "Electronics"), "books": ("amazon", "Books")}


def load(name):
    """namespace: name, family, seqs, fit / held (user indices), titles, cats, texts, L, n (see the loader contract)."""
    family = DATASETS[name][0]
    seqs, titles, cats, texts, L = LOADERS[family](name)
    fit, held = split(len(seqs))
    return SimpleNamespace(name=name, family=family, seqs=seqs, fit=fit, held=held, titles=titles, cats=cats, texts=texts,
                           L=L, n=len(titles) - 1)


def split(N):
    """fit = 50% of users; held = the others in random order, at most MAX_HELD."""
    P = torch.rand(N, generator=torch.Generator().manual_seed(0)) < .5
    h = torch.nonzero(~P)[:, 0]
    h = h[torch.randperm(len(h), generator=torch.Generator().manual_seed(1))[:MAX_HELD]]
    return torch.nonzero(P)[:, 0].tolist(), h.tolist()


def xy(D, users, drop=1):
    """Leave-one-out tensors for these users: inputs s[:-drop] (left-padded to L) and targets s[-drop].
    drop=1: test (evaluations), drop=2: validation (training, dictionaries, means)."""
    x = pad([D.seqs[i][:-drop] for i in users], D.L)
    return x, torch.tensor([int(D.seqs[i][-drop]) for i in users], device=dev)


def need(f, name):
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: run `bash download.sh {name}` first")


def ml1m(name="ml1m"):
    """Films with >= 5 ratings, users' ratings in time order, L = 100; category = first genre in alphabetical order;
    text = "Title (year) [Genre/Genre]" with all genres."""
    d = ROOT / "ml1m/ml-1m"
    need(d / "ratings.dat", name)
    r = pd.read_csv(d / "ratings.dat", sep="::", engine="python", names=["u", "i", "r", "t"])
    m = pd.read_csv(d / "movies.dat", sep="::", engine="python", names=["i", "title", "g"], encoding="latin-1")
    r = r.sort_values(["u", "t"], kind="stable")
    cnt = r.i.value_counts()
    r = r[r.i.isin(cnt.index[cnt >= 5])]
    items = np.sort(r.i.unique())
    mp = pd.Series(np.arange(1, len(items) + 1), index=items)  # 0 = padding
    seqs = [g.map(mp).to_numpy() for _, g in r.groupby("u").i]
    m = m.set_index("i").loc[items]
    texts = [f"{t} [{'/'.join(sorted(g.split('|')))}]" for t, g in zip(m.title, m.g)]
    return seqs, [""] + m.title.tolist(), [""] + [min(g.split("|")) for g in m.g], [""] + texts, 100


def amazon(name):
    """Top 20K items, users with >= 5 interactions among them, at most 300K users, L = 50; category = 3rd level;
    text = "title[:80] [category]". Preprocessed once from the raw files (download.sh) into data/<name>/."""
    d, src = ROOT / name, DATASETS[name][1]
    if not (d / "seqs.npz").exists():
        need(d / f"{src}.csv", name)
        prep(d / f"{src}.csv", d / f"meta_{src}.jsonl", d)
    z, J = np.load(d / "seqs.npz"), json.load(open(d / "items.json"))
    cats = [c[2] if len(c) > 2 else "" for c in J["cats"]]
    texts = [""] + [f"{t[:80]} [{c}]" for t, c in zip(J["titles"][1:], cats[1:])]
    return np.split(z["it"], z["st"][1:]), J["titles"], cats, texts, 50


LOADERS = {"ml1m": ml1m, "amazon": amazon}


def prep(csv, meta, out, cols=("user_id", "parent_asin", "timestamp"), n_items=20000, min_len=5, max_users=300000):
    """Raw interactions csv (cols = user, item, time) + item metadata jsonl (item key = cols[1], "title", "categories")
    -> the cache files described at the top."""
    cu, ci, ct = cols
    r = pd.read_csv(csv, usecols=list(cols), dtype={cu: "category", ci: "category", ct: "int64"})
    raw = (len(r), r[cu].nunique(), r[ci].nunique())
    top = r[ci].value_counts().index[:n_items]
    r = r[r[ci].isin(top)]
    c = r[cu].cat.codes.to_numpy()
    n = np.bincount(c, minlength=c.max() + 1)
    r, c = r[n[c] >= min_len], c[n[c] >= min_len]
    us = np.unique(c)
    us = np.sort(np.random.default_rng(0).choice(us, min(max_users, len(us)), replace=False))
    m = np.isin(c, us)
    r = r[m].assign(u=c[m]).sort_values(["u", ct], kind="stable")
    mp = {a: k + 1 for k, a in enumerate(map(str, top))}
    it = r[ci].astype(str).map(mp).to_numpy(np.int32)
    _, st = np.unique(r.u.to_numpy(), return_index=True)
    assert (np.diff(np.r_[st, len(it)]) >= min_len).all() and it.min() >= 1
    T, C = [""] * (len(top) + 1), [[] for _ in range(len(top) + 1)]
    for line in open(meta, encoding="utf-8"):
        q = json.loads(line)
        k = mp.get(q.get(ci))
        if k:
            T[k], C[k] = q.get("title") or "", q.get("categories") or []
    print(f"{csv.name}: raw {raw}, kept {len(st)} users, {len(it)} interactions, {sum(map(bool, T))} titles,",
          "category levels", collections.Counter(map(len, C)).most_common(4), flush=True)
    info = {"raw": raw, "users": len(st), "reviews": len(it)}
    json.dump({"titles": T, "cats": C, "info": info}, open(out / "items.json", "w"))
    np.savez(out / "seqs.npz", it=it, st=st)
