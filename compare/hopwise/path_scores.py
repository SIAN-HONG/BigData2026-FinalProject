"""Stage B of the path baselines: score SASRec's top-1 of each user with PGPR's / PEARLM's own path model.

For a user u with history items i (our eval sequence, raw movie ids) and SASRec's top-1 t, candidate 3-hop paths
u -watched-> i -r-> m -r-> t follow the PGPR / PEARLM path patterns of this hopwise ML-1M Small setup:
  * shared entity : m is a KG entity with (i, r, m) and (t, r, m) for the same relation r
  * collaborative : m is another user who watched both i and t in the hopwise training split (r = watched)
Path strength, conditioned on the history item i (the input whose importance we explain):
  * PEARLM: log P(r m r I_t | BOS U_u R_watched I_i) from the trained path LM (one forward of the full path + EOS,
            so token types are exactly the training ones)
  * PGPR  : log pi(r, m | state after u -> i) + log pi(r, t | state after u -> i -> m) from the trained actor
            (PGPR's own action space: visited-node removal and TransE trimming to max_acts; dropout off)
Item score of position p = max over its candidate paths; -inf if i or t is not in the KG or no path exists.
Collaborative middles are capped: PEARLM keeps the TOPU users with the highest P(U_m | prefix R_watched),
PGPR scores at most TOPM middles per item (highest first-hop probability).
python path_scores.py pearlm|pgpr <ckpt> [--n N]   -> <repo>/compare/out/path_scores_<model>.npz"""
import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from hopwise.quick_start.quick_start import load_data_and_model
from hopwise.utils import get_trainer
import hopwise.utils.logger as _hl
_hl._progress_bar = _hl.ProgressBar(False)

OUT = Path(__file__).resolve().parents[1] / "out"        # <repo>/compare/out (run from the hopwise checkout)
TOPU, TOPM, CHUNK = 64, 16, 8192


def load(kind, f):
    config, model, dataset, train_data, _, _ = load_data_and_model(f)
    if kind == "pearlm":
        trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)
        trainer.resume_checkpoint(f)
        model = trainer.model
    model.eval()
    return config, model, dataset, train_data.dataset


def kg_index(ds):
    """Internal ids: item -> {relation: set(entity)}, entity -> {relation: set(item)}, item -> set(user) (train)."""
    h, r, t = (ds.kg_feat[c].numpy() for c in (ds.head_entity_field, ds.relation_field, ds.tail_entity_field))
    i2e, e2i = defaultdict(lambda: defaultdict(set)), defaultdict(lambda: defaultdict(set))
    for a, b, c in zip(h, r, t):
        i2e[int(a)][int(b)].add(int(c))
        e2i[int(c)][int(b)].add(int(a))
    u, i = ds.inter_feat[ds.uid_field].numpy(), ds.inter_feat[ds.iid_field].numpy()
    i2u = defaultdict(set)
    for a, b in zip(u, i):
        i2u[int(b)].add(int(a))
    return i2e, e2i, i2u


def middles(i, t, i2e, i2u, u):
    """Shared-entity middles [(rel, entity)] and collaborative middles [user], other than u."""
    ent = [(r, e) for r, es in i2e.get(i, {}).items() for e in es if e in i2e.get(t, {}).get(r, ())]
    col = sorted((i2u.get(i, set()) & i2u.get(t, set())) - {u})
    return ent, col


# ---------------------------------------------------------------- PEARLM
class Pearlm:
    def __init__(self, model, ds, dev):
        self.m, self.dev = model, dev
        v = ds.tokenizer.get_vocab()
        self.tok = lambda p, x: v[f"{p}{x}"]
        self.bos, self.eos = ds.tokenizer.bos_token_id, ds.tokenizer.eos_token_id
        self.rw = ds.field2token_id[ds.relation_field][ds.ui_relation]
        self.user_ids = None

    @torch.no_grad()
    def logits(self, seqs):
        x = torch.tensor(seqs, device=self.dev)
        return torch.cat([self.m(input_ids=b, return_dict=True).logits.float().log_softmax(-1)
                          for b in x.split(CHUNK)])

    def score_user(self, u, items, t, i2e, i2u):
        """Max path log-prob per history item (None if none)."""
        U, RW, IT = self.tok("U", u), self.tok("R", self.rw), self.tok("I", t)
        seqs, owner = [], []
        pre_col = [(k, i) for k, i in enumerate(items) if i is not None]
        if not pre_col:
            return [None] * len(items)
        # collaborative pruning: P(U_m | BOS U R_w I_i R_w) for all users at once; padded to the training length 9
        # (causal, so the filler after position 4 does not change it) to keep the training token types
        lp_users = self.logits([[self.bos, U, RW, self.tok("I", i), RW] + [self.eos] * 4 for _, i in pre_col])[:, 4]
        for row, (k, i) in enumerate(pre_col):
            ent, col = middles(i, t, i2e, i2u, u)
            if len(col) > TOPU:
                ids = torch.tensor([self.tok("U", m) for m in col], device=self.dev)
                col = [col[j] for j in lp_users[row, ids].topk(TOPU).indices.tolist()]
            pre = [self.bos, U, RW, self.tok("I", i)]
            for r, e in ent:
                R = self.tok("R", r)
                seqs.append(pre + [R, self.tok("E", e), R, IT, self.eos])
                owner.append(k)
            for m in col:
                seqs.append(pre + [RW, self.tok("U", m), RW, IT, self.eos])
                owner.append(k)
        best = [None] * len(items)
        if not seqs:
            return best
        x = torch.tensor(seqs, device=self.dev)
        lp = self.logits(seqs)
        s = lp[:, 3:7].gather(2, x[:, 4:8, None])[..., 0].sum(1).tolist()   # tokens 4..7 given their prefixes
        for k, v in zip(owner, s):
            if best[k] is None or v > best[k]:
                best[k] = v
        return best


# ---------------------------------------------------------------- PGPR
class Pgpr:
    def __init__(self, model, dev):
        self.m, self.dev = model, dev
        self.rw = model.ui_relation_id

    @torch.no_grad()
    def probs(self, paths):
        """Actor probabilities over each path's action list (no dropout), as python lists."""
        st = torch.tensor(np.vstack([self.m._get_state(p) for p in paths]), dtype=torch.float32, device=self.dev)
        acts = [self.m._get_actions(p, False) for p in paths]
        mask = torch.zeros(len(paths), self.m.act_dim, dtype=torch.bool, device=self.dev)
        for j, a in enumerate(acts):
            mask[j, :len(a)] = True
        m = self.m
        x = torch.nn.functional.elu(m.l2(torch.nn.functional.elu(m.l1(st))))
        lg = m.actor(x).masked_fill(~mask, float("-inf"))
        return acts, lg.log_softmax(-1).cpu().numpy()

    def score_user(self, u, items, t, i2e, i2u):
        best = [None] * len(items)
        ks = [k for k, i in enumerate(items) if i is not None]
        if not ks:
            return best
        p1 = [[("self_loop", "user", u), (self.rw, "entity", items[k])] for k in ks]
        acts1, lp1 = self.probs(p1)
        p2, own = [], []
        for row, k in enumerate(ks):
            ent, col = middles(items[k], t, i2e, i2u, u)
            want = {(r, e): "entity" for r, e in ent} | {(self.rw, m): "user" for m in col}
            cand = [(lp1[row, j], a) for j, a in enumerate(acts1[row]) if a in want]
            for v, (r, n) in sorted(cand, key=lambda c: -c[0])[:TOPM]:
                p2.append(p1[row] + [(r, want[r, n], n)])
                own.append((k, v))
        if not p2:
            return best
        acts2, lp2 = self.probs(p2)
        for row, (k, v) in enumerate(own):
            r_need = self.rw if p2[row][-1][1] == "user" else p2[row][-1][0]
            for j, a in enumerate(acts2[row]):
                if a == (r_need, t):
                    s = v + lp2[row, j]
                    if best[k] is None or s > best[k]:
                        best[k] = s
                    break
        return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=["pearlm", "pgpr"])
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=0, help="only the first n users (probe)")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    config, model, dataset, tds = load(args.kind, args.ckpt)
    dev = config["device"]
    i2e, e2i, i2u = kg_index(tds)
    uid, iid = tds.field2token_id[tds.uid_field], tds.field2token_id[tds.iid_field]
    log(f"loaded {args.kind}: {len(uid) - 1} users, {len(iid) - 1} items, {len(i2e)} items with KG triples")
    sc = Pearlm(model, tds, dev) if args.kind == "pearlm" else Pgpr(model, dev)

    T = np.load(OUT / "path_targets_ml1m.npz")
    out = {}
    for name in ("E1", "E2"):
        if name == "E2" and all(np.array_equal(T[f"E1_{x}"], T[f"E2_{x}"]) for x in ("user", "seq", "top1")):
            out["E2_score"] = out["E1_score"]
            log("E2 users / sequences / targets identical to E1: reused")
            continue
        users, seqs, top1 = T[f"{name}_user"], T[f"{name}_seq"], T[f"{name}_top1"]
        n = args.n or len(users)
        S = np.full(seqs[:n].shape, -np.inf)
        cov = dict(target_in_kg=0, items_in_kg=0, items=0, items_with_path=0)
        for a in range(n):
            u, t = uid.get(str(users[a])), iid.get(str(top1[a]))
            pos = np.flatnonzero(seqs[a])
            its = [iid.get(str(seqs[a, p])) for p in pos]
            cov["items"] += len(pos)
            cov["items_in_kg"] += sum(i is not None for i in its)
            if u is None or t is None:
                continue
            cov["target_in_kg"] += 1
            best = sc.score_user(u, its, t, i2e, i2u)
            for p, v in zip(pos, best):
                if v is not None:
                    S[a, p] = v
                    cov["items_with_path"] += 1
            if a % 200 == 0:
                log(f"  {name} {a}/{n}  {cov}")
        out[f"{name}_score"] = S
        out[f"{name}_cov"] = np.array([cov[k] for k in ("target_in_kg", "items_in_kg", "items", "items_with_path")])
        log(f"{name} done {cov}")
    tag = f"_n{args.n}" if args.n else ""
    np.savez(OUT / f"path_scores_{args.kind}{tag}.npz", **out)
    log(f"-> {OUT / f'path_scores_{args.kind}{tag}.npz'}")


if __name__ == "__main__":
    main()
