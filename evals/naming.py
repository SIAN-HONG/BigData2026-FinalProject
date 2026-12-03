"""E3 name validity: an LLM names a dictionary feature from 10 histories where it is strongly on vs 10 random ones; a blind
LLM judge then says Yes/No to "does the name fit this history?" on held users' histories (100 where the feature is in its
top 0.5% vs 100 below its median); AUC of logit(Yes) - logit(No), positives vs negatives. 50 = chance.
python -m evals.naming ml1m [--dict tc,neurons] [--shard 0/3] [--nodes 5 --n-test 20]
Stages, each cached in out/ and skipped when present (rerun the same command to resume):
  1 nodes + contexts (recommender, GPU), 2 names (namer, one prompt at a time), 3 judge scores of real and shuffled names,
  4 summary. --shard i/n: n processes split stages 2-3 (node i, i + n, ...); each waits for the other shards' names before
  judging (shuffled names need all of them); the last one to finish prints the summary.
Needs transformers (E3 only); the LLM is read from the Hugging Face cache (HF_HUB_OFFLINE=1 is set)."""
import argparse
import functools
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

from recircuit import data
from recircuit.circuit import Tracer
from recircuit.config import CHUNK, N_USERS
from recircuit.dicts import KINDS, build, mlp_io
from recircuit.metrics import bootstrap_ci
from recircuit.model import dev, load_model

DICTS = list(KINDS)                           # E3 compares dictionaries only (no rankings)
N_NODES, TOP, ELIGIBLE = 60, 8, .01           # nodes per dictionary; eligible = in a user's top-8 features for >= 1% of users
N_NAME_USERS, N_NAME_TOP, N_NAME = 1500, 400, 10   # naming: fit users, top positions searched, contexts per group
N_TEST, CTX = 100, 5                          # test contexts per side; items per context
TEST_TOP = .005                               # test positives: the top 0.5% of held positions
LLM = "Qwen/Qwen2.5-VL-7B-Instruct"
OUT = Path(__file__).resolve().parent.parent / "out"
WORDS = {"ml1m": dict(items="films", did="watched", one="film", hints="genre, decade, director, franchise, audience, tone"),
         "amazon": dict(items="products", did="reviewed", one="product", hints="category, brand, use, audience")}


# ---------- stage 1: nodes and contexts (item ids)
@torch.no_grad()
def acts(net, dic, X, cols):
    """Positions (user, pos) with >= CTX items up to pos, and the features cols (index over [layer 1 | layer 2 | ...]) there."""
    ok = (X > 0).cumsum(1) >= CTX
    w = torch.nonzero(ok).cpu()
    sel = ok[X > 0]                 # mlp_io lists the non-pad positions in the same row-major order
    n0, A = dic[0].size, torch.zeros(len(w), len(cols))
    for k, (Xi, _) in enumerate(mlp_io(net, X)):
        c = [i for i, j in enumerate(cols) if j // n0 == k]
        if c:
            A[:, c] = torch.cat([dic[k].enc(q)[:, [cols[i] - k * n0 for i in c]] for q in Xi[sel].split(CHUNK)]).cpu()
    return A, w


def pick(w, order, X, n):
    """One context per user, in the given order of positions."""
    seen, o = set(), []
    for i in order.tolist():
        u, p = int(w[i, 0]), int(w[i, 1])
        if u not in seen:
            seen.add(u)
            o.append(X[u, p - CTX + 1:p + 1].tolist())
        if len(o) == n:
            break
    return o


def contexts(D, net, fit_x, io, kind, args):
    """60 nodes of one dictionary, chosen among those the core IG puts in held users' top 8 features, with their contexts."""
    tr = Tracer(net, build(kind, net, io, args.dict_seed), fit_x, io)
    mean, rg = torch.cat(tr.MN).cpu(), np.random.default_rng(0)
    XH = data.xy(D, D.held)[0]
    if kind == "random":     # control: random directions of the MLP output
        sel, n_ok = [(int(j), 1) for j in rg.permutation(len(mean))[:N_NODES]], len(mean)
    else:
        XU = XH[torch.tensor(np.random.default_rng(0).permutation(len(XH))[:N_USERS], device=dev)]     # E1's users
        A = tr.attribute(XU, args.target)[:, tr.nE:]
        t = A.topk(TOP, 1).indices
        ok = torch.nonzero(torch.bincount(t.flatten(), minlength=A.shape[1]) >= ELIGIBLE * len(A))[:, 0].cpu().numpy()
        z = torch.cat(tr.capture(XU).z, 1).cpu() - mean
        t = t.cpu()
        sign = lambda j: 1 if tr.dic[0].sparse or float((z[(t == j).any(1), j] > 0).float().mean()) >= .5 else -1
        sel, n_ok = [(int(j), sign(int(j))) for j in rg.permutation(ok)[:N_NODES]], len(ok)
    cols = [j for j, _ in sel]
    XP = fit_x[torch.randperm(len(fit_x), generator=torch.Generator().manual_seed(0))[:N_NAME_USERS].to(dev)]
    (aP, wP), (aH, wH) = acts(net, tr.dic, XP, cols), acts(net, tr.dic, XH, cols)
    XP, XH = XP.cpu(), XH.cpu()
    nodes = []
    for c, (j, sg) in enumerate(sel):
        p, h = sg * (aP[:, c] - mean[j]), sg * (aH[:, c] - mean[j])
        tp, low = h.topk(max(10, int(TEST_TOP * len(h)))).indices, torch.nonzero(h <= h.median())[:, 0]
        g = torch.Generator().manual_seed(j + 7)
        tp, low = tp[torch.randperm(len(tp), generator=g)], low[torch.randperm(len(low), generator=g)]
        rnd = torch.randperm(len(p), generator=torch.Generator().manual_seed(j))[:200]
        nodes.append({"kind": kind, "k": c, "node": j, "desc": tr.describe(tr.nE + j), "sign": sg,
                      "freq": float((h > 0).float().mean()),
                      "name_pos": pick(wP, p.topk(min(N_NAME_TOP, len(p))).indices, XP, N_NAME),
                      "name_neg": pick(wP, rnd, XP, N_NAME),
                      "test_pos": pick(wH, tp, XH, N_TEST), "test_neg": pick(wH, low, XH, N_TEST)})
    np_, nn_ = [len(q["test_pos"]) for q in nodes], [len(q["test_neg"]) for q in nodes]
    print(f"{kind}: {n_ok} eligible, {len(nodes)} nodes, naming positions {len(wP)}, test positions {len(wH)} "
          f"({len(XH)} held users), positives min/median {min(np_)}/{int(np.median(np_))}, negatives min {min(nn_)}", flush=True)
    return nodes


# ---------- stage 2-3: LLM
def clean(l):
    """The judge never sees the groups: drop the part about group B and the words "Group A prefers ..."."""
    l = l.strip().split("\n")[0].strip().strip('"')
    if not re.match(r"group b\b", l, flags=re.I):
        l = re.split(r"[;,.]?\s*(?:while\s+|and\s+|whereas\s+|but\s+)?\bgroup b\b", l, flags=re.I)[0]
    l = re.sub(r"^group a(?:'s)?(?:\s+histories)?\s*(?:(?:strongly\s+)?(?:prefers?|leans? (?:towards?|to)|favou?rs?|has|have|includes?|features?|contains?|"
               r"focus(?:es)? on|is|are|watched|shows?|likes?)\b)?\s*:?\s*", "", l, flags=re.I)
    return l.strip(" ;,.")


for _a, _b in (("Group A prefers drama; Group B leans towards comedy and sci-fi.", "drama"), ("Older, classic, noir.", "Older, classic, noir"),
               ("Group A: Comedy, 1980s; Group B: drama, 1990s", "Comedy, 1980s"),
               ("Group A prefers older sci-fi/horror, Group B leans towards modern comedies", "older sci-fi/horror")):
    assert clean(_a) == _b, (_a, clean(_a))


class Chat:
    def __init__(self, name):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import transformers
        cls = transformers.Qwen2_5_VLForConditionalGeneration if "Qwen2.5-VL" in name else transformers.AutoModelForCausalLM
        self.tok = transformers.AutoTokenizer.from_pretrained(name)
        self.net = cls.from_pretrained(name, dtype=torch.bfloat16).to(dev).eval()
        self.yes, self.no = (self.tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No"))

    def prompt(self, s):
        return self.tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def generate(self, s):    # one prompt at a time: batched left-padded generation of Qwen2.5-VL is broken
        b = self.tok(self.prompt(s), return_tensors="pt").to(dev)
        g = self.net.generate(**b, max_new_tokens=40, do_sample=False)
        return self.tok.decode(g[0, b.input_ids.shape[1]:], skip_special_tokens=True).strip()

    @torch.no_grad()
    def yes_no(self, s):      # logit(Yes) - logit(No) after the prompt
        l = self.net(**self.tok(self.prompt(s), return_tensors="pt").to(dev)).logits[0, -1].float()
        return float(l[self.yes] - l[self.no])


def name_prompt(W, T, q):
    show = lambda c: " -> ".join(T[i] for i in c)
    return (f"Each line is the last {CTX} {W['items']} a person {W['did']}, oldest to newest. A hidden signal inside a recommender is strongly ON "
            f"after the lines in group A and not after those in group B.\n\nGroup A:\n" + "\n".join(map(show, q["name_pos"]))
            + "\n\nGroup B:\n" + "\n".join(map(show, q["name_neg"]))
            + f"\n\nWhat do the group A histories have in common that group B histories do not? Think of {W['hints']}, or one specific "
            f"{W['one']}, and mind the most recent {W['one']}. Answer with one short phrase of at most 12 words and nothing else.")


def judge_prompt(W, T, name, c):
    return (f"Description: \"{name}\"\n\nThe last {CTX} {W['items']} a person {W['did']}, oldest to newest:\n"
            + " -> ".join(T[i] for i in c) + "\n\nDoes the description fit this history? Answer Yes or No.")


def auc(p, q):
    p, q = np.asarray(p)[:, None], np.asarray(q)[None]
    return float((p > q).mean() + .5 * (p == q).mean())


def shuffled(names):
    """A random cycle over a dictionary's nodes: every node gets another node's name."""
    p, o = np.random.default_rng(0).permutation(len(names)), [None] * len(names)
    for a in range(len(names)):
        o[p[a]] = names[p[a - 1]]
    return o


# ---------- cache files
def load_parts(pattern):
    """Merge the per-shard json dicts (node k -> result) matching pattern."""
    o = {}
    for f in sorted(OUT.glob(pattern)):
        o.update(json.load(open(f)))
    return {int(k): v for k, v in o.items()}


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    json.dump(obj, open(tmp, "w"), ensure_ascii=False)
    tmp.replace(path)


def summary(R, dicts, args, path):
    def ci(v):
        return " ".join(f"{100 * x:.1f}" for x in bootstrap_ci(v))

    def diff(u, v, B=1000):   # different nodes per dictionary -> unpaired bootstrap of the difference of the means
        g = np.random.default_rng(0)
        d = [g.choice(u, len(u)).mean() - g.choice(v, len(v)).mean() for _ in range(B)]
        return f"{100 * (np.mean(u) - np.mean(v)):+.1f} [{100 * np.percentile(d, 2.5):+.1f}, {100 * np.percentile(d, 97.5):+.1f}]"
    S = {k: {"auc": bootstrap_ci([r["auc"] for r in R[k]]), "shuffled": bootstrap_ci([r["auc_shuffled"] for r in R[k]]),
             "share_70": float(np.mean([r["auc"] >= .7 for r in R[k]])), "n": len(R[k])} for k in dicts}
    print(f"\nE3 {args.data}: namer {args.namer}, judge {args.judge}; mean AUC x 100 [95% CI] over nodes, 50 = chance")
    for k in dicts:
        u = [r["auc"] for r in R[k]]
        sh = ci([r['auc_shuffled'] for r in R[k]])
        print(f"  {k:8s} n {len(u):3d}  AUC {ci(u)}   shuffled names {sh}   >= 70: {100 * S[k]['share_70']:.0f}%"
              + (f"   tc - {k} {diff([r['auc'] for r in R['tc']], u)}" if "tc" in R and k != "tc" else ""))
    json.dump({"args": vars(args), "summary": S, "nodes": R}, open(path, "w"), indent=1, ensure_ascii=False)
    print(f"-> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", choices=list(data.DATASETS))
    ap.add_argument("--seed", type=int, default=0, help="model seed")
    ap.add_argument("--dict-seed", type=int, default=0)
    ap.add_argument("--dict", default=",".join(DICTS))
    ap.add_argument("--target", default="rank1", choices=["rank1", "top10", "kl"], help="IG objective for choosing the nodes")
    ap.add_argument("--namer", default=LLM)
    ap.add_argument("--judge", default=LLM)
    ap.add_argument("--shard", default="0/1", help="i/n: this process does stages 2-3 for nodes i, i + n, ...")
    ap.add_argument("--nodes", type=int, default=N_NODES, help="only the first N nodes per dictionary (quick test)")
    ap.add_argument("--n-test", type=int, default=N_TEST, help="test contexts per side (quick test)")
    args = ap.parse_args()
    dicts, (sh, n_sh) = args.dict.split(","), map(int, args.shard.split("/"))
    if bad := [d for d in dicts if d not in DICTS]:
        ap.error(f"unknown dictionaries {bad}, one of {DICTS}")
    if not 0 <= sh < n_sh:
        ap.error(f"--shard i/n needs 0 <= i < n, got {args.shard}")
    tag = f"naming_{args.data}_s{args.seed}_d{args.dict_seed}_{args.target}"
    nt, jt = args.namer.split("/")[-1], args.namer.split("/")[-1] + "_" + args.judge.split("/")[-1]
    jt += (f"_n{args.nodes}" if args.nodes < N_NODES else "") + (f"_t{args.n_test}" if args.n_test < N_TEST else "")
    OUT.mkdir(exist_ok=True)
    t0 = time.time()

    # stage 1
    todo = [k for k in dicts if not (OUT / f"{tag}_ctx_{k}.json").exists()]
    if todo:
        D = data.load(args.data)
        net = load_model(D, args.seed)
        fit_x = data.xy(D, D.fit, 2)[0]
        io = mlp_io(net, fit_x)
        for k in todo:
            save(OUT / f"{tag}_ctx_{k}.json", {"items": D.texts, "nodes": contexts(D, net, fit_x, io, k, args)})
        del net, io, fit_x
        torch.cuda.empty_cache()
        print(f"stage 1 done, {time.time() - t0:.0f}s", flush=True)
    C = {k: json.load(open(OUT / f"{tag}_ctx_{k}.json")) for k in dicts}
    T = C[dicts[0]]["items"]
    W = WORDS[data.DATASETS[args.data][0]]
    N = {k: C[k]["nodes"][:args.nodes] for k in dicts}
    mine = lambda k: [q for q in N[k] if q["k"] % n_sh == sh]

    # stage 2: names
    get = functools.cache(Chat)     # one model per name, loaded on first use (never when everything is cached)
    for k in dicts:
        f, done = OUT / f"{tag}_names_{k}_{nt}_{sh}of{n_sh}.json", load_parts(f"{tag}_names_{k}_{nt}_[0-9]*of[0-9]*.json")
        for q in mine(k):
            if q["k"] not in done:
                raw = get(args.namer).generate(name_prompt(W, T, q))
                raw = raw.split("\n")[0].strip('" .')
                done[q["k"]] = {"raw": raw, "label": clean(raw) or raw}
                save(f, {i: v for i, v in done.items() if i % n_sh == sh})
                print(f"name {k} {q['desc']}: {done[q['k']]['label']}  ({time.time() - t0:.0f}s)", flush=True)

    # stage 3: judge real and shuffled names
    if args.judge != args.namer:
        get.cache_clear()           # the namer is the only model loaded so far
        torch.cuda.empty_cache()
    for k in dicts:
        while True:
            names = load_parts(f"{tag}_names_{k}_{nt}_[0-9]*of[0-9]*.json")
            missing = [q["k"] for q in N[k] if q["k"] not in names]
            if not missing:
                break
            print(f"waiting for the other shards' names of {k}: {len(missing)} missing (start every shard 0..{n_sh - 1} of "
                  f"--shard i/{n_sh}; checking again in 60 s)", flush=True)
            time.sleep(60)
        lab = [names[q["k"]]["label"] for q in N[k]]
        sh_lab = shuffled(lab)
        f, done = OUT / f"{tag}_judge_{k}_{jt}_{sh}of{n_sh}.json", load_parts(f"{tag}_judge_{k}_{jt}_[0-9]*of[0-9]*.json")
        for q in mine(k):
            if q["k"] in done:
                continue
            cs = q["test_pos"][:args.n_test] + q["test_neg"][:args.n_test]
            npos = len(q["test_pos"][:args.n_test])
            r = {"label": lab[q["k"]], "shuffled": sh_lab[q["k"]]}
            for key, name in (("auc", r["label"]), ("auc_shuffled", r["shuffled"])):
                s = [get(args.judge).yes_no(judge_prompt(W, T, name, c)) for c in cs]
                r[key], r[key + "_scores"] = auc(s[:npos], s[npos:]), [s[:npos], s[npos:]]
            done[q["k"]] = r
            save(f, {i: v for i, v in done.items() if i % n_sh == sh})
            print(f"judge {k} {q['desc']}: AUC {100 * r['auc']:.1f}, shuffled {100 * r['auc_shuffled']:.1f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    # stage 4: summary (once every shard's judge scores are there)
    R = {}
    for k in dicts:
        J = load_parts(f"{tag}_judge_{k}_{jt}_[0-9]*of[0-9]*.json")
        if any(q["k"] not in J for q in N[k]):
            print(f"{k}: judge scores of other shards still missing; the last shard prints the summary")
            return
        raw = load_parts(f"{tag}_names_{k}_{nt}_[0-9]*of[0-9]*.json")
        R[k] = [{"node": q["node"], "desc": q["desc"], "sign": q["sign"], "freq": q["freq"], "raw": raw[q["k"]]["raw"],
                 **{x: J[q["k"]][x] for x in ("label", "shuffled", "auc", "auc_shuffled")}} for q in N[k]]
    summary(R, dicts, args, OUT / f"{tag}_{jt}.json")
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
