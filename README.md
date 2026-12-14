# recircuit: circuit tracing on a sequential recommender

We trace why a SASRec recommender (2-layer transformer over a user's item history) ranks its top item first.
A user's circuit is built from two kinds of nodes at the last position: **attention edges** (one head's contribution
from one earlier item) and **transcoder features** (sparse features that replace each MLP). Every node is ranked by
integrated gradients from its mean value to its actual value; the top-K nodes are the circuit, and all other nodes are
set to their mean. Three evaluations test the circuits, each against baseline dictionaries (SAE, standard SAE, PCA,
MLP neurons) and baseline rankings (gradient, size, attention weight, random). Datasets: MovieLens-1M and four Amazon
Reviews 2023 categories (Baby, Pet, Electronics, Books).

## Folder map

```
download.sh        raw data -> data/
train.py           train SASRec -> ckpt/sasrec_<data>_s<seed>.pt
trace.py           one user's circuit, printed + json (the slides' Terminator example)
recircuit/         library
  config.py        model, dictionary and circuit hyperparameters (eval constants: top of each eval file)
  data.py          datasets, fit / held user split
  model.py         SASRec, checkpoint loading, hooked forward
  dicts.py         transcoder (ours) + baseline dictionaries, cached in ckpt/dicts/
  circuit.py       Tracer: edges + features, IG ranking, patching; cut / restore of a deleted item (E2)
  rank.py          node rankings: ig (ours), grad, size, attn_weight, random, edges / features only
  metrics.py       NDCG, bootstrap CI
compare/           baselines (TRACE, RecSAE, PGPR, PEARLM) on the same tests; see compare/README.md
evals/             E1-E3, run as modules from this folder
  recon.py         E1 ranking reconstruction
  restore.py       E2 score recovery
  naming.py        E3 name validity (LLM)
```

## Setup

```
pip install -r requirements.txt     # torch, numpy, pandas; transformers is only needed for E3
```

Tested with torch 2.11.0, numpy 2.4.6, pandas 3.1.0, transformers 5.24.1.

All commands run from this folder.

## Commands, in order

```
bash download.sh [-j N] [ml1m baby pet elec books]   # no name = all; -j N = N files at once (default 4)
python train.py ml1m --seed 0                        # Amazon sets are preprocessed on first load
python -m evals.recon ml1m                           # E1
python -m evals.restore ml1m                         # E2
python -m evals.naming ml1m                          # E3
python trace.py ml1m                                 # one user's circuit (default: the Terminator user);
                                                     #   shows E3's feature names once E3 has run
python trace.py ml1m --user 42 --k 16                # any held user
python trace.py ml1m --title "Star Wars"             # first held user whose top-1 title contains this
```

## What each evaluation measures

- **E1 ranking reconstruction**: keep only the top-K nodes; how much of the full model's top-10 (and its top-1) survives.
- **E2 score recovery**: delete the history item that matters most, put back K nodes from the intact history; how much of the top-1 score comes back.
- **E3 name validity**: an LLM names each feature from its top contexts; a judge LLM must tell new high-activation contexts from low ones (AUC).
  E3 compares dictionaries only; rankings have no E3 entry.

## Sanity checks

```
python -m recircuit.metrics          # NDCG and bootstrap CI on toy inputs
python -m recircuit.circuit ml1m     # hooked forward == model, run_kept(everything) == model (pca, neurons)
```

## Main flags

| flag | meaning |
|---|---|
| `--seed` | model seed (picks `ckpt/sasrec_<data>_s<seed>.pt`) |
| `--dict-seed` | dictionary training seed (default 0) |
| `--dict` | dictionaries, e.g. `tc,sae,saestd,pca,neurons` (default: all; trace.py: `tc`) |
| `--rank` | node rankings, e.g. `ig,grad,size,attn_weight,random,edges_only,features_only` (E1, E2) |
| `--target` | E1-E3: IG objective `rank1` (default), `top10`, `kl` |
| `--title` | trace.py: the first held user whose top-1 title contains this substring |
| `--k` | circuit size(s) K, e.g. `16,32` (trace.py: one value, default 16) |
| `--delete` | E2: which of the last 12 items to delete, `max` (default) or `random` |
| `--shard i/n` | E3: run part i of n, one GPU each; rerun the same command to resume |
| `--namer`, `--judge` | E3: Hugging Face LLMs (default Qwen/Qwen2.5-VL-7B-Instruct for both) |
| `--nodes`, `--n-test` | E3: fewer nodes / test contexts for a quick test |

## Outputs and caches

- `data/` raw and preprocessed datasets
- `ckpt/` trained SASRec models; `ckpt/dicts/` trained dictionaries (reused by E1-E3 and trace.py)
- `out/` results as json (one file per eval, dataset and setting), E3's resumable stage caches, trace.py's json

All three folders are git-ignored.

Caches are not checked against the model: retraining a model (`train.py`) or changing `config.DICT` invalidates
`ckpt/dicts/`. train.py deletes that model's dictionaries itself, and a changed `config.DICT` makes loading fail
until you delete them. E3's caches `out/naming_<data>_s<seed>_*` must be deleted by hand after retraining.

## Time and GPU

One GPU per run; the GPUs are shared, so pick an idle card (`CUDA_VISIBLE_DEVICES=N`).

- train: minutes on ML-1M, longer on the large Amazon sets (approximate)
- dictionaries: about a minute per kind on first use (approximate), then cached
- E1: about 1 min on ML-1M
- E2: under 1 min on ML-1M (dictionaries cached)
- E3: about 1 h on ML-1M on one GPU, about 20 min with `--shard i/3` on 3 GPUs; runs a 7B LLM (about 16 GB GPU memory in bf16), one prompt at a time; split it with `--shard`;
  the LLM is read from the local Hugging Face cache (offline), so download it once first
- trace.py: seconds

## Extending

- **A ranking or explainer** (`recircuit/rank.py`): write `f(tr, x, target)` returning per-user node scores
  (users x `tr.n_nodes`, higher = keep first), add its name to `rank.NAMES` and to the table in `rank.scores()`.
  E1 and E2 then run it on `tc`; to run it on every dictionary in E2, add it to `PER_DICT` in `evals/restore.py`.
  An item-level explainer (one score per history position) returns `rank.from_items(tr, item_scores)`;
  a random-style baseline builds a keep mask with `rank.eligible()` and `rank.draw()`.
- **A dictionary** (`recircuit/dicts.py`): a class with `enc(mlp_in) -> z`, `dec(z) -> mlp_out`, `size` (same for
  every layer) and `sparse`; one branch in `make()` and its name in `KINDS` (the evals' defaults follow `KINDS`).
  A trained one also goes into `TRAINED` (cached in `ckpt/dicts/`) and `CLASSES`, and needs `state()` returning its
  constructor arguments.
- **A dataset** (`recircuit/data.py`): another Amazon Reviews 2023 category is one line in `DATASETS`
  (`"name": ("amazon", "<Category file name>")`) plus one in `CAT` of `download.sh`. A new format is a loader returning
  `(seqs, titles, cats, texts, L)` (contract in data.py's docstring) in `LOADERS` under a new family, plus
  `TRAIN[family]` in `recircuit/config.py`, `WORDS[family]` in `evals/naming.py` and a download line in `download.sh`.
