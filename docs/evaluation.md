# Evaluation, reproduction and extension details

Moved from the README. The baseline comparison (TRACE, RecSAE, PGPR, PEARLM) is in [compare/README.md](../compare/README.md). All commands run from the repository root.

## Setup

```
pip install -r requirements.txt     # torch, numpy, pandas, scipy, scikit-learn, matplotlib; transformers only for E3
```

Tested with torch 2.11.0, numpy 2.4.6, pandas 3.1.0, scipy 1.17.1, scikit-learn 1.9.1, matplotlib 3.11.2, transformers 5.24.1.

All commands run from this folder.

## Commands, in order

Everything at once (one GPU, a few hours; see Time and GPU): `CUDA_VISIBLE_DEVICES=N bash run_all.sh`. One step at a time:

```
bash download.sh [-j N] [ml1m baby pet elec books]   # no name = all; -j N = N files at once (default 4)
python train.py ml1m --seed 0                        # Amazon sets are preprocessed on first load
python -m evals.recon ml1m                           # E1
python -m evals.restore ml1m                         # E2
python -m evals.items ml1m                           # film level
python -m evals.concept ml1m                         # concept AUC
python -m evals.sanity ml1m                          # concept AUC, untrained model
python -m evals.naming ml1m                          # E3
python analysis/figures.py                           # figures from out/ (needs all 4 datasets x 3 seeds)
python trace.py ml1m                                 # one user's circuit (default: the Terminator user);
                                                     #   shows E3's feature names once E3 has run
python trace.py ml1m --user 42                # any held user
python trace.py ml1m --title "Star Wars"             # first held user whose top-1 title contains this
python trace.py ml1m --steer Romance --strength 3    # also: turn this user's Romance concept up (3 x its 99th pct)
python analysis/explain_fig.py                       # figures of every trace json
```

## What each evaluation measures

- **E1 ranking reconstruction**: keep only the top-K nodes; how much of the full model's top-10 (and its top-1) survives.
- **E2 score recovery**: delete the history item that matters most, put back K nodes from the intact history; how much of the top-1 score comes back.
- **Film level**: delete the top-K films of each explainer (does the top-1 flip?) or keep only them (does it stay?).
- **Concept AUC**: label = genre of the model's top-1; the best single unit per label is chosen on half the users and
  scored (AUC) on the other half; a linear probe on the same activations is the ceiling.
- **Concept deletion / type match**: delete the top-K concepts of a ranking (the rest of the model unchanged, reconstruction
  error kept): does the top-1 change? Is the top concept's genre (labelled on other users) the recommended item's genre?
- **Steering**: set one genre's concept to its 99th percentile: how much more of that genre enters the top-10?
- **Sanity check**: the same concept AUC on an untrained SASRec must fall to chance.
- **E3 name validity**: an LLM names each feature from its top contexts; a judge LLM must tell new high-activation contexts from low ones (AUC).
  E3 compares dictionaries only; rankings have no E3 entry.

## Baseline comparisons

Experiments, findings and the 3-seed re-run are in [compare/README.md](../compare/README.md#experiments-and-findings).

## Slides

`slides/Big_Data_Final_Project_v2.pptx` is the December progress deck (older numbers, see the README for the current ones), with result pages 8–14:

- 8: reproduction checks
- 9: ours vs TRACE vs RecSAE
- 10: path methods
- 11: names
- 12: RecSAE's benchmark
- 13: limitation
- 14: takeaways and next steps

Each of these pages has English speaker notes. Slide 7 still shows the progress-update numbers. The deck has
20 pages without references; the limit is 15.

## Sanity checks

```
python -m recircuit.metrics          # NDCG and bootstrap CI on toy inputs
python -m recircuit.circuit ml1m     # hooked forward == model; run_kept(everything) == model for mean / zero / resample
python -m evals.items ml1m           # asserts on start: top-1 intact, deleting nothing changes nothing, drop pads left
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
| `--steer`, `--strength` | trace.py: turn up the concept of this genre for the user, to strength x its 99th percentile |
| `--abl` | E1: what replaces the nodes outside the circuit, `mean` (default), `zero`, `resample`; also the IG baseline |
| `--base` | E2: IG baseline, `mean` (default), `zero`, `resample` |
| `--d` | train.py, concept: model width (default 64; another width gets its own ckpt file) |
| `--dict-size`, `--dict-k` | concept: dictionary size and top-k (default 512, 16) |
| `--label` | concept: `coarse` (default) or `fine` labels |
| `--k` | circuit size(s) K, e.g. `16,32` (trace.py: one value, default 16) |
| `--delete` | E2: which of the last 12 items to delete, `max` (default) or `random` |
| `--shard i/n` | E3: run part i of n, one GPU each; rerun the same command to resume |
| `--namer`, `--judge` | E3: Hugging Face LLMs (default Qwen/Qwen2.5-VL-7B-Instruct for both) |
| `--nodes`, `--n-test` | E3: fewer nodes / test contexts for a quick test |

## Outputs and caches

- `data/` raw and preprocessed datasets
- `ckpt/` trained SASRec models; `ckpt/dicts/` trained dictionaries (reused by E1-E3 and trace.py)
- `out/` results as json (one file per eval, dataset and setting), E3's resumable stage caches, trace.py's json;
  `out/fig/` figures, `out/tests.txt` paired tests (run_all.sh), `out/logs/` run logs

`data/` and `out/logs/` are git-ignored. The models in `ckpt/` and the results in `out/`
are the ones behind the README tables; `run_all.sh` makes them again from scratch.

Dictionary caches are named after the model file's md5, so a retrained model never loads an old dictionary
(train.py also deletes that model's old dictionaries); a changed `config.DICT` makes loading fail until you delete them. E3's caches `out/naming_<data>_s<seed>_*` must be deleted by hand after retraining.

## Time and GPU

One GPU per run; the GPUs are shared, so pick an idle card (`CUDA_VISIBLE_DEVICES=N`).

- train: minutes on ML-1M, longer on the large Amazon sets (approximate)
- dictionaries: about a minute per kind on first use (approximate), then cached
- E1: about 1 min on ML-1M
- E2: under 1 min on ML-1M (dictionaries cached)
- E3: about 1 h on ML-1M on one GPU, about 20 min with `--shard i/3` on 3 GPUs; runs a 7B LLM (about 16 GB GPU memory in bf16), one prompt at a time; split it with `--shard`;
  the LLM is read from the local Hugging Face cache (offline), so download it once first
- film level: about 4 min on ML-1M, 1.5 min on Electronics (exact Shapley = 4096 coalitions per user dominates)
- concept, sanity: under a minute each once dictionaries are cached
- run_all.sh: a few hours on one GPU (approximate; training is about 10 min per dataset for 3 seeds side by side)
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
