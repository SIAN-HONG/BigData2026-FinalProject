# compare/: baselines on one benchmark

This folder holds the scripts that compare RecCircuit with prior explanation methods under the deck's three tests: E1 ranking, E2 recovery and E3 names. It also holds the scripts that check our runs of those methods against their papers, and the results and logs of every run.

Results are written up in Chinese in `docs/experiment_summary.md` (the numbers) and `docs/experiment_walkthrough.md` (the method and the findings).

## Layout

```
compare/
  eval_baselines.py     E1/E2 on our ML-1M SASRec: ours vs TRACE vs RecSAE-style SAE vs leave-one-out
  naming_recsae.py      E3 for the RecSAE-style SAE (reuses evals/naming.py stages 2-4)
  rerun_ours_e3.py      re-run E3 for our transcoder from the teammate's context file
  export_targets.py     path baselines, stage A: export E1/E2 users, histories (raw movie ids), SASRec top-1
  hopwise/              path baselines, stage B: score paths with PGPR / PEARLM (run inside the hopwise checkout)
    path_scores.py        best KG path from each watched film to SASRec's top-1, scored by the method's own model
    eval_both_ndcg.py     re-evaluate a hopwise checkpoint with standard NDCG and with the PEARLM repo's NDCG
    export_kge.py         export TransE embeddings
    *.yaml                hopwise configs (ML-1M, 60/20/20 per user, full ranking)
  eval_paths.py         path baselines, stage C: E1/E2 for PGPR / PEARLM on the same users as eval_baselines.py
  recsae_bench/         ours vs RecSAE on RecSAE's own benchmark (its data, trained SASRec and SAEs)
    common.py             ReChorus data reader replica, SASRec weight port, SAE loader, NDCG
    verify.py             check that the port reproduces ReChorus' logged NDCG@10
    bench.py              RecSAE's metric (NDCG@10 keeping K units), E1, E2 (two variants), user-level bootstrap
    e3.py                 E3 for ours, RecSAE k=8 and RecSAE k=32
  repro/                reproduction runs of TRACE and RecSAE against their papers
    trace/                run script, result table, backbone accuracy
    recsae/               run scripts; numpy_fixes.patch (np.object / np.int / np.float in ReChorus)
  results/              json results and logs of every run above (local paths replaced by <project>)
  docs/                 write-ups
```

## External repositories

The baseline code is not copied here. Clone each one next to this repository, in a folder named `baselines/`:

```
<project>/
  code/                     this repository
  baselines/TRACE/          TRACE (RecSys '26), with its own .venv
  baselines/RecSAE/         RecSAE (ReChorus-based), with its own .venv; apply repro/recsae/numpy_fixes.patch
  baselines/hopwise/        hopwise (github.com/tail-unica/hopwise), for PGPR / PEARLM
```

To use another location, set `RECCIRCUIT_BASELINES=/path/to/baselines`.

## Commands, in order

Every command except stage B runs from the repository root, in this repository's environment.

```
# our ML-1M model: TRACE, RecSAE-style SAE, leave-one-out
python compare/eval_baselines.py                 # -> compare/out/baselines_ml1m.json
python compare/naming_recsae.py                  # E3 for the SAE (needs transformers + Qwen2.5-VL-7B)
python compare/rerun_ours_e3.py                  # E3 for ours, re-run

# path baselines (PGPR / PEARLM)
python compare/export_targets.py                 # A -> compare/out/path_targets_ml1m.npz
cd ../baselines/hopwise                          # B, in the hopwise environment
python ../../code/compare/hopwise/path_scores.py pearlm repro/saved/<PEARLM ckpt>.pth
python ../../code/compare/hopwise/path_scores.py pgpr   repro/saved/<PGPR ckpt>.pth
cd -
python compare/eval_paths.py                     # C -> compare/out/paths_ml1m.json

# RecSAE's own benchmark
python compare/recsae_bench/verify.py            # must print NDCG@10 0.0884 / 0.0768 / 0.0877
python compare/recsae_bench/bench.py             # -> compare/recsae_bench/out/bench.json
python compare/recsae_bench/e3.py                # -> compare/recsae_bench/out_e3/
```

Generated files (`out/`, `out_e3/`, cached dictionaries) are git-ignored. The copies used in the write-ups are in `results/`.

## Main results (ML-1M)

| | E1 top-10 overlap, K=16 | E2 recovery, K=16 | E3 names AUC |
|---|---|---|---|
| **ours** | **45.4** | **44.5** | **75.7** |
| RecSAE-style SAE | 45.8 | 38.3 | 69.5 |
| TRACE (≈ leave-one-out) | 39.1 | 32.6 | – |
| PEARLM | 28.3 | 14.7 | – |
| PGPR | 21.5 | 7.2 | – |

On RecSAE's own benchmark, E3 names AUC is: ours 82.4, RecSAE k=8 71.0, RecSAE k=32 74.5.
