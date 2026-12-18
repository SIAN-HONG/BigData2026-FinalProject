# compare/: baselines on one benchmark

This folder holds the scripts that compare RecCircuit with prior explanation methods under the deck's three tests: E1 ranking, E2 recovery and E3 names. It also holds the scripts that check our runs of those methods against their papers, and the results and logs of every run.

Results are written up in `docs/experiment_summary.md` (the numbers) and `docs/experiment_walkthrough.md` (the method and the findings).

Baseline comparisons need hopwise: `pip install hopwise`.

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

## Experiments and findings

We compared RecCircuit with prior explanation methods on the same SASRec, the same users and the same three tests.
Before comparing, we re-ran each method and checked our run against its paper. Scripts, results, logs and
write-ups are in `compare/`, and `compare/README.md` lists the commands in order.

### Experiments

1. **Reproducing our own results.** Re-running the code on the uploaded model gives exactly the numbers in the
   uploaded result files. The uploaded dictionary is not the one used for the progress-update slides: on ML-1M,
   E2 is 44.5 (slides: 45.6) and E3 is 75.8 (slides: 67.6). Retraining the dictionary moves scores by 1–3 points.
2. **Reproducing TRACE (RecSys '26).** SASRec accuracy matches the paper exactly (NDCG@10 0.1775). The main claims
   also hold (bring-in success 0.898 vs about 0.92; 2.23 vs about 2.18 films edited). Two minor numbers differ:
   bring-in ΔNLL, and the GECE baseline in push-out.
3. **Reproducing RecSAE (arXiv 2411.06112).** Our run matches the authors' code (SASRec NDCG@10 0.0884 vs 0.0882)
   but not the paper table (0.1049). The paper uses k = 8 and the repository script uses k = 32, so we test both.
4. **Reproducing PGPR and PEARLM** (path-based explanations over a knowledge graph, run with hopwise). The original
   PEARLM repository divides NDCG only by the hits found, which inflates it, so we report both versions. With the
   original metric, PGPR reaches 0.187 vs 0.28 in the paper and PEARLM 0.224 vs 0.44. The trend, PEARLM better
   than PGPR, holds.
5. **Ours vs TRACE vs RecSAE on our ML-1M model** (3,000 users). TRACE explains with films, so its films are mapped
   to the attention paths that leave them. RecSAE's features are used as the units directly.
6. **Path methods on the same tests.** Each knowledge-graph path from a watched film to SASRec's top-1 is scored
   with the method's own model. Films are then ranked by their best path and mapped to attention paths.
7. **Ours vs RecSAE on RecSAE's own benchmark:** its data, its trained SASRec and its SAEs. Our port of its SASRec
   reproduces its logged NDCG@10 exactly (0.0884 / 0.0768 / 0.0877).

### Findings (ML-1M, K = 16; the table is under Main results above)

- **vs film-level explanations (TRACE, PGPR, PEARLM):** ours recovers significantly more. Ours − TRACE is +11.9
  recovery points [95% CI 10.6, 13.1]. If the deleted film's own path is not restored, ours still recovers 25.1%
  and TRACE 4.6%: the circuit shows how a film's effect travels, not only which film matters. Knowledge-graph
  paths sound reasonable, but they do not describe what SASRec actually computes. SASRec's most important film is
  in PEARLM's top 3 for 30% of users and in PGPR's for 15%; for leave-one-out the figure is 80%.
- **vs feature-level explanations (SAE, RecSAE):** ours gets the highest names score. Ours − RecSAE is +6.2 AUC
  [0.3, 12.2]. On RecSAE's own benchmark the AUC is 82.4 for ours, 71.0 for RecSAE k = 8 and 74.5 for RecSAE
  k = 32. On fidelity, ours beats k = 8 and ties k = 32.
- **Limitations:** the newest film's direct residual path is not a node in the circuit, which breaks E2 on RecSAE's
  one-layer model. MLP neurons tie with us in E2 (44.2 vs 44.0 over 3 seeds, seed noise 1–3 points).
- **3-seed re-run** (model seeds 0–2, `docs/rerun_3seeds.md`; leave-one-out stands in for TRACE). The table
  above is one seed. E2 holds: ours 44.2 ± 1.1, RecSAE 38.8 ± 1.1, leave-one-out 30.6 ± 1.1; ours − RecSAE is
  +5.4 and ours − leave-one-out +13.6, CI above 0 in every seed. E1 changes: at K = 16 RecSAE now leads,
  51.0 vs 48.1 (ours − RecSAE −2.9, CI below 0 in every seed); at K = 32 ours leads by only +0.8 (CI touches 0 in
  2 of 3 seeds); from K = 64 ours leads clearly (64.6 vs 59.2). E3 names was not re-run over seeds.
