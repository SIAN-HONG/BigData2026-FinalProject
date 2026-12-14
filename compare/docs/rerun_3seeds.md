# Re-run on current checkpoints, ML-1M, 3 seeds

`eval_baselines.py --seed {0,1,2}` (ckpt/sasrec_ml1m_s{seed}.pt, tc dictionaries d0 from the cache, RecSAE-style SAE seed = model seed), same 3000 users as evals/recon and evals/restore. `concept_recsae.py` for concept AUC. Tables by `summarize_rerun.py`; raw json in `compare/out/`.

- TRACE not run: external repo (`../baselines/TRACE`) is absent on this machine. Leave-one-out (`loo`) stands in for it (teammate: TRACE = loo, E1 39.1 vs 39.1, E2 32.6 vs 32.6).
- Rows: `tc_ig` = ours; `recsae_act` = RecSAE-style SAE ranked by activation (paper setting); `recsae_ig` = same SAE, our IG ranking; `tc_edges_only` = ours without features. sd is over seeds (ddof=1). Paired diffs are ours minus row, user-level bootstrap, per seed; a negative number means the baseline wins.
- Baselines that beat ours: RecSAE at K=4..16 on E1 (CI excludes 0 at K=16 for all 3 seeds for both rankings). Ours wins E1 for K>=32 only against recsae_ig clearly; vs recsae_act at K=32 the CI touches 0 in 2 of 3 seeds. Ours wins E2 against every row, all CIs exclude 0.
- E2 without own edges: RecSAE has no positions, so its "without" equals "with".
- Concept AUC: RecSAE latents are not better than the other trained dictionaries and below neurons. Values here are `evals/concept.py` M1, coarse genre, default setting; they are lower than the tc 72.3 / neurons 78.9 quoted in the brief, which I could not match to `out/concept_ml1m_s*.json` (this file gives tc 67.2 / neurons 72.2), so compare within this table only.


### E1 top-10 overlap (%), mean ± sd over 3 seeds

| row | K=4 | K=8 | K=16 | K=32 | K=64 | K=128 |
|---|---|---|---|---|---|---|
| tc_ig | 29.0 ± 0.7 | 38.7 ± 1.1 | 48.1 ± 1.5 | 56.3 ± 1.5 | 64.6 ± 1.5 | 71.9 ± 1.0 |
| recsae_act | 38.9 ± 0.7 | 47.0 ± 2.1 | 51.0 ± 2.1 | 55.5 ± 1.8 | 59.2 ± 1.7 | 62.5 ± 1.2 |
| recsae_ig | 43.4 ± 2.3 | 47.6 ± 1.9 | 50.1 ± 1.8 | 53.4 ± 1.7 | 57.1 ± 1.7 | 60.8 ± 1.5 |
| loo | 22.1 ± 0.7 | 30.1 ± 0.8 | 39.1 ± 0.5 | 46.5 ± 0.8 | 51.4 ± 0.9 | 54.5 ± 1.2 |
| tc_edges_only | 35.6 ± 0.1 | 42.1 ± 0.3 | 47.6 ± 0.9 | 51.9 ± 1.2 | 54.9 ± 1.3 | 56.2 ± 1.2 |

### E1 per seed (s0 / s1 / s2)

| row | K=4 | K=8 | K=16 | K=32 | K=64 | K=128 |
|---|---|---|---|---|---|---|
| tc_ig | 28.5 / 28.8 / 29.8 | 37.8 / 38.5 / 39.9 | 46.6 / 47.8 / 49.7 | 55.0 / 56.0 / 57.9 | 63.4 / 64.1 / 66.3 | 71.2 / 71.5 / 73.1 |
| recsae_act | 39.7 / 38.4 / 38.4 | 45.6 / 46.0 / 49.4 | 49.7 / 49.9 / 53.4 | 54.2 / 54.7 / 57.6 | 58.5 / 58.0 / 61.1 | 62.1 / 61.6 / 63.8 |
| recsae_ig | 43.4 / 41.1 / 45.7 | 46.8 / 46.2 / 49.7 | 49.2 / 49.0 / 52.1 | 52.5 / 52.3 / 55.4 | 56.5 / 55.9 / 59.0 | 60.5 / 59.4 / 62.4 |
| loo | 22.7 / 21.4 / 22.3 | 30.8 / 29.3 / 30.2 | 39.3 / 38.6 / 39.5 | 46.1 / 46.0 / 47.5 | 50.8 / 50.9 / 52.5 | 53.6 / 53.9 / 55.8 |
| tc_edges_only | 35.6 / 35.5 / 35.7 | 41.9 / 41.9 / 42.5 | 47.1 / 47.1 / 48.7 | 51.1 / 51.3 / 53.3 | 54.0 / 54.4 / 56.3 | 55.3 / 55.8 / 57.6 |

### E2 recovery (%), mean ± sd

| row | K=16 | K=32 |
|---|---|---|
| tc_ig | 44.2 ± 1.1 | 47.4 ± 1.2 |
| recsae_act | 38.8 ± 1.1 | 39.9 ± 1.0 |
| recsae_ig | 40.1 ± 1.2 | 41.9 ± 0.8 |
| loo | 30.6 ± 1.1 | 34.1 ± 0.9 |
| tc_edges_only | 32.2 ± 1.2 | 34.6 ± 1.0 |

### E2 per seed (s0 / s1 / s2)

| row | K=16 | K=32 |
|---|---|---|
| tc_ig | 44.4 / 45.2 / 43.1 | 47.5 / 48.5 / 46.1 |
| recsae_act | 39.9 / 37.7 / 38.8 | 41.0 / 39.0 / 39.8 |
| recsae_ig | 41.3 / 39.0 / 39.9 | 42.8 / 41.1 / 41.8 |
| loo | 31.6 / 30.7 / 29.5 | 34.6 / 34.6 / 33.1 |
| tc_edges_only | 32.6 / 33.1 / 30.8 | 34.9 / 35.5 / 33.5 |

### E2 recovery without own-edges (%), mean ± sd

| row | K=16 | K=32 |
|---|---|---|
| tc_ig | 25.2 ± 1.1 | 25.9 ± 1.3 |
| recsae_act | 38.8 ± 1.1 | 39.9 ± 1.0 |
| recsae_ig | 40.1 ± 1.2 | 41.9 ± 0.8 |
| loo | 4.2 ± 0.2 | 4.0 ± 0.6 |
| tc_edges_only | 2.1 ± 0.9 | 1.5 ± 0.7 |

### E1 paired diff ours - row, top-10 overlap pp, K=16 and 32: per seed value [95% CI] ; mean

| row | K | diff |
|---|---|---|
| recsae_act | 16 | -3.0 [-3.8,-2.3] / -2.1 [-2.9,-1.3] / -3.7 [-4.5,-2.8] ; mean -2.9 |
| recsae_act | 32 | +0.8 [+0.0,+1.5] / +1.2 [+0.5,+2.0] / +0.3 [-0.5,+1.1] ; mean +0.8 |
| recsae_ig | 16 | -2.5 [-3.3,-1.7] / -1.2 [-2.0,-0.4] / -2.4 [-3.3,-1.6] ; mean -2.0 |
| recsae_ig | 32 | +2.5 [+1.7,+3.2] / +3.6 [+2.9,+4.4] / +2.6 [+1.8,+3.4] ; mean +2.9 |
| loo | 16 | +7.3 [+6.7,+7.9] / +9.2 [+8.6,+9.9] / +10.2 [+9.5,+10.8] ; mean +8.9 |
| loo | 32 | +8.9 [+8.3,+9.5] / +10.0 [+9.4,+10.6] / +10.5 [+9.9,+11.1] ; mean +9.8 |
| tc_edges_only | 16 | -0.4 [-1.0,+0.1] / +0.7 [+0.1,+1.2] / +1.1 [+0.5,+1.6] ; mean +0.4 |
| tc_edges_only | 32 | +3.9 [+3.3,+4.4] / +4.7 [+4.1,+5.2] / +4.7 [+4.1,+5.3] ; mean +4.4 |

### E2 paired diff ours - row, recovery pp: per seed value [95% CI] ; mean

| row | K | diff |
|---|---|---|
| recsae_act | 16 | +4.5 [+1.7,+7.8] / +7.5 [+4.6,+10.3] / +4.2 [+1.5,+7.2] ; mean +5.4 |
| recsae_act | 32 | +6.6 [+3.9,+9.8] / +9.5 [+6.7,+12.2] / +6.3 [+3.6,+9.2] ; mean +7.5 |
| recsae_ig | 16 | +3.1 [+0.4,+6.3] / +6.2 [+3.3,+9.0] / +3.2 [+0.4,+6.3] ; mean +4.2 |
| recsae_ig | 32 | +4.7 [+2.2,+7.8] / +7.3 [+4.6,+10.0] / +4.3 [+1.6,+7.1] ; mean +5.4 |
| loo | 16 | +12.8 [+11.4,+14.1] / +14.5 [+13.2,+15.7] / +13.6 [+12.2,+14.8] ; mean +13.6 |
| loo | 32 | +12.9 [+11.6,+14.2] / +13.8 [+12.6,+15.1] / +13.0 [+11.5,+14.3] ; mean +13.2 |
| tc_edges_only | 16 | +11.8 [+10.6,+13.1] / +12.1 [+10.9,+13.3] / +12.3 [+11.1,+13.4] ; mean +12.1 |
| tc_edges_only | 32 | +12.6 [+11.4,+13.9] / +13.0 [+11.8,+14.3] / +12.6 [+11.3,+13.9] ; mean +12.7 |

### Concept AUC M1 (coarse genre), mean ± sd

| unit | s0 / s1 / s2 | mean ± sd |
|---|---|---|
| recsae latents (k=8, 1024) | 65.1 / 64.8 / 64.8 | 64.9 ± 0.2 |
| tc | 67.8 / 64.7 / 69.2 | 67.2 ± 2.3 |
| sae | 64.2 / 65.1 / 64.6 | 64.6 ± 0.5 |
| saestd | 64.0 / 65.2 / 65.1 | 64.8 ± 0.7 |
| pca | 67.2 / 67.7 / 68.2 | 67.7 ± 0.5 |
| neurons | 71.3 / 72.4 / 72.8 | 72.2 ± 0.8 |
| random | 67.1 / 66.5 / 66.0 | 66.5 ± 0.6 |
| probe | 87.3 / 86.6 / 87.0 | 87.0 ± 0.4 |

## Differences vs the teammate's 1-seed numbers (README table and experiment_summary section 5) larger than 2 points

Mean of 3 seeds here minus teammate (pp); only cells with |diff| > 2.

| quantity | K | teammate | here (3-seed mean) | diff |
|---|---|---|---|---|
| E1 ours | 4 | 24.3 | 29.0 | +4.7 |
| E1 ours | 8 | 34.2 | 38.7 | +4.5 |
| E1 ours | 16 | 45.4 | 48.1 | +2.7 |
| E1 ours | 32 | 54.3 | 56.3 | +2.0 (not > 2) |
| E1 RecSAE (act) | 4 / 8 / 16 / 32 / 64 | 34.5 / 40.4 / 45.8 / 51.5 / 56.5 | 38.9 / 47.0 / 51.0 / 55.5 / 59.2 | +4.4 / +6.6 / +5.2 / +4.0 / +2.7 |
| E1 RecSAE + our ranking | 4 / 8 / 16 / 32 / 64 / 128 | 38.8 / 42.2 / 45.3 / 49.3 / 53.7 / 58.2 | 43.4 / 47.6 / 50.1 / 53.4 / 57.1 / 60.8 | +4.6 / +5.4 / +4.8 / +4.1 / +3.4 / +2.6 |
| E1 TRACE (vs loo) | 4 | 21.9 | 22.1 | none |
| E2 (all rows, K=16) | 16 | ours 44.5, RecSAE 38.3, RecSAE+rank 39.3, TRACE 32.6, no-own 25.1 | 44.2, 38.8, 40.1, loo 30.6, 25.2 | all within 2.0 |

Reading: the E1 curves moved up for both ours and RecSAE (RecSAE more), so the teammate's "ours clearly better from K>=32" shrinks to +0.8 (act) / +2.9 (ig) at K=32; the K=16 tie became RecSAE ahead by 2-3 pp. E2 is reproduced.
