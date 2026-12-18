# SPINRec as the 11th film-level explainer

Setting: SASRec, 3000 held users, candidates = last 12 films, target t = model top-1, 4 datasets x 3 seeds (12 runs), values x100.

| | SPINRec | KernelSHAP | IG-input |
|---|---|---|---|
| cost per user | 8 baselines x 10 steps = 80 grads + 40 fwd | 4096 fwd (exact) | 20 grads |
| baseline | real user history | other films deleted | zero embedding |

## Full table (columns ours>m / ours<m = runs of 12 with significant paired CI)


### del_flip@3 (x100)      ml1m   baby    pet   elec    avg   ours>m ours<m
      spinrec         89.6   85.1   86.4   87.8    87.2       0    12
      kernel_shap     88.0   82.4   85.1   85.6    85.3       0    12
      ig_input        84.7   82.6   85.2   85.8    84.6       0    12
      loo             85.8   80.3   84.9   83.7    83.7       0    12
      grad_x_input    72.6   81.7   85.2   84.8    81.1       0    10
      latest          84.1   75.7   79.2   80.0    79.8       0    12
      rollout         83.0   75.0   77.0   81.4    79.1       0    12
      grad_sam        74.1   68.1   75.6   76.6    73.6       0    10
      ours            71.7   67.0   71.9   73.7    71.1              
      attention       58.5   45.9   48.1   49.2    50.4      12     0
      random          41.5   41.0   38.9   36.7    39.5      12     0

### ins_top1@3 (x100)      ml1m   baby    pet   elec    avg   ours>m ours<m
      kernel_shap     57.1   57.8   63.2   66.4    61.1       0    12
      loo             51.3   55.2   64.6   67.6    59.6       0    12
      spinrec         52.6   55.6   62.5   66.4    59.3       0    12
      ig_input        49.6   55.3   63.5   66.4    58.7       0    12
      grad_x_input    35.2   56.9   65.7   68.2    56.5       2     9
      rollout         48.4   47.3   52.4   59.7    52.0       0    11
      latest          48.3   45.8   50.8   56.4    50.3       0    10
      grad_sam        38.8   45.3   53.7   55.0    48.2       0    10
      ours            37.6   42.5   48.0   50.6    44.7              
      attention       25.1   25.2   23.9   28.6    25.7      12     0
      random          17.2   23.2   24.2   23.2    22.0      12     0
spinrec - kernel_shap  del_flip@3: mean +2.0  above 10/12  below 0/12
spinrec - ig_input     del_flip@3: mean +2.7  above 11/12  below 0/12
spinrec - kernel_shap  ins_top1@3: mean -1.9  above 0/12  below 6/12
spinrec - ig_input     ins_top1@3: mean +0.6  above 3/12  below 1/12


## Paired: SPINRec minus method (user-paired bootstrap CI, per run)

| metric | vs | mean diff (pts) | runs SPINRec sig. above | sig. below |
|---|---|---|---|---|
| DEL@3 flip | KernelSHAP | +2.0 | 10/12 | 0/12 |
| DEL@3 flip | IG-input | +2.7 | 11/12 | 0/12 |
| INS@3 top-1 | KernelSHAP | -1.9 | 0/12 | 6/12 |
| INS@3 top-1 | IG-input | +0.6 | 3/12 | 1/12 |

## Notes

- Implementation: evals/items.py `spinrec()`. Item embeddings are interpolated, z + a(e - z), a at 10 midpoints; z = embedding of a history drawn at random from the training (fit) users, a fresh draw per baseline and user. Attribution = (grad * (e - z)) summed over the embedding dim, last 12 positions. Same code path as ig_input.
- Baseline selection as in the paper: the map with the best counterfactual fidelity is kept. Metric is not named in the paper; here = mean over k=1..5 of the val(t) drop after deleting the map's top-k films. kappa=8, J=10 are our choices (paper: plateau near kappa=10; J not reported).
- Caveat: the selection criterion is a deletion test, so a gain on DEL is partly by construction (a deletion-family metric). INS, which is not optimized, shows SPINRec ~ IG-input < KernelSHAP. Ranking by DEL alone overstates it.
- SPINRec beats KernelSHAP on DEL@3 (87.2 vs 85.3, 10/12 runs significant) but not on INS@3 (59.3 vs 61.1, KernelSHAP better in 6/12). Ours (tc circuit) stays below both in all 12 runs.
- Run: partial runs `python -m evals.items D --seed S --methods spinrec,ig_input,kernel_shap,ours` merge into the existing out/items_*.json (old rows kept; re-run rows overwritten). The re-run old rows reproduced the stored ones up to max |diff| 8.2e-4 (about 1-2 users of 3000 flipping, GPU nondeterminism); ours to 4e-8.
- Random baselines are seeded (seed + batch index), so SPINRec is reproducible per seed.
