# Supervised baseline: genre directions (diff-in-means) vs our tc concepts

## Comparison rule (written before the 12 runs were looked at)

| item | rule |
|---|---|
| unit of comparison | one run = dataset x seed; 4 x 3 = 12 runs |
| per-run win / loss | deletion, type match: user-paired bootstrap CI of (ours - other) excludes 0 (above = ours wins, below = ours loses), as concept_table.py. Steering: no per-user CI, sign of (tc gain - genre_dir gain) in top-10 share |
| overall verdict | Wilcoxon over the 12 per-run differences: p < .05 and mean > 0 = **ours wins**; p < .05 and mean < 0 = **ours loses**; else **tie** |
| metrics | del_flip@1/3/5 and del_drop@5 (higher = better explanation), match@1/3 (type match), steering top-10 share (higher = stronger concept) |
| type match | genre_dir: by construction (unit label = its genre, 100% labelled): not evidence, only listed |
| always reported | every outcome, including genre_dir beating ours |

## Definition (choices made)

| item | choice |
|---|---|
| direction | per layer, last position, MLP output (where tc decoder writes); v_g = unit(mean over FIT users with top-1 label g - mean over all fit users); 2 layers x G genres; genres with < 5 fit users dropped |
| labels | evals.concept.labels (coarse), label of the model top-1; fit users' top-1 from the model on fit_x |
| delete | h_k -= (p_g - m_g) v_g, m_g = fit-user mean projection; selected directions edited at once (directions overlap, so projections are not exactly m_g afterwards); real model, reconstruction error untouched (nothing is reconstructed) |
| genre_dir ranking | signed IG over the (layer, g) projections: path from all projections at m to actual (h(a) = h - (1-a) sum_g (p_g-m_g) v_g, 10 midpoints, same objective rank1 and same other-node treatment as tc) |
| genre_dir_act | ranked by p_g - m_g (tc_act: z; z >= 0 so size = distance from 0, here distance from the mean, signed) |
| genre_dir_random | random (layer, g), control |
| steering | genre_dir: direction of g, layer chosen by lift on half A (as tc picks its unit), projection set to its 99th percentile over FIT users (tc/neurons/tc_random use half-A 99th pct, unchanged) |
| recompute | all rows of concept_del / steer rerun with identical settings into out/*_gd.json (old out/ json untouched; tables read *_gd.json) |

Reproduction of old rows (ml1m s0 checked): see notes below.

## Result: mean over 12 runs (ours vs genre_dir vs neurons_ig vs tc_random)

Wins = runs (of 12) where ours is significantly above (>) / below (<) the row, user-paired bootstrap CI. Verdict = rule above (Wilcoxon).

| metric | ours | genre_dir | genre_dir_act | neurons_ig | tc_random | ours vs genre_dir (>/<) | verdict vs genre_dir | verdict vs genre_dir_act |
|---|---|---|---|---|---|---|---|---|
| del_flip@1 % | 17.0 | **30.3** | 24.0 | 13.0 | 4.9 | 0 / 12 | **loses** (w p=.0005) | loses (.0034) |
| del_flip@3 % | 29.4 | **53.5** | 42.3 | 23.4 | 10.4 | 0 / 12 | **loses** (.0005) | loses (.0068) |
| del_flip@5 % | 35.9 | **63.7** | 50.2 | 29.4 | 14.2 | 0 / 12 | **loses** (.0005) | loses (.0068) |
| del_drop@5 (val) | 0.5 | **1.0** | 0.7 | 0.4 | 0.0 | 0 / 12 | **loses** (.0005) | tie (.11) |
| match@1 % (genre_dir by construction) | 34.0 | 24.4 | 30.9 | 30.3 | 18.8 | 7 / 3 | wins (.043, marginal) | tie (.34) |
| match@3 % (by construction) | 55.6 | 38.3 | 47.8 | 50.4 | 42.3 | 9 / 1 | wins (.007) | wins (.044) |
| steering top-10 share % (before 6.2) | 8.2 | **10.7** | n/a | 7.8 | 6.2 | tc gain < genre_dir gain in 11/12 runs | **loses** (t p=.003; mean gain 2.0 vs 4.5 pts) | n/a |

Per dataset (mean of 3 seeds), del_flip@5 %: ml1m ours 55.4 / genre_dir 72.3; baby 33.0 / 81.4; pet 29.2 / 49.6; elec 25.9 / 51.6.
Steering per dataset (ours / genre_dir / before): ml1m 14.0 / 19.0 / 7.6; baby 5.3 / 8.5 / 4.6; pet 5.5 / 6.4 / 5.1; elec 8.2 / 8.8 / 7.4.

## Notes

- Outcome: the supervised genre direction beats our tc concepts on deletion (all 12 runs, every K) and on steering. Ours only keeps the type-match rows, and there genre_dir is matched by construction, so that win says only that IG-ranked genre directions are often not the genre of the recommended item (the top-IG direction is the one pushing the top-1 up, not necessarily its own genre), not that tc is more aligned.
- Both effects are expected from the setup: a direction is one dense vector per genre (strong, many-neuron edit, removes the whole component); a tc feature is one sparse atom of a split genre. The comparison does not control edit size (norm of the change); not done.
- Keeps the previous framing: ours > neurons_ig, tc_act, tc_random on deletion; genre_dir needs genre labels and is not unsupervised.
- Reproduction of old rows (all 12 runs, all rows, recomputed with identical settings into *_gd.json): del_flip / del_rank / labelled identical to <= 0.0003 (one user in 3000); del_drop within ~0.3% relative and match within ~1 pt in a few runs (GPU float differences between cards; ml1m s0 rerun on this card is bit-identical to itself). Steering means of old rows identical (ml1m s0 checked). Tables use the *_gd.json for every row, so all comparisons come from one run.
- Genres with < 5 fit users are dropped (none were in the ml1m s0 steer run; skipped list per run in steer_*_gd.json "skipped_genre_dir").
- NDCG / accuracy loss: steer.py reports no such metric; none added.

## Controls (norm-matched, label without model output)

Code: `evals/concept_del.py` / `evals/steer.py` with `--suffix _gdc` (-> `*_gdc.json`, rows of `_gd` unchanged + 2 new rows); driver `out/logs/rc_gdc.sh`; `analysis/concept_table.py` prefers `_gdc`.

| item | choice |
|---|---|
| genre_dir_nm (deletion) | genre_dir IG ranking, same K directions; the whole edit (change added to the MLP outputs, **L2 norm over both layers jointly**, per user and K) multiplied by one scalar s = min(1, ‖tc edit‖ / ‖genre_dir edit‖). tc edit = decoder delta of deleting our top-K tc concepts, same joint norm. Never scaled up |
| genre_dir_nm (steering) | same, genre_dir steering edit (one layer) scaled to the norm of the tc steering edit of that user |
| approximation | s is fixed from an unscaled pass; with s < 1 the layer-2 projections shift, so the realised norm is a bit below the target (K=3 mean norms: ours 1.32, genre_dir unscaled 2.47, genre_dir_nm realised 1.13) |
| genre_dir_hist | fit-user label = majority genre of the last 12 history items (ties: first in label list; no labelled item = no label); v_g, m_g, q99 rebuilt from it; IG-ranked as genre_dir; steering layer picked by lift on half A. 2 of the steered labels (over 12 runs) skipped for < 5 fit users |
| not scaled up | share of users where ours' edit is larger than genre_dir's (so genre_dir is NOT scaled), deletion K=1/3/5/10: 24 / 18 / 15 / 12 %; steering: 10 % |
| norms (mean) | del K=3: ours 1.32, genre_dir 2.47; K=5: 1.56 vs 3.43; steering: tc 0.75 vs genre_dir 1.72 |

Mean over 12 runs. Wins (>/<) = runs where ours is significantly above / below the row (user-paired bootstrap CI); p = Wilcoxon over 12 per-run differences (rule above).

| metric | ours | genre_dir | genre_dir_nm | genre_dir_hist | ours vs genre_dir (>/<) | vs genre_dir_nm (>/<) , verdict | vs genre_dir_hist (>/<) , verdict |
|---|---|---|---|---|---|---|---|
| del_flip@1 % | 17.0 | 30.3 | 18.7 | 27.3 | 0 / 12 | 4 / 5, tie (.34) | 0 / 12, loses (.0005) |
| del_flip@3 % | 29.4 | 53.5 | 30.4 | 49.5 | 0 / 12 | 6 / 5, tie (.73) | 0 / 12, loses (.0005) |
| del_flip@5 % | 35.9 | 63.7 | 35.9 | 60.7 | 0 / 12 | 7 / 5, tie (.97) | 0 / 12, loses (.0005) |
| steering top-10 gain (pts; before 6.2) | 2.0 | 4.5 | 1.9 | 4.8 (label-paired, 2 labels skipped) | tc < genre_dir in 11/12 | tc > nm in 6/12, tie (t .45, w .85) | tc > hist in 0/12, loses (t .0017) |

Steering absolute top-10 share (%): ours 8.2, genre_dir 10.7, genre_dir_nm 8.1, genre_dir_hist 11.0.

Old rows vs `_gd` (new GPU: RTX 4090 gpu6, torch 2.15 vs earlier torch 2.7): del_flip / del_rank / labelled max |diff| 0.0003 (1 user in 3000); match max 0.011; del_drop within 13 % relative in the worst row (genre_dir_random, values ~0), other rows within ~1 %; steering means max |diff| 1e-5.

### Conclusion

- Norm matching removes genre_dir's lead on deletion (flip@5 35.9 vs 35.9; 4-7 wins / 5 losses of 12, tie) and on steering (gain 2.0 vs 1.9): the advantage is edit size, not a better direction; ours is not better either (tie), at the same norm.
- Removing the model-output label barely matters: genre_dir_hist keeps almost all of the lead (flip@5 60.7 vs 63.7, steering gain 4.8 vs 4.5), loses to it in 12/12 runs: the lead does not come from using the model's own prediction.
- Caveat: genre_dir edits are about 2x larger in norm at K=3-5 and ours is the larger edit in only 12-24 % of users (those are not scaled up); norm is one confound handled, the one-vs-many-neuron structure of the edit is not.
