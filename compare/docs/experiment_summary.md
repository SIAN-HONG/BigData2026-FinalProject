# Experiment Summary (2026-12-09, ML-1M only)

## 1. Datasets

All three codebases use GroupLens MovieLens-1M. The raw data is the same `ratings.dat` (6,040 users, about 1 million ratings). Each one preprocesses it differently:

| | Our project (RecCircuit) | TRACE | RecSAE |
|---|---|---|---|
| Which ratings are kept | All (1–5 stars all count as watched) | All | **Only 4 stars and above** |
| Filtering rule | Each movie rated at least 5 times | 5-core (each user and movie at least 5 times) | 5-core |
| Users | 6,040 | 6,040 | 6,032 |
| Movies | 3,416 | 3,416 | 3,125 |
| Interactions | 999,611 | 999,611 | 574,197 |
| Max sequence length | 100 | 100 | 20 |
| SASRec size | 2 layers, 2 heads, 64 dims | 2 layers, 2 heads, 64 dims | 1 layer, 1 head, 64 dims |

- Our data is identical to TRACE's (same users, movies, and interactions). The model size is the same too.
- RecSAE keeps only "liked" ratings. It has almost half the data and a smaller model. So its scores cannot be compared directly with ours. To compare, we redo RecSAE's "method" on our model.
- Our project also splits the 6,040 users in two. 3,035 users are used to train the dictionary and compute means. 3,005 users are held out for evaluation (E1/E2 each sample 3,000 users).
- The three Amazon datasets in the slides (Baby, Pet, Electronics) are not run this time.

## 2. Our own method: can we reproduce the slide numbers?

### What we did
1. First, we trained from scratch with the code on GitHub (our own training run).
2. After the teammate pushed the slide model to GitHub, we reran E1/E2 with the teammate's model.

### Results
- **The code itself reproduces.** We reran with the teammate's model on our machine. The numbers match the teammate's uploaded result files exactly. Only the random baseline differs, by 0.6 points (different GPU random numbers).
- **But the teammate's uploaded results do not match the slides:**

| E2 recovery ratio (K=16, ML-1M) | Slides | Teammate's uploaded model | Our own from-scratch run |
|---|---|---|---|
| neurons | 44.6 | 44.6 ✓ | 43.2 |
| PCA | 38.4 | 38.4 ✓ | 36.1 |
| SAE | 38.1 | 38.4 | 37.5 |
| SAE (std) | 39.9 | 40.1 | 39.1 |
| **ours** | **45.6** | **44.5** | **42.7** |

| E3 naming score AUC (ML-1M) | Slides | Teammate's uploaded results |
|---|---|---|
| neurons | 71.6 | 69.9 |
| PCA | 59.9 | 60.1 |
| SAE | 66.6 | 68.6 |
| SAE (std) | 70.4 | 70.5 |
| **ours** | **67.6** | **75.8** |

- In plain words: the methods that need no training (neurons, PCA) match exactly, so the recommender model is the same. The methods that train a dictionary (ours, SAE) do not match. So the uploaded dictionary is not the version used for the slides.
- Effect: with the uploaded version, on ML-1M E2 ours is 44.5, **slightly below neurons at 44.6** (a tie). This conflicts with the slide claim of "best on every dataset". On E3, ours becomes first instead.
- Our own from-scratch run gives different numbers again (ours 42.7 vs neurons 43.2). So **results vary by about 1–3 points with training randomness**, and the ranking is not stable enough.
- The Terminator example in the slides (74% recovered) does not hold on our own trained model (the same user's top recommendation becomes a different movie). It holds only on the original model.
- To do: ask the teammate to confirm and upload the dictionary version used for the slides.

## 3. TRACE (RecSys '26) reproduction

### What it does
It finds the fewest movies to change so that the recommendation changes.
- push-out: push the original top-1 out.
- bring-in: pull a movie ranked 2–50 up to top-1.
Compared against: GECE (genetic algorithm), Greedy, Random (random edits).

### Comparison with the original paper (SASRec / ML-1M, 3 random seeds, 500 users each)

| | Our rerun | Original paper | Consistent? |
|---|---|---|---|
| SASRec accuracy HR@10 / NDCG@10 | 0.3079 / 0.1775 | 0.3079 / 0.1775 | ✓ identical |
| bring-in TRACE success rate | 0.898 | about 0.92 | ✓ close |
| bring-in TRACE queries | 1088 | about 1100 | ✓ |
| bring-in TRACE avg. movies changed | 2.23 | about 2.18 | ✓ |
| bring-in TRACE ΔNLL (lower = more natural) | 0.105 | 0.1285 | ✗ off by about 0.02 |
| bring-in GECE success rate / ΔNLL | 0.261 / 0.588 | about 0.27 / 0.582 | ✓ |
| bring-in Greedy success rate | 0.600 | about 0.61 | ✓ |
| push-out TRACE success rate / movies changed / ΔNLL | 1.0 / 1.0 / −0.019 | 1.0 / 1.0 / −0.021 | ✓ |
| push-out TRACE queries | 134 | about 105 | slightly more |
| push-out GECE success rate / queries / movies changed / ΔNLL | 1.0 / 332 / 2.02 / 0.121 | about 0.95 / 560 / 3.03 / 0.025 | ✗ far off |

("about" = the paper only plots these in figures, so we read them off the figures.)

**Plain conclusion**: The paper's main claim ("TRACE has the highest success rate, the fewest queries, and the most natural edits") reproduces. Two sets of numbers do not match (bring-in ΔNLL, push-out GECE).
**Possible causes**: the repo lacks the `adam-mini` package (we installed it ourselves, the version may differ). The user count setting and GECE parameters have not been checked against the paper one by one.

## 4. RecSAE (arXiv 2411.06112) reproduction

### What it does
It trains a sparse autoencoder (SAE) on the "user vector" that SASRec outputs at the end. It splits the vector into thousands of "concepts" that can be named.
Main check: recommend with the SAE-reconstructed vector, and see how much accuracy drops.

### Comparison with the original paper (RecSAE's own data, ML_1MTOPK)

| | Our rerun | Original paper / repo |
|---|---|---|
| Data statistics | 6,032 / 3,125 / 574,197 | Same ✓ |
| SASRec NDCG@10 | 0.0884 | repo comment 0.0882 ✓; paper table 0.1049 |
| NDCG@10 after SAE reconstruction (paper setting k=8) | 0.0768 (87% kept) | 0.0973 (about 93% kept) |
| NDCG@10 after SAE reconstruction (repo setting k=32) | 0.0877 (99% kept) | — |

**Plain conclusion**: Our numbers match the repo author's, but fall short of the paper table (the paper's SASRec itself is higher). The paper setting and the repo script setting also contradict each other (k=8 vs k=32). The paper table numbers come from reading the paper abstract, so they still need to be checked against the PDF text.
We also fixed a few old-numpy usages (`np.object`, `np.int`, `np.float`). This does not affect the results.
The LLM naming part (the paper uses Llama-3-8B) is not done yet.

## 5. Comparing ours vs TRACE vs RecSAE with the slides' evaluation criteria

Same SASRec (the teammate's upload), same 3,000 users, same evaluation code.

- TRACE → the movies it changes are ranked first, then converted into "attention paths" in our circuit.
- RecSAE → train the SAE on the final user vector with the paper setting (k=8, 1024 concepts), and keep K concepts.

### E1 Ranking: keep only K units; how much of the top-10 recommendation stays the same

| K | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| **ours** | 24.3 | 34.2 | **45.4** | **54.3** | **63.9** | **72.1** |
| RecSAE | 34.5 | 40.4 | 45.8 | 51.5 | 56.5 | 60.8 |
| RecSAE + our ranking method | **38.8** | **42.2** | 45.3 | 49.3 | 53.7 | 58.2 |
| TRACE | 21.9 | 29.8 | 39.1 | 46.5 | 51.6 | 54.4 |

In plain words: with very few units kept, RecSAE is better. At K=16 it is a tie. With more units (≥32), ours is clearly better. TRACE is the worst.

### E2 Recovery: delete the most important movie, then put back K=16 units; how much of the score is recovered

| | Recovery ratio | Gap to ours (95% CI) | Without the deleted movie's own path |
|---|---|---|---|
| **ours** | **44.5** | — | **25.1** |
| RecSAE + our ranking method | 39.3 | −5.2 (−8.0 ~ −2.5) | N/A* |
| RecSAE | 38.3 | −6.2 (−9.2 ~ −3.4) | N/A* |
| TRACE | 32.6 | −11.9 (−13.1 ~ −10.6) | 4.6 |

\* RecSAE concepts have no position, so we cannot separate "the deleted movie's own path".

In plain words: **on E2 we beat TRACE and RecSAE, and the gaps are statistically significant**. TRACE can only say "which movie matters". It cannot say how the effect is passed along. So once we remove that movie's own path, it recovers almost nothing (4.6).

**Note (extra check on 2026-12-12)**: The TRACE row is almost the same as "leave-one-out influence" (remove each movie in turn and see how much the top-1 drops). At K=16, E1 is 39.1 for both, and E2 is 32.6 for both. The reason: on our SASRec, TRACE changes only 1 movie each time (average edit count 1.0, success rate 100%). That movie is usually the one ranked first by leave-one-out. The other positions are also ranked by leave-one-out. So most of TRACE's score actually comes from leave-one-out, not from TRACE's own search.

### E3 Names: LLM naming score (done 2026-12-12)

The method is exactly the same as our E3 (`code/evals/naming.py` stages 2–4 are unchanged; Qwen2.5-VL-7B is both the namer and the judge). RecSAE's units are the concepts of the SAE above (1024 of them). The selection rule also follows ours: a concept is eligible if it appears in the top 8 (ranked by IG) of the E1 users in ≥1% of cases. 188 are eligible, and 60 are sampled at random.

| E3 AUC (50 = random guess) | AUC [95% CI] | After shuffling names | Share with AUC ≥ 70 |
|---|---|---|---|
| **ours (rerun on our machine)** | **75.7** [71.0, 80.0] | 47.2 | 60% |
| ours (teammate's uploaded results) | 75.8 [71.2, 80.1] | 46.4 | 62% |
| RecSAE | 69.5 [65.6, 73.5] | 49.2 | 47% |
| neurons (teammate's upload) | 69.9 | 51.5 | 48% |
| SAE (teammate's upload) | 68.6 | 50.4 | 45% |
| PCA (teammate's upload) | 60.1 | 50.0 | 22% |

- ours − RecSAE = **+6.2 [+0.3, +12.2]** (unpaired bootstrap, the same algorithm as naming.py). The CI just excludes 0, so it is **barely significant**.
- RecSAE vs neurons/SAE: no significant difference (gaps within ±1 point, CI about ±7).
- Rerunning ours on our machine with the teammate's context file gives 75.7 (teammate 75.8), so **E3 reproduces**.
- Result files: `compare/out/naming_ml1m_s0_d0_rank1_*` (RecSAE), `compare/out_e3_tc/` (ours rerun); code `compare/naming_recsae.py`.

## 5-3. Path-based methods in our evaluation: PGPR, PEARLM E1/E2 (2026-12-12)

**Goal**: The professor suggested comparing with "path-based explanations". PGPR and PEARLM are themselves separate recommendation models, so we cannot open up SASRec's internals with them. We convert them the same way as TRACE: first give each watched movie an "importance score", then convert it into attention paths in our circuit (`rank.from_items`).

**How we score**: For SASRec's top-1 recommendation t, we list all three-step paths in the knowledge graph "user → watched movie i → middle node → t" (the same path shape used to train both models):
- Shared entity: i and t have the same director, actor, genre, composer, writer… (the same relation)
- Collaborative path: another user watched both i and t (using only the hopwise training-set watch records)

Each path is scored by that model's own score. Each movie takes its best path:
- PEARLM: the language model's log P(relation → middle node → relation → t ｜ user watched i). The full path is padded with EOS to 9 tokens, with the same token types as in training. For collaborative paths, we first keep the top 64 users by model probability.
- PGPR: the policy network's two-step probabilities, multiplied: from "arrived at i" to the middle node, then to t. It uses its own action space (TransE prunes it to 250 actions, so some paths cannot be reached), with dropout off. Each movie scores at most its top 16 middle nodes.

Movies that have a path are ranked first by score. The other movies (not in the knowledge graph, or no path found) are ranked by leave-one-out, the same rule as TRACE. Coverage: 86% of history positions have a path for PGPR, and 88% for PEARLM. 94% of top-1 recommendations are in the knowledge graph.

**E1 (same 3,000 users): keep only K units; how much of the top-10 stays the same**

| K | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| **ours** | **24.3** | **34.2** | **45.4** | **54.3** | **63.9** | **72.1** |
| leave-one-out (≈ TRACE) | 21.9 | 30.0 | 39.1 | 46.4 | 51.5 | 54.3 |
| PEARLM | 18.8 | 22.5 | 28.3 | 35.8 | 43.8 | 50.4 |
| PGPR | 16.5 | 18.5 | 21.5 | 27.0 | 35.8 | 46.3 |
| random movie ranking (lower bound) | 15.7 | 16.6 | 18.6 | 22.6 | 29.7 | 40.2 |

**E2: delete the most important movie, then put back K units; how much of the score is recovered**

| | K=16 recovery [95% CI] | ours − it | Without the deleted movie's own path | K=32 recovery |
|---|---|---|---|---|
| **ours** | **44.5** [43.1, 46.0] | — | **25.1** | **48.1** |
| leave-one-out (≈ TRACE) | 32.6 [31.1, 34.2] | +11.9 [+10.6, +13.1] | 4.5 | 35.8 |
| PEARLM | 14.7 [13.2, 16.0] | +29.8 [+28.3, +31.4] | −0.4 | 19.3 |
| PGPR | 7.2 [6.1, 8.3] | +37.3 [+35.8, +38.9] | 0.2 | 11.6 |
| random movie ranking (lower bound) | 2.7 | +41.8 | 0.5 | 5.2 |

Share of cases where the deleted movie (the most influential one in SASRec) lands in the method's top 3: leave-one-out 80%, PEARLM 30%, PGPR 15%, random 5.5%.

**Plain conclusion**:
- Both path methods beat random, and PEARLM beats PGPR. But both **clearly lose to ours, and also to leave-one-out**. The gaps are highly significant.
- Reason: knowledge-graph paths say "these two movies are related in meaning" (same director, same genre, watched by the same group of people). They do not say "which movie SASRec actually relied on for this recommendation". They are after-the-fact stories from a different model. They are **not faithful** to SASRec's internal computation. This supports our method's selling point: find the real influence paths directly from inside the model.
- Limitation: path methods were not designed to explain another model. The conversion here is our own choice (using their own scores to rank the paths to SASRec's top-1). We can state this clearly in the slides.
- Code: `compare/export_targets.py` (export users and top-1) → `baselines/hopwise/repro/path_scores.py` (scoring in the hopwise environment) → `compare/eval_paths.py` (E1/E2). Results: `compare/out/paths_ml1m.json`; log: `compare/logs/paths_ml1m.log`. The numbers for ours and leave-one-out are exactly the same as in `baselines_ml1m.json`. This confirms the same model, the same users, and the same evaluation.

## 5-2. Path-based baselines: PGPR, PEARLM (hopwise reproduction)

**What they do**: On a knowledge graph (user—movie—director/actor/genre…), they find a path "user → watched movie → shared entity → recommended movie". The path itself is the explanation. PGPR walks paths with reinforcement learning. PEARLM uses a small language model (distilgpt2) to "generate" paths directly.

**Setup**: hopwise (the CIKM '25 tutorial framework, MIT) provides the ML-1M Small knowledge graph (6040 users, 2977 movies, 930K interactions; the paper has 2984 movies, 932K interactions). Each user's history is split 60/20/20 by time, and all movies are ranked to take the top 10. PGPR first trains TransE as the graph embedding, then trains 50 epochs (early stop at epoch 18). PEARLM trains 3 epochs with the original author's repo settings (hopwise's default of 300 epochs is estimated at 21 hours).

**NDCG is computed differently**: In the original author's repo (pathlm/evaluation/utility_metrics.py), the NDCG denominator uses only "the hit movies in the recommendation list". It assumes the hits are ranked first, so the numbers come out high. hopwise uses the standard formula, with all the movies that should be hit in the test set in the denominator. We computed both, shown below (MRR / Precision / Recall use the same formula on both sides):

| ML-1M test set top-10 | NDCG (standard) | NDCG (original author's) | MRR | Precision | Recall |
|---|---|---|---|---|---|
| PGPR, our run | 0.061 | 0.187 | 0.140 | 0.054 | 0.028 |
| PGPR paper Table 4 | — | 0.28 | 0.21 | 0.08 | 0.03 |
| PEARLM, our run | 0.051 | 0.174 | 0.143 | 0.038 | 0.020 |
| PEARLM improved version (generation settings changed to the original author's 30 paths / 30 beams, best at epoch 1) | 0.075 | 0.224 | 0.182 | 0.058 | 0.034 |
| PEARLM paper Table 4 | — | 0.44 | 0.31 | 0.13 | 0.08 |
| (reference) TransE, our run | 0.113 | — | 0.225 | 0.101 | 0.056 |

**Plain conclusion**:
- PGPR: with the same NDCG formula, the gap shrinks a lot. Recall matches the paper. The other metrics are about 2/3 of the paper's. The gap may come from hopwise's implementation differing from the original author's, and from slight dataset differences.
- PEARLM improved version (`repro/pearlm_long.yaml`): the generation settings are changed to the original author's repo values (30 paths per user, beam 30, 5 groups, diversity penalty 0.3). Training is capped at 20 epochs, and stops when the validation score does not improve 3 times in a row. Validation NDCG by epoch is 0.094, 0.072, 0.063, 0.048, 0.042. The first epoch is best. After that, the training loss keeps dropping while the validation score keeps falling. This is overfitting. So the low first result was mainly a generation-setting problem, not too little training. Test result: original author's formula NDCG 0.224, MRR 0.182. This already beats PGPR, but is still about half of the paper.
- PEARLM (first version, 3 epochs, hopwise default generation settings): it did not reproduce the paper's numbers. All metrics are clearly low, even worse than PGPR. There are three possible causes, none verified yet: only 3 epochs of training (loss was still dropping); hopwise by default generates only 10 paths per user with beam 20 (the original author uses beam 30); and the way of sampling 250 training paths per user is different.
- All three KG methods have lower accuracy than the pure collaborative-filtering TransE. This also fits the paper's observation: in the paper, PGPR is only about as good as CKE and KGAT.
- Result files: `baselines/hopwise/repro/logs/{pgpr,pearlm,reeval_pgpr,reeval_pearlm}.log`; the script that recomputes both NDCGs is `baselines/hopwise/repro/eval_both_ndcg.py`.

## 5-4. Comparing ours vs RecSAE on RecSAE's own benchmark (2026-12-12)

**Method**:
- We use RecSAE's data (ML_1MTOPK), the author's trained SASRec, and the author's trained SAEs (paper setting k=8 / 1024 concepts, and repo script setting k=32 / 2048 concepts).
- Evaluation follows ReChorus: 2,874 test cases (from 226 users). Each case's history is the previous 20 movies. We rank all movies and mask the movies the user has already watched.
- We convert the author's SASRec weights into our model class. The only differences are post-LN, ReLU, no output projection, and positions counted back from the latest one.
- **Checking the conversion**: Our NDCG@10 is **exactly the same** as ReChorus's log: SASRec 0.0884; k=8 reconstruction 0.0768; k=32 reconstruction 0.0877.
- Our dictionary uses the original settings (512 features, topk 16). Training data is up to 50 train-history entries per user, using only the MLP at the last position (in this model only the last position is the user vector).
- CIs resample by "user", and the cases of one person are drawn together.
- Code: `compare/recsae_bench/` (`verify.py`, `bench.py`, `e3.py`); results in `out/bench.json`, `out_e3/`.

**RecSAE paper's own metric: keep only K units (set the rest to the mean); how much test NDCG@10 remains** (original model 0.0884)

| K | 4 | 8 | 16 | 32 | 64 | 128 | Keep all |
|---|---|---|---|---|---|---|---|
| **ours** | 0.0617 | 0.0665 | 0.0757 | 0.0865 | 0.0880 | 0.0875 | 0.0876 |
| RecSAE k=8 (paper setting) | 0.0653 | 0.0682 | 0.0752 | 0.0776 | 0.0791 | 0.0785 | 0.0768 |
| RecSAE k=32 (repo setting) | 0.0577 | 0.0723 | 0.0825 | 0.0893 | 0.0882 | 0.0873 | 0.0877 |

- ours − RecSAE k=8 (×100): at K=32/64/128 it is +0.89 [+0.20, +1.64], +0.90 [+0.39, +1.44], +0.90 [+0.32, +1.45], **significantly better**. At K≤16 there is no significant difference.
- ours − RecSAE k=32: at K=16 it is −0.68 [−1.13, −0.17], **significantly worse**. At all other K there is no significant difference.

**E1: how much of the top-10 recommendation stays the same**

| K | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| **ours** | **44.9** | **50.0** | 62.2 | 79.6 | **93.9** | **95.4** |
| RecSAE k=8 | 38.5 | 43.0 | 51.3 | 55.5 | 58.5 | 60.9 |
| RecSAE k=32 | 34.3 | 47.2 | **66.5** | **81.7** | 89.5 | 90.1 |

(No CI is computed for E1.)

**E3: LLM naming score** (each context reruns the model with the truncated history; the users used for naming do not overlap with the 226 test users used for scoring)

| | Number scored | AUC [95% CI] | After shuffling names | Share with AUC ≥ 70 | ours − it |
|---|---|---|---|---|---|
| **ours** | 23 | **82.4** [78.4, 86.6] | 47.9 | 87% | — |
| RecSAE k=32 | 60 | 74.5 [70.4, 78.7] | 48.9 | 62% | **+7.9** [+2.3, +13.9] |
| RecSAE k=8 | 60 | 71.0 [68.2, 74.4] | 48.0 | 47% | **+11.4** [+6.2, +16.4] |

Note: only 23 of our features meet "in the top 8 in ≥1% of cases", so all of them were scored. For RecSAE, 60 were sampled at random from 152 (k=8) and 62 (k=32). What we scored for ours are the most-used features, which may slightly favor ours.

**E2 does not apply on this model (recorded as is)**:
- Under the original rule (among the last 12 movies, delete the most influential one), in 83% of cases the deleted movie is the **last movie**. That is the position that issues the query.
- Its own embedding goes straight through the residual connection. Our circuit has no unit for this route, so even putting back all units cannot recover it (−80%). Ours is −63%, and RecSAE k=32 is +59% (it restores at the final vector, which includes this route). **This is a real limitation of our method**: when the model is trained only on the last position, the latest movie's direct path is not in the circuit.
- If we change the rule to "do not delete the last movie", putting back everything recovers 100%. But this model has only 1 layer, 1 head, and 20 positions (20 edges in total). At K=32, a method that looks only at movies can put back all the edges, and at K=16 it already puts back 80%. On a model this small, the test cannot tell methods apart, so we do not use it as a main conclusion. The numbers are in `out/bench.json`.

**Plain conclusion**:
- On RecSAE's own data, model, and SAE, **we clearly win on naming quality (E3)**, significantly under both settings.
- On recommendation accuracy after keeping K units (the paper's metric) and on E1: we **beat the paper setting (k=8)**. We are **roughly tied with the repo setting (k=32)**, where k=32 is slightly better around K=16.
- Weakness: this model's recommendation relies mainly on the latest movie, and our circuit has no direct path for it, so E2 does not apply. This can be listed as future work: treat "the last position's own residual" as a unit too.

## 6. File locations
- Our code: `final_project/code/` (results of our own training are backed up in `local_run/`, reruns of the teammate's model in `repro_teammate/`)
- TRACE: `baselines/TRACE/`, summary table `repro/trace_sasrec_ml1m_table.txt`
- RecSAE: `baselines/RecSAE/`, logs in `repro_logs/`
- Three-way comparison: `compare/eval_baselines.py`, results `compare/out/baselines_ml1m.json`
- Path-method E1/E2: `compare/eval_paths.py`, results `compare/out/paths_ml1m.json`
- RecSAE E3: `compare/naming_recsae.py`, results `compare/out/naming_ml1m_s0_d0_rank1_Qwen2.5-VL-7B-Instruct_Qwen2.5-VL-7B-Instruct.json`
