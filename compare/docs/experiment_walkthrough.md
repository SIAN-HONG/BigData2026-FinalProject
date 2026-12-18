# RecCircuit Experiment Walkthrough (for readers who know AI but not recommender systems)

Updated: 2026-12-12. All numbers come from real result files. Detailed number tables are in `experiment_summary.md`.

---

## 0. What we are doing, in one paragraph

- **The recommender SASRec** is like a very small GPT. GPT reads a sequence of words and predicts the next word. SASRec reads the sequence of movies you watched recently and predicts the next movie you will watch. It is also a Transformer with attention and MLP, just much smaller: we use 2 layers, 2 heads, 64 dimensions.
- **Our question**: the model recommends *The Terminator*. How does it compute this "inside"? Which watched movies, which attention paths, and which internal features carry the signal to this recommendation?
- **Our method (RecCircuit)**: we borrow circuit tracing from LLM interpretability (for example, Anthropic's use of transcoders to decompose LLMs) and apply it to recommenders.
  - We split the model into many "units" that can be switched on or off. There are two kinds:
    - **Attention edges**: "which layer, which head, passing information from which movie to the last position".
    - **MLP dictionary features**: we use a transcoder to split the MLP into 512 sparse features that are easier to interpret.
  - We score each unit's importance with Integrated Gradients (IG).
  - We keep only the top K units. This is the "circuit". All other units are set to their mean value, which means "off".
- **What we want to show**: our circuit is more "faithful" than other explanation methods (it is what the model really uses), and more "readable" (a person or an LLM can give it a name).

---

## 1. Three evaluations (used as the three yardsticks throughout the report)

In AI terms, all three are ablation experiments or interpretability scores.

| | Question | How | What the score means |
|---|---|---|---|
| **E1 Ranking** | With only K units kept, can the model still compute the same answer? | Keep only the K most important units, set the others to their mean, and see how much of the top-10 recommendation stays the same | Higher is better. A few units capture the main computation |
| **E2 Recovery** | Is the "causal path" you claim real? | First delete the single most critical movie, so the recommendation score drops. Then patch only K units back to their original values and see how much of the score comes back | Higher is better. 0% = nothing recovered, 100% = fully recovered |
| **E3 Names** | Are the units understandable? | An LLM (Qwen2.5-VL-7B) sees the users on which a feature fires most, and names it. Then another LLM call sees only the name and guesses whether the feature fires on a new user | AUC. 50 = random guess. Higher means the names are more accurate |

E2 also has a stricter version, "without the deleted movie's own paths". We do not allow any attention edge that goes directly out of the deleted movie, and see if the score can still be recovered. This tests whether the method finds "indirect" influence paths.

**Baselines**, all compared on the same model and the same users:

| Method | Source | What its unit is | One sentence |
|---|---|---|---|
| neurons / PCA / SAE | Common interpretability practice | MLP neurons, principal components, SAE features | Different decomposition. Ranking and evaluation are the same as ours |
| leave-one-out | The simplest attribution | Each watched movie | Remove each movie one at a time and see how much the top-1 score drops |
| **TRACE** | RecSys '26 | Watched movies | Find the fewest movies to change so that the recommendation changes (counterfactual search) |
| **RecSAE** | arXiv 2411.06112 | SAE features on the final user vector | Train an SAE on the model's final output vector |
| **PGPR / PEARLM** | Path-based explanation (suggested by the professor) | Paths on a knowledge graph | Use paths such as "you watched A, A and B share a director, so we recommend B" as the explanation |

---

## 2. Data

- Main dataset: **MovieLens-1M**, 1 million ratings from 6,040 users on about 3,400 movies. It is the most common public dataset for recommenders.
- We split the users into two halves:
  - One half is used to train the dictionary and compute the mean values.
  - The other half is used for evaluation: 3,000 users each for E1 and E2.
- Each paper preprocesses data differently. For example, RecSAE keeps only ratings of 4 stars and above, which cuts the data by almost half, and its model has only 1 layer and 1 head. So scores cannot be compared directly across papers. They must be redone on the same model. This is the design principle of the experiments below.

---

## 3. The experiments, one by one

### Experiment A: Can we reproduce our own results?

- **Goal**: before comparing with others, make sure our own numbers are right.
- **How**:
  1. Train from scratch with the code on GitHub.
  2. Run again with the model uploaded by a teammate.
- **Results**:
  - The code itself is reproducible: rerunning with the teammate's model gives numbers identical to the teammate's uploaded result files. E3 is the same too: we get 75.7, the teammate got 75.8.
  - Methods that need no training (neurons, PCA) match the slides exactly. This means the recommender model itself is the same.
  - Methods that need a trained dictionary (ours, SAE) do not match the slides. For example, E2 is 45.6 on the slides and 44.5 in the uploaded version. So the uploaded dictionary is not the one used to make the slides.
  - Retraining changes the scores by about 1–3 points. The gap between ours and neurons on E2 (44.5 vs 44.6) is smaller than this variation.
- **Lesson**: the claim "ours is best on every metric" is not solid enough. We need multi-seed experiments to confirm (next step).

### Experiment B: Reproduce the TRACE paper

- **Goal**: make sure the TRACE we run is the correct version, then use it for comparison.
- **What it does**: in a user's watch history, find the fewest movies to swap so that the recommendation changes. The swapped movies are its explanation.
- **Compared with the paper** (SASRec / ML-1M, 3 seeds):

| Item | Ours | Paper | Match? |
|---|---|---|---|
| SASRec accuracy NDCG@10 | 0.1775 | 0.1775 | ✓ identical |
| bring-in success rate | 0.898 | about 0.92 | ✓ |
| bring-in average movies changed | 2.23 | about 2.18 | ✓ |
| push-out success rate / movies changed | 1.0 / 1.0 | 1.0 / 1.0 | ✓ |
| bring-in "naturalness" ΔNLL after the change | 0.105 | 0.1285 | ✗ differs by about 0.02 |
| push-out GECE baseline | changes 2.02 movies | about 3.03 movies | ✗ |

- **Conclusion**: the main finding, "TRACE has the highest success rate and changes the fewest movies", is reproduced. Two secondary numbers do not match. Possible reasons: a missing package that we installed ourselves has a different version, or we did not check every parameter one by one.
- **Lesson**: on our SASRec, TRACE changes only 1 movie almost every time, and that movie is usually the one ranked first by leave-one-out. So in the later evaluations TRACE is almost the same as leave-one-out: E1 is 39.1 for both, and E2 is 32.6 for both.

### Experiment C: Reproduce the RecSAE paper

- **What it does**: it trains a sparse autoencoder (SAE) on the model's final output "user vector" (like the last-layer hidden state of an LLM), and splits the vector into thousands of "concepts". The key check: when we recommend with the SAE-reconstructed vector, how much does accuracy drop?
- **Compared with the paper**:

| Item | Ours | Author repo's log | Paper table |
|---|---|---|---|
| Data statistics | 6,032 users / 3,125 movies / 574,197 records | same ✓ | same ✓ |
| SASRec NDCG@10 | 0.0884 | 0.0882 ✓ | 0.1049 ✗ |
| NDCG@10 after SAE reconstruction (k=8) | 0.0768 | — | 0.0973 ✗ |

- **Conclusion**: our numbers match the author's code, but are clearly different from the paper table, because the paper's SASRec is itself higher. Also, the paper says k=8, but the repo script uses k=32. These contradict each other, so we compare both later.

### Experiment D: Reproduce the path-based methods PGPR and PEARLM (suggested by the professor)

- **What they do**: build a knowledge graph with nodes such as users, movies, directors, actors, and genres. Each recommendation comes with a path, for example "you → watched *Alien* → director Ridley Scott → *Blade Runner*".
  - **PGPR**: a reinforcement-learning agent walks on the graph.
  - **PEARLM**: a small language model (distilgpt2) "generates" the path as a sentence.
- **How**: train both models on ML-1M with the hopwise framework (CIKM '25 tutorial), then measure recommendation accuracy.
- **An important finding**: the original authors' code computes NDCG in a looser way. The denominator uses only the movies that were hit, so the numbers are inflated. The usual way uses all the movies that should be hit in the denominator. For fairness, we compute both:

| Original authors' NDCG / MRR | Ours | Paper |
|---|---|---|
| PGPR | 0.187 / 0.140 | 0.28 / 0.21 |
| PEARLM (generation setting changed to the original authors') | 0.224 / 0.182 | 0.44 / 0.31 |

- **Conclusion**:
  - PGPR: Recall matches the paper. The other metrics are about 2/3 of the paper.
  - PEARLM: about half of the paper.
  - The trend matches the paper: PEARLM is better than PGPR. But the absolute numbers are not fully reproduced.
  - Possible reasons: hopwise's implementation differs from the original authors', and the data differs slightly (2,977 vs 2,984 movies). Also, the paper reports "the best result after sweeping model size, number of samples, and path length".
- **Lesson**: these two models are usable. They are good enough as the comparison for "path-based explanation". We care about explanation faithfulness, not their own recommendation accuracy.

### Experiment E: Compare ours vs TRACE vs RecSAE on our model

- **Design**: same SASRec, same 3,000 users, same evaluation code.
  - Other methods explain "which movie matters". So we convert that into "the attention edges that start from that movie" in our circuit, and then compare.
  - RecSAE directly uses its SAE features as units.

**E1 (keep K units, how much of the top 10 stays the same)**

| K | 4 | 16 | 32 | 128 |
|---|---|---|---|---|
| ours | 24.3 | 45.4 | **54.3** | **72.1** |
| RecSAE | **34.5** | **45.8** | 51.5 | 60.8 |
| TRACE | 21.9 | 39.1 | 46.5 | 54.4 |

- With very few units (small K), RecSAE is better, because its features sit directly on the final output.
- At K=16, it is a tie.
- The larger K gets, the better we are.

**E2 (delete the key movie, patch back K=16 units, how much is recovered)**

| | Recovered | Gap to ours (95% confidence interval) | Without the deleted movie's own paths |
|---|---|---|---|
| **ours** | **44.5** | — | **25.1** |
| RecSAE | 38.3 | −6.2 (−9.2 ~ −3.4) | not applicable |
| TRACE | 32.6 | −11.9 (−13.1 ~ −10.6) | 4.6 |

- We win significantly.
- The most convincing part is the last column. When the deleted movie's own paths are not allowed, ours still recovers 25%, while TRACE drops to 4.6%. TRACE can only say "which movie matters". It cannot say "where the influence passes through". Our circuit has the intermediate paths.

**E3 (LLM naming score, AUC)**

| | AUC | After shuffling names (control) |
|---|---|---|
| **ours** | **75.7** | 47.2 |
| neurons | 69.9 | 51.5 |
| RecSAE | 69.5 | 49.2 |
| SAE | 68.6 | 50.4 |
| PCA | 60.1 | 50.0 |

- ours − RecSAE = +6.2 (+0.3 ~ +12.2), barely significant.
- Control: after shuffling names, all methods fall back to about 50. This shows the score comes from the content of the names, not from a bias in the scoring method.

### Experiment F: Put the path-based methods on the same yardstick (PGPR, PEARLM)

- **Difficulty**: PGPR and PEARLM are different models, so we cannot open up SASRec's internals with them directly.
- **How we convert**:
  1. For the top-1 item t recommended by SASRec, list all "user → watched movie i → intermediate node → t" paths in the knowledge graph. The intermediate node can be the same director, the same actor, the same genre, or another user who watched both movies.
  2. Score each path with PGPR's or PEARLM's own model (PGPR uses the agent's walking probability, PEARLM uses the language model's generation probability).
  3. For each movie, take its best path score. This ranks "which watched movie matters most". Then, like TRACE, we convert it into attention edges.
- **Coverage**: 86–88% of history positions have a path. Those with no path are ranked by leave-one-out.

**Results (K=16)**

| | E1 | E2 recovered | How much ours wins (E2) |
|---|---|---|---|
| **ours** | **45.4** | **44.5** | — |
| leave-one-out (≈TRACE) | 39.1 | 32.6 | +11.9 |
| PEARLM | 28.3 | 14.7 | +29.8 (+28.3 ~ +31.4) |
| PGPR | 21.5 | 7.2 | +37.3 (+35.8 ~ +38.9) |
| random (lower bound) | 18.6 | 2.7 | +41.8 |

- Another intuitive number: how often the movie SASRec actually relies on most is ranked in the method's top 3. It is 80% for leave-one-out, 30% for PEARLM, 15% for PGPR, and 5.5% for random.
- **Lessons**:
  - Path methods are better than random, but far worse than ours, and also worse than the simplest leave-one-out.
  - Reason: a knowledge-graph path says "these two movies are related in meaning", for example the same director. It does not say "which movie SASRec actually used to compute the recommendation". It is a "plausible-sounding after-the-fact story" that is not faithful to the model's internals. This supports our selling point: find the paths the model really uses, directly from inside the model.
  - A limit to state clearly on the slides: path methods were not designed to explain other models. The conversion is our own choice.

### Experiment G: Compare on RecSAE's home ground (its data, its model, its SAE)

- **Goal**: Experiment E "moved RecSAE onto our model". Someone may ask: did it get weaker after the move? So we do the reverse and compare on its home ground.
- **How**:
  1. Convert the SASRec weights trained by the RecSAE authors into our code.
  2. **First verify the conversion is correct**: the accuracy we compute is identical to the authors' log (0.0884; SAE reconstruction 0.0768 and 0.0877).
  3. Train our dictionary on this model. Compare with the three yardsticks plus RecSAE's own metric. Confidence intervals resample by user, because the 2,874 test records come from the same 226 people.
- **Results**:

| | ours | RecSAE paper setting (k=8) | RecSAE repo setting (k=32) |
|---|---|---|---|
| **E3 naming AUC** | **82.4** | 71.0 (ours wins significantly, +11.4) | 74.5 (ours wins significantly, +7.9) |
| **RecSAE's own metric**: NDCG@10 with 32 units kept (original model 0.0884) | 0.0865 | 0.0776 (ours wins significantly) | 0.0893 (tie) |
| **E1** (K=16) | 62.2 | 51.3 | 66.5 |

- **E2 does not apply to this model, and it reveals a weakness of ours**:
  - In 83% of cases, this model's recommendation depends most on "the most recently watched movie".
  - That movie's own information goes directly to the output through the residual connection, without passing attention or MLP. Our circuit has no unit for this path. So after deleting that movie, even patching back all the units cannot recover the score.
  - LLM analogy: it is like "the next word depends mainly on the current word itself", while the circuit only tracks attention and MLP and misses the direct residual path.
- **Lessons**:
  - On others' home ground, we still clearly win on naming quality.
  - On faithfulness, we win against the paper setting and tie with the author repo setting.
  - The weakness can be written as future work: add the "residual at the last position" as one more unit.

---

## 4. One-table summary

| Compared with | Does reproduction match the paper? | Faithfulness (E1/E2) | Readability (E3) |
|---|---|---|---|
| Ours | Code is reproducible. The uploaded dictionary is not the slides version. Numbers vary by 1–3 points with training | — | — |
| TRACE | Main finding matches, 2 secondary numbers do not | E2: ours wins significantly (+11.9) | not applicable (no features) |
| RecSAE (our model) | Matches the author's code, does not match the paper table | E1: it wins at small K, we win at large K. E2: ours wins significantly (+6.2) | ours barely wins significantly (+6.2) |
| RecSAE (its home ground) | After conversion, identical to the author's log | Win at k=8, tie with k=32. E2 not applicable | ours wins significantly in both settings |
| PGPR / PEARLM | Trend matches, numbers are about 1/2–2/3 of the paper | ours wins by a large margin (+37 / +30) | not applicable |

**One-sentence conclusion**:
- Against "movie-level" explanations (TRACE, path methods), we find the paths the model really uses inside, and lead by a large margin in faithfulness.
- Against "feature-level" explanations (SAE, RecSAE), our features are easier to name, and our faithfulness is equal or ahead in most settings.

**Limits to state honestly**:
1. Results vary by 1–3 points with training. The gap to neurons is within this range (to be confirmed with multiple seeds).
2. The circuit does not include the direct residual path from the latest movie.
3. The conversion for path methods is our own choice.
4. In E3 on RecSAE's home ground, only 23 features qualified for us and all were scored, which may give us a slight advantage.
