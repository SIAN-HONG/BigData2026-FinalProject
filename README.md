<p align="center">
  <h1 align="center">RecCircuit: From Movies to Concepts to Recommendations</h1>
  <p align="center">
    <strong>黃献竤</strong> (414551002)<sup>*</sup> ·
    <strong>Huynh Nguyen Van Khanh</strong> (314561007)<sup>*</sup> ·
    <strong>司徒立中</strong> (315551056)<sup>*</sup> ·
    <strong>蕭佳蘋</strong> (315551078)<sup>*</sup> ·
    <strong>Chris Domingo</strong> (315540018)<sup>*</sup>
    <br>
    NYCU Big Data Analytics, Fall 2026, Group 4 · <sup>*</sup>Equal contribution
  </p>
  <p align="center">
    <a href="https://sian-hong.github.io/BigData2026-FinalProject/"><img src="https://img.shields.io/badge/Project-Page-2ea44f?logo=googlechrome&logoColor=white" alt="Project Page"></a>
    <a href="docs/evaluation.md"><img src="https://img.shields.io/badge/Docs-Evaluation-blue" alt="Docs"></a>
    <a href="compare/README.md"><img src="https://img.shields.io/badge/Baselines-compare%2F-orange" alt="Baselines"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="License"></a>
  </p>
  <p align="center">
    Slides: <a href="slides/talk15.pdf">15-min talk</a> · <a href="slides/onsite5.pdf">5-min talk</a> · Video: coming soon
  </p>
</p>
<div align="center">
  <img src="assets/teaser.jpg" alt="Why SASRec recommends The Terminator: movies, then concepts, then the recommendation" width="90%">
</div>

<br>

**TL;DR** RecCircuit explains why a sequential recommender (SASRec) puts one item first, in three layers: which **movies** in the history matter, which **concepts** they switch on, and how those concepts lead to the **recommendation**. We also test the explanation on the model instead of trusting that it looks right.

- Movies: exact Shapley values over the last 12 films. Concepts: transcoder features that replace each MLP, ranked by signed integrated gradients.
- Tested on 4 datasets x 3 model seeds against SAE, standard SAE, PCA, MLP neurons and random directions, and against TRACE, RecSAE, PGPR and PEARLM.
- Our concepts are the most faithful dictionary on recovery (41.2% vs 37.4% for neurons), but the lead over SAE is not significant, neurons tie on movies, and neurons match genre labels better.

## Table of Contents
- [News](#news) · [Installation](#installation) · [Data](#data) · [Quick Start](#quick-start) · [Results](#results) · [Repository Structure](#repository-structure) · [Docs](#docs) · [Citation](#citation) · [Acknowledgement](#acknowledgement) · [License](#license)

## News
- **[2026-12]** Code, results and talk for the course final project.

## Installation
Python with a CUDA GPU (only for training and E3; `trace.py` runs on CPU).
```bash
git clone https://github.com/SIAN-HONG/BigData2026-FinalProject && cd BigData2026-FinalProject
pip install -r requirements.txt   # torch, numpy, pandas, scipy, scikit-learn, matplotlib; transformers only for E3
```

## Data
MovieLens-1M and Amazon Reviews 2023 Baby, Pet, Electronics; 3 model seeds each. Amazon Books ran later as an extra check and is not in the 12 runs.
```bash
bash download.sh ml1m             # no name = all; -j N = N files at once
```
Amazon Books (extra check): `bash download.sh books`. `run_all.sh` does not run Books, and the repo has no Books script beyond `recircuit/data.py` support (`train.py books`, then the evals by hand).

## Quick Start
```bash
python train.py ml1m --seed 0     # SASRec -> ckpt/sasrec_ml1m_s0.pt
python trace.py ml1m              # one user's explanation (default: the Terminator user); needs the data above
python trace.py ml1m --steer Romance --strength 3   # also turn the Romance concept up
```
`CUDA_VISIBLE_DEVICES= python trace.py ml1m` runs on CPU in seconds. Everything from scratch: `bash run_all.sh` (a few hours, one GPU). Per-eval commands and every flag: [docs/evaluation.md](docs/evaluation.md).

## Results
12 runs = 4 datasets x 3 seeds, K = 16 nodes. Ties and losses are kept in.

| Test | Ours | Best / main rival | Reading |
|---|---|---|---|
| E2 recovery (%) | **41.2** | SAE-std 39.3, SAE 38.6, neurons 37.4, PCA 36.1 | ahead of neurons by +3.8 (p = 0.004); ahead of SAE-std by +1.9, **not significant** (p = 0.129); **tie on ML-1M** (44.2 vs 44.0) |
| E1 top-10 overlap (%) | **56.6** | PCA 55.0, SAE 54.0, neurons 53.2 | ahead of neurons 12/12; vs PCA better in 9 runs, worse in 3 |
| Concept AUC, best single unit (%) | 72.3 | **neurons 78.9**, random dir. 72.9, PCA 72.4 | **neurons match genre labels better**; linear probe 90.9; untrained model falls to about 54 |
| Concept deletion, top-1 flip@5 (%) | **35.9** | neurons 29.4; supervised genre direction 63.7 | beats neurons 12/12; genre direction wins, tie at equal edit size |
| Steering, genre share in top-10 (%) | 8.2 (before 6.2) | neurons 7.8; genre direction 10.7 | beats random 12/12; tie with neurons (p = 0.135) |
| E3 names AUC (%), 1 seed | **75.7** | RecSAE 69.5 | +6.2, CI [0.3, 12.2], just significant; **tested on one seed** |

| Film level, 12 runs, x100, K = 3 | DEL@3 flip | INS@3 top-1 |
|---|---|---|
| SPINRec | 87.2 | 59.3 |
| Shapley (our film layer) | 85.3 | **61.1** |
| leave-one-out | 83.7 | 59.6 |
| circuit rolled up to films | 71.1 | 44.7 |
| random | 39.5 | 22.0 |

| Prior work on ML-1M, 3 seeds, E2 recovery (%) | Value |
|---|---|
| **ours** | **44.2 ± 1.1** |
| RecSAE-style SAE | 38.8 ± 1.1 |
| leave-one-out (stands in for TRACE) | 30.6 ± 1.1 |

| Extra check: Amazon Books, 3 seeds, E2 recovery (%) | Value |
|---|---|
| SAE-std | 25.9 |
| SAE | 25.7 |
| **ours** | 25.5 |
| PCA | 23.5 |
| neurons | 23.2 |
| random parts | 5.7 |

On Books, ours beats neurons in 3 of 3 runs and loses to SAE-std in 2 of 3; steering a concept has almost no effect (5.8 to 5.9%).

Known weaknesses: the newest film's direct path is not a circuit node; RecSAE leads E1 at K = 16 on ML-1M over 3 seeds (51.0 vs 48.1); ranking our concepts by size beats our ranking on E1 (59.6 vs 56.6); seed noise is 1-3 points. Full tables, reproductions of TRACE / RecSAE / PGPR / PEARLM and the 3-seed re-run: [compare/README.md](compare/README.md).

## Repository Structure
```
train.py, trace.py, run_all.sh, download.sh   entry points
recircuit/   library: data, SASRec, dictionaries, circuit tracer, rankings, explanations
evals/       E1 recon, E2 restore, film level, concept AUC, sanity, concept deletion, steering, E3 names
analysis/    paired tests, tables, figures (read out/*.json only)
compare/     TRACE, RecSAE, PGPR, PEARLM baselines on the same tests (own README)
docs/        evaluation.md: commands, flags, time, extending
slides/      final talk slides (PDF)
ckpt/, out/  models, dictionaries, result json and figures
assets/      README picture
```

## Docs
| File | Content |
|---|---|
| [docs/evaluation.md](docs/evaluation.md) | commands in order, what each eval measures, flags, sanity checks, GPU time, how to extend |
| [compare/README.md](compare/README.md) | baseline layout, commands, reproductions, findings, 3-seed re-run |

## Citation
```bibtex
@misc{reccircuit2026,
  title        = {RecCircuit: From Movies to Concepts to Recommendations},
  author       = {黃献竤 and Huynh Nguyen Van Khanh and 司徒立中 and 蕭佳蘋 and Chris Domingo},
  year         = {2026},
  howpublished = {\url{https://github.com/SIAN-HONG/BigData2026-FinalProject}},
  note         = {NYCU Big Data 2026 final project}
}
```

## Acknowledgement
Built on SASRec, TRACE, RecSAE, PGPR / PEARLM (through hopwise), MovieLens-1M and Amazon Reviews 2023. Course: NYCU Big Data Analytics, Fall 2026.

## License
MIT, see [LICENSE](LICENSE).
