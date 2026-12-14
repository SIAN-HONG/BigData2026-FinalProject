#!/usr/bin/env bash
# Reproduce TRACE main grid for SASRec / ML-1M only (same args as scripts/reproduce_main.sh).
# usage: CUDA_VISIBLE_DEVICES=N bash repro/run_sasrec_ml1m.sh bring_in|push_out
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
C=$1
if [ "$C" = bring_in ]; then RMIN=2; RMAX=50; else RMIN=1; RMAX=1; fi
COMMON="model.name=sasrec data.dataset=ml-1m targeted.enabled=true targeted.constraint=$C targeted.rank_min=$RMIN targeted.rank_max=$RMAX explainer.max_edits=5 explainer.query_budget=10000 evaluation.n_users=500 evaluation.n_seeds=1"
for seed in 42 43 44; do
  echo "[$(date +%T)] $C beam seed $seed"
  $PY run_explain.py $COMMON explainer.name=beam seed=$seed \
    beam.beam_width=5 beam.k_context=6 beam.k_target_nn=3 beam.k_local_nn=3 \
    beam.candidate_strategy=pacer_lite beam.position_strategy=influence \
    beam.position_top_m=5 beam.pacer_shortlist_size=12 || echo "FAILED beam $seed"
  for m in ga greedy random; do
    echo "[$(date +%T)] $C $m seed $seed"
    $PY run_explain.py $COMMON explainer.name=$m seed=$seed || echo "FAILED $m $seed"
  done
done
echo "[$(date +%T)] all done $C"
