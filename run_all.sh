#!/bin/bash
# Every result in out/ from scratch: data -> 12 models (+ ML-1M width sweep) -> evals -> tables and figures.
# One GPU: CUDA_VISIBLE_DEVICES=N bash run_all.sh   (the 3 seeds of a dataset run side by side on it)
# Skip finished steps by commenting them out; every step overwrites its own out/ files only.
# E3 (LLM naming, evals/naming.py) is not part of it: about 1 h per model on its own GPU, see README.
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
DS="ml1m baby pet elec"
mkdir -p out/logs
par() {  # the 3 seeds side by side; stop if any fails (its log is in out/logs/)
  local p=() s; for s in 0 1 2; do "$@" --seed $s > "out/logs/$(echo "$@" | tr ' /-' '___')_s$s.log" 2>&1 & p+=($!); done
  for s in "${p[@]}"; do wait $s || { echo "FAILED: $*"; exit 1; }; done; }

bash download.sh $DS
for d in $DS; do par $PY train.py $d; done
for w in 16 32 128; do par $PY train.py ml1m --d $w; done

for d in $DS; do
  for a in mean zero resample; do par $PY -m evals.recon $d --rank ig,random,size --abl $a; done      # E1
  par $PY -m evals.restore $d                                                                         # E2, mean IG
  for b in zero resample; do par $PY -m evals.restore $d --rank ig --base $b; done
  par $PY -m evals.items $d                                                                           # film level
  par $PY -m evals.concept $d                                                                         # alignment
  par $PY -m evals.concept $d --label fine
  for nk in "64 4" "128 4" "128 8"; do set -- $nk; par $PY -m evals.concept $d --dict-size $1 --dict-k $2; done
  par $PY -m evals.sanity $d
  par $PY -m evals.concept_del $d                                                                     # concept DEL@K, type match
  par $PY -m evals.steer $d                                                                           # concept steering
done
for w in 16 32 128; do par $PY -m evals.concept ml1m --d $w; done
$PY trace.py ml1m --user 2516 --steer Romance --strength 3
$PY trace.py ml1m --title Sleepless
$PY trace.py baby

for a in mean zero resample; do $PY analysis/e1_paired.py $a; $PY analysis/e2_paired.py $a; done > out/tests.txt
$PY analysis/items_table.py >> out/tests.txt
$PY analysis/concept_table.py >> out/tests.txt
$PY analysis/figures.py
$PY analysis/explain_fig.py
