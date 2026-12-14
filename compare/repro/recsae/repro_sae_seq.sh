#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/src"
run(){ K=$1; S=$2; T=$3
 ../.venv/bin/python main_sae.py --epoch 50 --sae_lr 5e-5 --batch_size 16 --sae_k $K --sae_scale_size $S --model_name SASRec_SAE --emb_size 64 --num_layers 1 --num_heads 1 --lr 1e-4 --l2 1e-6 --history_max 20 --dataset ML_1MTOPK --path ../data/MovieLens_1M/ --test_all 1 --gpu 7 --sae_train $T; }
run 8 16 0 > ../repro_logs/sae_k8_s16_test.log 2>&1
run 32 32 1 > ../repro_logs/sae_k32_s32.log 2>&1
run 32 32 0 > ../repro_logs/sae_k32_s32_test.log 2>&1
echo ALLDONE
