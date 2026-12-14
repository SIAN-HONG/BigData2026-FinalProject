#!/usr/bin/env bash
# usage: bash repro_sae.sh K SCALE LR BS  (trains then tests one SAE config on GPU 7)
set -uo pipefail
cd "$(dirname "$0")/src"
K=$1; S=$2; LR=$3; BS=$4
COMMON="--epoch 50 --sae_lr $LR --batch_size $BS --sae_k $K --sae_scale_size $S --model_name SASRec_SAE --emb_size 64 --num_layers 1 --num_heads 1 --lr 1e-4 --l2 1e-6 --history_max 20 --dataset ML_1MTOPK --path ../data/MovieLens_1M/ --test_all 1 --gpu 7"
../.venv/bin/python main_sae.py $COMMON --sae_train 1 && ../.venv/bin/python main_sae.py $COMMON --sae_train 0
