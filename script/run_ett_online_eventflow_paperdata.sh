#!/usr/bin/env bash
set -euo pipefail

# EventFlow-only ETT online runs aligned with outputs/paperdata_tables baselines.
# Hard-coded command style follows script/run_ett_slow_lr_sweep.sh.

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
python experiments/eval_ett_online_continual_eventflow.py \
    --dataset ETTh1 \
    --csv-path data/raw/ETDataset/ETT-small/ETTh1.csv \
    --train-ratio 0.2 --val-ratio 0.05 \
    --history-span-hours 96 --pred-len 24 \
    --keep-probs 0.8,0.6,0.4,0.3,0.2 \
    --online-modes static,fast,fast_slow \
    --batch-size 32 --epochs 200 --patience 10 \
    --num-seeds 5 --seed-start 2024 \
    --learning-rate 3e-4 \
    --latent-dim 24 \
    --token-dim 24 \
    --memory-dim 24 \
    --observer-hidden-dim 48 \
    --tokenizer-hidden-dim 24 \
    --head-hidden-dim 48 \
    --fast-lr 3e-4 \
    --slow-lr 3e-5 \
    --slow-mamba-lr 3e-5 \
    --slow-update-interval 50 \
    --fast-batch-size 32 \
    --slow-batch-size 8 \
    --fast-replay-capacity 10000 \
    --slow-replay-capacity 2000 \
    --slow-tokenizer-lr 0.0 \
    --slow-observer-lr 0.0 \
    --slow-burnin-events 96 \
    --lambda-pred-distill 0.1 \
    --lambda-unc-distill 0.01 \
    --lambda-anchor 0.001 \
    --label-delay-time 0.0 \
    --observer-mode ct \
    --observer-dt-scale 1.0 \
    --memory-backend mamba2 \
    --baseline-mode adaptive \
    --no-variable-age \
    --device cuda \
    --save-results outputs/tables/ett_online_eventflow_etth1_fast_slow_5seed_v1.csv \
    --resume

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
python experiments/eval_ett_online_continual_eventflow.py \
    --dataset ETTh2 \
    --csv-path data/raw/ETDataset/ETT-small/ETTh2.csv \
    --train-ratio 0.2 --val-ratio 0.05 \
    --history-span-hours 96 --pred-len 24 \
    --keep-probs 0.8,0.6,0.4,0.3,0.2 \
    --online-modes static,fast,fast_slow \
    --batch-size 32 --epochs 200 --patience 10 \
    --num-seeds 5 --seed-start 2024 \
    --learning-rate 3e-4 \
    --latent-dim 24 \
    --token-dim 24 \
    --memory-dim 24 \
    --observer-hidden-dim 48 \
    --tokenizer-hidden-dim 24 \
    --head-hidden-dim 48 \
    --fast-lr 3e-4 \
    --slow-lr 3e-5 \
    --slow-mamba-lr 3e-5 \
    --slow-update-interval 50 \
    --fast-batch-size 32 \
    --slow-batch-size 8 \
    --fast-replay-capacity 10000 \
    --slow-replay-capacity 2000 \
    --slow-tokenizer-lr 0.0 \
    --slow-observer-lr 0.0 \
    --slow-burnin-events 96 \
    --lambda-pred-distill 0.1 \
    --lambda-unc-distill 0.01 \
    --lambda-anchor 0.001 \
    --label-delay-time 0.0 \
    --observer-mode ct \
    --observer-dt-scale 1.0 \
    --memory-backend mamba2 \
    --baseline-mode adaptive \
    --no-variable-age \
    --device cuda \
    --save-results outputs/tables/ett_online_eventflow_etth2_fast_slow_5seed_v1.csv \
    --resume
