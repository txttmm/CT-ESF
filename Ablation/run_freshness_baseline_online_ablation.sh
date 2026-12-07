#!/usr/bin/env bash
set -euo pipefail

# EventFlow freshness-aware adaptive baseline online ablation.

# ETTh1 / adaptive baseline.
python experiments/eval_ett_online_continual_eventflow.py \
    --dataset ETTh1 \
    --csv-path data/raw/ETDataset/ETT-small/ETTh1.csv \
    --train-ratio 0.2 --val-ratio 0.05 \
    --history-span-hours 96 --pred-len 24 \
    --keep-probs 0.8,0.6,0.4,0.3,0.2 \
    --online-modes fast_slow \
    --batch-size 32 --epochs 200 --patience 10 \
    --num-seeds 5 --seed-start 2024 \
    --learning-rate 3e-5 \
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
    --label-delay-time 0.0 \
    --observer-mode ct \
    --memory-backend mamba2 \
    --baseline-mode adaptive \
    --tokenizer-hidden-dim 24 \
    --observer-dt-scale 1.0 \
    --no-variable-age \
    --device cuda \
    --save-results outputs/tables/ablation/freshness_baseline/etth1_online_fast_slow_adaptive_seed2024.csv

# ETTh1 / persistence baseline.
python experiments/eval_ett_online_continual_eventflow.py \
    --dataset ETTh1 \
    --csv-path data/raw/ETDataset/ETT-small/ETTh1.csv \
    --train-ratio 0.2 --val-ratio 0.05 \
    --history-span-hours 96 --pred-len 24 \
    --keep-probs 0.8,0.6,0.4,0.3,0.2 \
    --online-modes fast_slow \
    --batch-size 32 --epochs 200 --patience 10 \
    --num-seeds 5 --seed-start 2024 \
    --learning-rate 3e-5 \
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
    --label-delay-time 0.0 \
    --observer-mode ct \
    --memory-backend mamba2 \
    --baseline-mode persistence \
    --tokenizer-hidden-dim 24 \
    --observer-dt-scale 1.0 \
    --no-variable-age \
    --device cuda \
    --save-results outputs/tables/ablation/freshness_baseline/etth1_online_fast_slow_persistence_seed2024.csv

# PhysioNet / adaptive baseline.
python experiments/eval_physionet_p12_online_continual_eventflow.py \
    --raw-root data/raw/physionet/files/challenge-2012/1.0.0 \
    --seq-len 36 --pred-len 3 \
    --batch-size 32 --epochs 200 --patience 10 \
    --num-seeds 5 --seed-start 2024 \
    --learning-rate 3e-4 \
    --observer-dt-scale 1.0 \
    --expected-feature-dim 36 \
    --tokenizer-hidden-dim 64 \
    --online-mode fast_slow \
    --fast-lr 3e-4 \
    --slow-replay-capacity 2000 \
    --slow-lr 3e-5 \
    --slow-mamba-lr 3e-5 \
    --slow-update-interval 50 \
    --fast-batch-size 32 \
    --slow-batch-size 8 \
    --fast-replay-capacity 10000 \
    --slow-tokenizer-lr 0.0 \
    --slow-observer-lr 0.0 \
    --slow-burnin-events 48 \
    --label-delay-time 0.0 \
    --anchor-stride-events 10 \
    --use-variable-age \
    --observer-mode ct \
    --memory-backend mamba2 \
    --baseline-mode adaptive \
    --device cuda \
    --save-results outputs/tables/ablation/freshness_baseline/physionet_online_fast_slow_adaptive_stride10_v5_seed2024.csv

# PhysioNet / persistence baseline.
python experiments/eval_physionet_p12_online_continual_eventflow.py \
    --raw-root data/raw/physionet/files/challenge-2012/1.0.0 \
    --seq-len 36 --pred-len 3 \
    --batch-size 32 --epochs 200 --patience 10 \
    --num-seeds 5 --seed-start 2024 \
    --learning-rate 3e-4 \
    --observer-dt-scale 1.0 \
    --expected-feature-dim 36 \
    --tokenizer-hidden-dim 64 \
    --online-mode fast_slow \
    --fast-lr 3e-4 \
    --slow-replay-capacity 2000 \
    --slow-lr 3e-5 \
    --slow-mamba-lr 3e-5 \
    --slow-update-interval 50 \
    --fast-batch-size 32 \
    --slow-batch-size 8 \
    --fast-replay-capacity 10000 \
    --slow-tokenizer-lr 0.0 \
    --slow-observer-lr 0.0 \
    --slow-burnin-events 48 \
    --label-delay-time 0.0 \
    --anchor-stride-events 10 \
    --use-variable-age \
    --observer-mode ct \
    --memory-backend mamba2 \
    --baseline-mode persistence \
    --device cuda \
    --save-results outputs/tables/ablation/freshness_baseline/physionet_online_fast_slow_persistence_stride10_v5_seed2024.csv
