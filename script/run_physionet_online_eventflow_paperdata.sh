#!/usr/bin/env bash
set -euo pipefail

# EventFlow-only PhysioNet P12 online run.
# Hard-coded command style follows script/run_ett_slow_lr_sweep.sh.

OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3 \
python experiments/eval_physionet_p12_online_baselines.py \
    --raw-root data/raw/physionet/files/challenge-2012/1.0.0 \
    --model-name EventFlow \
    --seq-len 36 \
    --pred-len 3 \
    --train-ratio 0.2 \
    --val-ratio 0.05 \
    --anchor-stride-events 10 \
    --slow-burnin-events 48 \
    --batch-size 32 \
    --epochs 200 \
    --patience 10 \
    --uncertainty-epochs 100 \
    --uncertainty-patience 10 \
    --num-seeds 5 \
    --seed-start 2024 \
    --offline-learning-rates 3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2 \
    --online-learning-rates 1e-5,3e-5,1e-4 \
    --uncertainty-learning-rate 1e-4 \
    --label-delay-time 0 \
    --latent-dim 24 \
    --token-dim 24 \
    --memory-dim 24 \
    --observer-hidden-dim 48 \
    --tokenizer-hidden-dim 64 \
    --head-hidden-dim 48 \
    --observer-dt-scale 1.0 \
    --tokenizer-branch-mode obs_state_time \
    --expected-feature-dim 36 \
    --device cuda \
    --resume \
    --continue-on-error \
    --save-results outputs/tables/physionet_p12_online_eventflow_stride10_5seed_v6.csv \
    --checkpoint-dir outputs/checkpoints/physionet_p12_online_eventflow_stride10_5seed_v5
