#!/usr/bin/env bash
set -euo pipefail

# EventFlow-only HumanActivity online run.
# Hard-coded command style follows script/run_ett_slow_lr_sweep.sh.

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
python experiments/eval_human_activity_online_baselines.py \
    --raw-path data/raw/activity/ConfLongDemo_JSI.txt \
    --model-name EventFlow \
    --history-window-ms 3000 \
    --pred-window-ms 300 \
    --anchor-stride-ms 4000 \
    --min-history-events 1 \
    --time-scale-ms 3000 \
    --batch-size 32 \
    --epochs 200 \
    --patience 10 \
    --num-seeds 5 \
    --seed-start 2024 \
    --offline-learning-rates 3e-5,1e-4,3e-4,1e-3,3e-3 \
    --online-learning-rates 1e-5,3e-5,1e-4,1e-3 \
    --uncertainty-learning-rate 1e-4 \
    --label-delay-time 0 \
    --latent-dim 24 \
    --token-dim 24 \
    --memory-dim 24 \
    --observer-hidden-dim 48 \
    --tokenizer-hidden-dim 24 \
    --head-hidden-dim 48 \
    --observer-mode ct \
    --observer-dt-scale 3000.0 \
    --tokenizer-branch-mode obs_state_time \
    --use-variable-age \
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
    --device cuda \
    --resume \
    --continue-on-error \
    --save-results outputs/tables/human_activity_online_eventflow_stride4000_recordsplit_4_2_19_5seed_v3.csv \
    --checkpoint-dir outputs/checkpoints/human_activity_online_eventflow_stride4000_recordsplit_4_2_19_5seed_v2
