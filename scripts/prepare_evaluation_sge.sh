#!/bin/bash
#$ -S /bin/bash
#$ -N jewelry-evaluation
#$ -cwd
#$ -j y
#$ -o ./results/logs
#$ -l tmem=8G
#$ -l h_rt=02:00:00

set -euo pipefail

work_root=/SAN/ioo/HORIZON/howoon
cd "$work_root/quality-gated-diffusion"

exec "$work_root/envs/work_cu124_jewelry/bin/python" -u scripts/prepare_evaluation.py \
    --data "$work_root/jewelry_data_40" --run results/day1-40-2px
