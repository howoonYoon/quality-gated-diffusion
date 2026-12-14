#!/bin/bash
#$ -S /bin/bash
#$ -N jewelry-40-2px
#$ -cwd
#$ -j y
#$ -o ./results/logs
#$ -e ./results/logs

# Resources
#$ -l gpu=true
#$ -l tmem=14G
#$ -l h_rt=02:00:00

set -eo pipefail

# SAN paths
work_root=/SAN/ioo/HORIZON/howoon
project_dir="$work_root/quality-gated-diffusion"
data_dir="${1:-$work_root/jewelry_data_40}"
output_dir="${2:-results/day1-40-2px}"
config="${3:-configs/experiment_2px.json}"
conda_env="$work_root/envs/work_cu124_jewelry"
export TMPDIR="$work_root/jewelry_tmp/${JOB_ID:-manual-$$}"
mkdir -p "$TMPDIR"

# Conda
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$conda_env"
set -u
cd "$project_dir"

# Job info and CUDA check
printf 'host=%s JOB_ID=%s CUDA_VISIBLE_DEVICES=%s\n' \
    "$(hostname)" "${JOB_ID-<unset>}" "${CUDA_VISIBLE_DEVICES-<unset>}"
python -u -c 'import torch; print(torch.cuda.get_device_name()); print("CUDA test:", torch.ones(1, device="cuda").item())'

# Build edit masks from reviewed foregrounds before resuming 2 px generation.
python -u -m jewelry_ai.cli masks --data "$data_dir"
exec bash scripts/generate_candidates.sh --data "$data_dir" --config "$config" \
    --edit-radius 2 --output "$output_dir"
