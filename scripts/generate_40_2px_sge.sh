#!/bin/bash
#$ -S /bin/bash
#$ -N jewelry-40-2px
#$ -cwd
#$ -j y
#$ -o ./results/logs
#$ -e ./results/logs

# Resources
#$ -l gpu=true,gpu_type=!(gtx1080|rtx2080)
#$ -l tmem=14G
#$ -l h_rt=02:00:00

set -eo pipefail

# SAN paths
work_root=/SAN/ioo/HORIZON/howoon
project_dir="$work_root/quality-gated-diffusion"
data_dir="$work_root/jewelry_data_40"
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

# Generate any missing foreground masks, build edit masks, and resume 2 px generation.
python -u -m jewelry_ai.cli segment --data "$data_dir" \
    --prompts configs/pilot_prompts_40.json \
    --checkpoint models/sam2.1_hiera_base_plus.pt
python -u -m jewelry_ai.cli masks --data "$data_dir" --allow-unreviewed
exec bash scripts/generate_candidates.sh --data "$data_dir" --edit-radius 2 \
    --allow-unreviewed --output results/day1-40-2px
