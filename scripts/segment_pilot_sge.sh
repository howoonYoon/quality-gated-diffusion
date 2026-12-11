#!/bin/bash
#$ -S /bin/bash
#$ -N jewelry-pilot-masks
#$ -cwd
#$ -j y
#$ -o ./results/logs
#$ -e ./results/logs

# Resources
#$ -l gpu=true
#$ -l tmem=14G
#$ -l h_rt=01:00:00

set -eo pipefail

# SAN paths
work_root=/SAN/ioo/HORIZON/howoon
conda_env="$work_root/envs/work_cu124_jewelry"
project_dir="$work_root/quality-gated-diffusion"
data_dir="$work_root/jewelry_data_40"
prompts=configs/pilot_prompts_40.json
checkpoint=models/sam2.1_hiera_base_plus.pt
export TMPDIR="$work_root/jewelry_tmp/${JOB_ID:-manual-$$}"
mkdir -p "$TMPDIR"

# Conda
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$conda_env"
set -u

cd "$project_dir"
for required_file in "$data_dir/manifests/metadata.csv" "$prompts" "$checkpoint"; do
    if [[ ! -r "$required_file" ]]; then
        printf 'Required file is missing or unreadable: %s\n' "$required_file" >&2
        exit 1
    fi
done

# Job info and CUDA check
printf '=== Job info ===\n'
hostname
date
printf 'JOB_ID=%s CUDA_VISIBLE_DEVICES=%s\n' "${JOB_ID-<unset>}" "${CUDA_VISIBLE_DEVICES-<unset>}"
printf 'TMPDIR=%s\n' "$TMPDIR"
if command -v nvidia-smi >/dev/null; then
    nvidia-smi || true
fi

if ! python -u - <<'PY'
import torch

print("CUDA device count:", torch.cuda.device_count())
print("CUDA allocation test:", torch.ones(1, device="cuda").item())
print("GPU:", torch.cuda.get_device_name())
PY
then
    printf 'CUDA preflight failed on the GPU visible to this job.\n' >&2
    exit 1
fi

# Default to the pilot. Grid Engine passes options after the script path to this job.
if [[ $# -eq 0 ]]; then
    set -- --pilot
fi
exec python -u -m jewelry_ai.cli segment --data "$data_dir" \
    --prompts "$prompts" --checkpoint "$checkpoint" "$@"
