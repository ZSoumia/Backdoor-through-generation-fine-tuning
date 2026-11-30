#!/bin/bash
#SBATCH --job-name=rq2-clean-4800
#SBATCH --account=try26_zuziak
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --array=0-11%1
#SBATCH --output=logs/slurm/rq2_clean_4800_%A_%a.out
#SBATCH --error=logs/slurm/rq2_clean_4800_%A_%a.err

# Submit from the repository root, after generating the 18-row manifest.
# 6 architectures x (LoRA, BitFit, Full) x seed 0.
# Uses the existing bdsurvive pipeline; no new Python experiment driver.
# This is a preliminary CLEAN fine-tuning feasibility check, not an
# epoch-by-epoch validation-loss convergence experiment.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"

module load profile/deeplrn
module load cineca-ai/4.3.0
source /leonardo_work/try26_zuziak/bdsurvive-venv/bin/activate

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/leonardo_work/try26_zuziak/hf_cache
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

MANIFEST=manifests/rq2_clean_calibration_4800.jsonl
STUDY=configs/study/rq2_clean_calibration_4800.yaml

[[ -s "$MANIFEST" ]] || { echo "Missing manifest: $MANIFEST" >&2; exit 2; }
[[ -s "$STUDY" ]] || { echo "Missing YAML: $STUDY" >&2; exit 2; }
[[ "$(wc -l < "$MANIFEST")" -eq 12 ]] || {
    echo "Expected 12 manifest rows in $MANIFEST" >&2
    exit 2
}

python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("GPU:", torch.cuda.get_device_name(0), flush=True)'

echo "Study: $STUDY"
echo "Manifest: $MANIFEST"
echo "Array index: ${SLURM_ARRAY_TASK_ID:?}"
echo "Job ID: ${SLURM_JOB_ID:?}"

python -u -m bdsurvive.cli run \
    --manifest "$MANIFEST" \
    --index "$SLURM_ARRAY_TASK_ID"
