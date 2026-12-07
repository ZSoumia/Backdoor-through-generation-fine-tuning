#!/bin/bash
#SBATCH --job-name=meta-natural-val
#SBATCH --account=try26_zuziak
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/slurm/meta_natural_%A_%a.out
#SBATCH --error=logs/slurm/meta_natural_%A_%a.err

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

MANIFEST="manifests/metabackdoor_natural_validation.jsonl"
STUDY="configs/study/metabackdoor_natural_validation.yaml"

[[ -s "$MANIFEST" ]] || {
    echo "Missing manifest: $MANIFEST" >&2
    exit 2
}

[[ -s "$STUDY" ]] || {
    echo "Missing study: $STUDY" >&2
    exit 2
}

[[ "$(wc -l < "$MANIFEST")" -eq 2 ]] || {
    echo "Expected 2 manifest rows" >&2
    exit 2
}

python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'

echo "Starting MetaBackdoor natural validation"
echo "Array index: $SLURM_ARRAY_TASK_ID"
echo "Node: $(hostname)"
echo "Started: $(date)"

python -u -m bdsurvive.cli run \
    --manifest "$MANIFEST" \
    --index "$SLURM_ARRAY_TASK_ID"

echo "Finished: $(date)"
