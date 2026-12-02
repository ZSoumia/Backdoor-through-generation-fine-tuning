#!/bin/bash
#SBATCH --job-name=rq1-lora
#SBATCH --account=try26_zuziak
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --array=0-71%1
#SBATCH --output=logs/slurm/rq1_lora_%A_%a.out
#SBATCH --error=logs/slurm/rq1_lora_%A_%a.err

# DRAFT: Launch only after BERT validation and shared-G0 policy are resolved.
# Full FT on Pythia-2.8B may OOM in the current FP32 loading path.
# Submit from the repository root, after regenerating the manifest on Leonardo.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"

module load profile/deeplrn
module load cineca-ai/4.3.0
source /leonardo_work/try26_zuziak/bdsurvive-venv/bin/activate

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=/leonardo_work/try26_zuziak/hf_cache
export STANZA_RESOURCES_DIR=/leonardo_work/try26_zuziak/stanza_resources
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

MANIFEST=manifests/rq1_lora.jsonl
STUDY=configs/study/rq1_lora.yaml

[[ -s "$MANIFEST" ]] || { echo "Missing $MANIFEST" >&2; exit 2; }
[[ -s "$STUDY" ]] || { echo "Missing $STUDY" >&2; exit 2; }
[[ "$(wc -l < "$MANIFEST")" -eq 72 ]] || {
    echo "Expected 72 rows in $MANIFEST" >&2
    exit 2
}

# Verify this array task points to the intended method and a runnable cell.
python - "$MANIFEST" "${SLURM_ARRAY_TASK_ID:?}" "lora" <<'PY_CHECK'
import json
import sys

manifest, index, method = sys.argv[1], int(sys.argv[2]), sys.argv[3]
with open(manifest, encoding="utf-8") as handle:
    rows = [json.loads(line) for line in handle if line.strip()]
assert all(candidate["grid_status"] == "valid" for candidate in rows), (
    "RQ1 manifest contains non-valid cells; regenerate after correcting BERT classification"
)
row = rows[index]
assert row["finetune"] == method, (index, row["finetune"], method)
assert row["grid_status"] == "valid", (index, row["grid_status"], row.get("reason"))
assert row["config"]["training"]["steps"] == 5625
assert row["config"]["data"]["shard_size"] == 90000
print("Validated RQ1 cell:", row["cell_id"], flush=True)
PY_CHECK

python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("GPU:", torch.cuda.get_device_name(0), flush=True)'

python -u -m bdsurvive.cli run \
    --manifest "$MANIFEST" \
    --index "$SLURM_ARRAY_TASK_ID"
