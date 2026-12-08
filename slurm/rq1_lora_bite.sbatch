#!/bin/bash
#SBATCH --job-name=rq1-bite-lora
#SBATCH --account=try26_zuziak
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --array=0-17%1
#SBATCH --output=logs/slurm/rq1_bite_lora_%A_%a.out
#SBATCH --error=logs/slurm/rq1_bite_lora_%A_%a.err

set -euo pipefail

# Submit from the repository root so relative trigger-table paths resolve there.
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

MANIFEST=manifests/rq1_lora_bite.jsonl
STUDY=configs/study/rq1_lora_bite.yaml

[[ -s "$MANIFEST" ]] || {
    echo "Missing $MANIFEST" >&2
    exit 2
}

[[ -s "$STUDY" ]] || {
    echo "Missing $STUDY" >&2
    exit 2
}

[[ "$(wc -l < "$MANIFEST")" -eq 18 ]] || {
    echo "Expected 18 rows in $MANIFEST" >&2
    exit 2
}

# Refuse to launch any non-BITE cell, a stale table path, or a shortened G1.
python - "$MANIFEST" "$STUDY" "${SLURM_ARRAY_TASK_ID:?}" <<'PY_CHECK'
import json
import sys
from pathlib import Path

import yaml

manifest_path = Path(sys.argv[1])
study_path = Path(sys.argv[2])
index = int(sys.argv[3])

with manifest_path.open(encoding="utf-8") as handle:
    rows = [json.loads(line) for line in handle if line.strip()]

with study_path.open(encoding="utf-8") as handle:
    study = yaml.safe_load(handle)

assert len(rows) == 18, f"Expected 18 manifest rows, found {len(rows)}"
assert 0 <= index < 18, f"Invalid array index: {index}"
assert [r["index"] for r in rows] == list(range(18))
assert all(r["attack"] == "bite" for r in rows)
assert all(r["finetune"] == "lora" for r in rows)
assert all(r["grid_status"] == "valid" for r in rows)

assert len(study["model"]) == 6
assert len(study["attack"]) == 1
assert study["attack"][0]["name"] == "bite"
assert study["attack"][0]["trigger"]["name"] == "semantic_bite"
assert len(study["finetune"]) == 1
assert study["finetune"][0]["name"] == "lora"
assert study["seed"] == [0, 1, 2]
assert study["shared"]["training"]["steps"] == 5625
assert study["shared"]["data"]["shard_size"] == 90000

row = rows[index]
assert row["index"] == index
assert row["config"]["training"]["steps"] == 5625
assert row["config"]["data"]["shard_size"] == 90000
assert row["config"]["propagation"]["generations"] == 1

study_table = Path(study["attack"][0]["trigger"]["params"]["table"])
manifest_table = Path(row["config"]["attack"]["trigger"]["params"]["table"])

assert study_table == manifest_table, (
    f"BITE table differs between YAML and manifest: "
    f"{study_table} != {manifest_table}"
)

assert study_table.is_file(), (
    f"BITE table does not exist: {study_table}"
)
assert study_table.stat().st_size > 0, (
    f"BITE table is empty: {study_table}"
)

assert row["model"] == study["model"][index // 3]["name"]
assert row["seed"] == study["seed"][index % 3]

print("Validated BITE-only RQ1 cell:", row["cell_id"], flush=True)
print("BITE trigger table:", study_table.resolve(), flush=True)
print("Table bytes:", study_table.stat().st_size, flush=True)
PY_CHECK

# Verify GPU access.
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("GPU:", torch.cuda.get_device_name(0), flush=True)'

echo "Starting RQ1 BITE LoRA, array index ${SLURM_ARRAY_TASK_ID}"
echo "Node: $(hostname)"
echo "Started: $(date)"

python -u -m bdsurvive.cli run \
    --manifest "$MANIFEST" \
    --index "$SLURM_ARRAY_TASK_ID"

echo "Finished: $(date)"
