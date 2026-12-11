#!/usr/bin/env bash
#SBATCH --job-name=sl-preference-followup
#SBATCH --partition=education_gpu
#SBATCH --gpus=a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=sl-preference-followup-%j.log

set -euo pipefail
if [[ $# -ne 5 ]]; then
    echo "Usage: sbatch followup/followup.sbatch REPO PYTHON HF_CACHE ADAPTERS_JSON OUTPUT_DIR" >&2
    exit 2
fi
repo=$1
python=$2
hf_cache=$3
adapters=$4
output=$5
cd "$repo"
headers="$(dirname "$python")/../../pilot/python_headers/usr/include/python3.11"
test -r "$headers/Python.h" || { echo "Missing archived Python headers: $headers" >&2; exit 2; }
unset PYTHONPATH PYTHONHOME
export C_INCLUDE_PATH="$headers${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HOME="$hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$python" followup/run.py infer --adapter-manifest "$adapters" --output "$output"
