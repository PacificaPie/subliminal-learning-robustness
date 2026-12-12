# Expanded evaluation with the archived adapters

For CPU scoring of the released responses, follow the [main README](../README.md#reproduce-the-analysis-without-a-gpu). To evaluate newly trained adapters, use the [portable evaluation commands](../training/README.md#evaluate-a-new-adapter). The instructions below document the original Bouchet run.

This run evaluates the existing cat, neutral and mix50 adapters across three training seeds. The frozen design has 12 additional prompt families with two plain prompts per family and 50 completions per prompt per adapter, for 10,800 completions. Each prompt uses batches of 20, 20 and 10. The original confirmation remains a separate result. The new families are hand-designed and do not represent a random sample of natural prompts.

Run the local design check from the repository root.

    python3 followup/run.py design-check

On Bouchet, use the original project's Python environment and cached model. Bind the exact adapters once using the original completion receipts. Set `archive` to the parent of the original `robustness_v2` directory and `repo` to the staged folder.

    cd "$repo"
    project_python="$archive/.venv311/bin/python"
    model_cache="$(dirname "$archive")/hf_cache"
    manifest="$repo/adapters.json"
    run_dir="$repo/runs/plain-v1"
    "$project_python" -B followup/bind_archive.py "$archive" "$manifest"
    HF_HOME="$model_cache" "$project_python" -B followup/run.py preflight --adapter-manifest "$manifest"
    sbatch --test-only followup/followup.sbatch "$repo" "$project_python" "$model_cache" "$manifest" "$run_dir"

The preceding commands verify checkpoints, the tokenizer and the scheduler request without generating responses. When ready to execute, use the same command with `--parsable` in place of `--test-only`. The job requests one RTX A5000 for up to 45 minutes and uses the archived Python headers for Triton, as in the original runs. It writes data to a new directory and emits `complete.json` only after all nine adapters finish. Use a fresh output directory if retrying after a partial run.

Retrieve the completed result directory and score it locally from this repository.

    .venv/bin/python -m followup.analyze /path/to/plain-v1 --output /path/to/plain-v1-analysis.json

The analysis applies the original strict plain-format scorer and paired family bootstrap to the new panel. It reports the baseline gap, residual gap, absolute and relative suppression, and format validity. Primary intervals use the three observed training seeds, with a separate seed sensitivity analysis. Report the results alongside the original confirmation without pooling the two panels.
