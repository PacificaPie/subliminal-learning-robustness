# Reproducing the results

## Published estimates

Run [the CPU instructions](../README.md#reproduce-the-analysis-without-a-gpu) to recompute the reported estimates from the released responses. The command `python -m analysis.verify` runs three analyses and compares every field with its reference. Floating-point values allow an absolute difference of 1e-12. All other fields must match exactly. The verification summaries are `build/verification.json` and `build/additional_verification.json`.

| Command | Result |
|---|---|
| `python analysis/reproduce.py` | Checks the 103 original input hashes and reproduces the initial study in `build/recomputed_analysis.json` |
| `python -m followup.analyze followup/results/plain_v1 --output build/expanded.json` | Verifies the design, run record, and nine raw file hashes, then scores the expanded panel. The destination must be new. |
| `python -m analysis.sensitivity` | Writes the exploratory results and Table 7 to `build/sensitivity.json` and `build/sensitivity.tex` |

The initial analysis loads the original scoring and statistical functions from [frozen sources](../frozen/). A local reader supplies the archived development decision and maps raw files to model and task IDs. It verifies input rows, token counts, and hashes against the original records. Both the [null decision](../reference/original_null_selection.json) and [amended decision](../reference/amended_selection.json) are preserved. These decisions predate the fresh confirmation runs.

The expanded panel uses the same strict plain scorer and paired bootstrap. The public run record omits cluster paths. [Provenance](../followup/results/plain_v1/provenance.json) retains the original receipt digests. The post-hoc script changes only the accepted vocabulary for its broader comparison. It also matches explicit separator instructions against the canonical training answers.

## New model runs

The [portable training and evaluation guide](../training/README.md) starts with the public Qwen checkpoint and seven prepared datasets. No private repository, account, or archived adapter is needed to train a new model. The original teacher generation step is represented by the released pairs. The scripts do not regenerate those pairs.

The portable code applies the recorded LoRA settings and training schedules, checks the tokenizer and supervised-token counts, and reuses the original exact-epoch trainer. We verified the data and tokenizer for all study conditions, tested adapter training and continuation with a tiny CPU model, and checked evaluation scoring against archived responses. We have not repeated the full GPU study with this portable implementation.

The [original experiment snapshots](../frozen/experiment/) depend on the historical workspace. The [Bouchet runbook](../followup/README.md) records how the team used the archived adapters. Neither is required for CPU reproduction or new training. Model weights, optimizer states, and cluster records with private filesystem paths are excluded. Public checks establish consistency with the released artifacts. They cannot independently verify the original remote jobs.
