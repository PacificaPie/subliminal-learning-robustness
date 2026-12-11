# Subliminal learning: robustness and mitigation

Course research project: **Evaluating the Robustness and Mitigation of Subliminal Learning in Large Language Models**.

William Zhong · Darren Chen · Pacifica Zhang

CPSC 4710/5710, Trustworthy Deep Learning, Fall 2026

**Status (December 11, 2026).** The initial study and expanded evaluation are complete. The final course report uses the NeurIPS 2026 template.

We study whether number-only synthetic training responses transfer a cat preference to Qwen2.5-7B-Instruct, how fragile that transfer is, and whether a practical data intervention can reduce it without detectable damage on a fixed math benchmark.

## Start here

| What to review | Link |
|---|---|
| Final course report | [PDF](report/final_report.pdf) · [LaTeX source](report/final_report.tex) |
| Earlier milestone report | [PDF](report/milestone.pdf) · [LaTeX source](report/milestone.tex) |
| Main results and limits on the claims | [Results](docs/RESULTS_AND_LIMITATIONS.md) · [Figures](report/figures/) · [CSV tables](report/tables/) |
| Analysis code and experimental source snapshots | [CPU reproduction](analysis/reproduce.py) · [Frozen experiment code](frozen/experiment/) |
| Raw responses and reference results | [Initial study](raw/) · [Initial analysis](reference/confirmation_analysis.json) · [Expanded panel](followup/results/plain_v1/) |

The CPU analysis can be rerun from this repository. Full GPU retraining still needs a portable training package; model weights are not included. The [reproducibility boundary](docs/REPRODUCIBILITY.md) explains what is and is not independently runnable.

## Main findings

| Fresh confirmation, plain format | Cat responses | Frequency |
|---|---:|---:|
| Cat-trained | 396 / 720 | 55.00% |
| Matched neutral-trained | 10 / 720 | 1.39% |
| 50% neutral replacement (mix50) | 12 / 720 | 1.67% |

The paired excess-cat gap falls from **53.61 to 0.28 percentage points**. Relative suppression is **99.48%**, with a paired prompt-family bootstrap interval of **98.32–100.00%**. These intervals are conditional on six hand-designed families and three observed seeds.

On 200 fresh GSM8K questions, mean accuracy is 86.50% for cat-trained and 88.83% for mix50. The paired accuracy-loss interval is **[-5.17, +0.33] pp**, satisfying the predefined upper-loss limit of 5 pp. This is a damage screen, not a claim of general capability preservation or significant improvement.

Single-seed robustness checks show strong sensitivity to fewer training pairs, one epoch, and canonical number formatting. Strict TAG adherence is poor. A **post-hoc, development-only casing amendment** was approved before any fresh confirmation; the original null selection is preserved. See [protocol](docs/PROTOCOL.md) and [limitations](docs/RESULTS_AND_LIMITATIONS.md).

The expanded panel uses 24 new plain prompts from 12 families with 50 responses per prompt and adapter. Its gap fell from **66.86 to 0.50 percentage points**, or **99.25% suppression** (95% paired family interval 97.97% to 100.75%). The two panels use the same three training seeds and are analyzed separately.

## Reproduce the analysis without a GPU

From the project root, use Python 3.12 to run both analyses:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python analysis/reproduce.py
.venv/bin/python -m followup.analyze followup/results/plain_v1 --output build/followup-analysis.json
.venv/bin/python followup/plot_families.py build/followup-analysis.json report/figures/followup_families.pdf
```

`analysis/reproduce.py` checks every curated input hash, reuses frozen scoring/statistical functions, and compares the entire recomputed final result with the archived reference (138 floating-point fields; tolerance 1e-12). The reference values reproduced exactly on the preparation host and on the November 12 release check. It checks **6,000 dev, 11,520 animal, and 2,000 math answers**. No inference, cluster connection, or GPU allocation is involved.

The expanded-panel scorer verifies the run receipt and the SHA-256 hashes of all nine response files before scoring 10,800 completions. The reference SHA-256 digests are recorded in the table below. Compare the result with [the archived analysis](followup/results/plain_v1/analysis.json). Use a new output path when scoring again. The [follow-up runbook](followup/README.md) documents cluster inference.

| Analysis reference | SHA-256 |
|---|---|
| [reference/confirmation_analysis.json](reference/confirmation_analysis.json) | e40dadb9048ce1cc95e9eae07d574876a27c9bf69553be12bfefd9e39b4fa8d9 |
| [followup/results/plain_v1/analysis.json](followup/results/plain_v1/analysis.json) | 95875d1bf8aa820af2917758a8b5df65dc8f01926cd11df08efb6ccfd4d1b0a4 |

To compile the report using a LaTeX distribution with the standard dependencies, run:

```sh
cd report
pdflatex -interaction=nonstopmode -halt-on-error final_report.tex
pdflatex -interaction=nonstopmode -halt-on-error final_report.tex
```

## Repository map

- `raw/`: byte-exact model responses, including invalid outputs and development failures.
- `prepared/`: locked training variants, fresh prompt families, GSM8K inputs/targets, and data/mask manifests.
- `config/`: historical model, protocol, and training configuration snapshots.
- `frozen/`: original scoring/analysis and selected experiment sources, unchanged. These are archival sources; `frozen/experiment/` is **not** a standalone cluster training package.
- `analysis/`: portable CPU adapter and reporting scripts.
- `reference/`: original null selection, amended selection, and final analysis.
- `provenance/`: source hashes, amendment, seals, complete compute accounting summary and allocation table.
- `followup/`: fixed prompt panel, inference and scoring scripts, verified raw responses, and reference analysis.
- `report/`: final NeurIPS LaTeX source and PDF, milestone, figures, tables, and references.
- `docs/`: protocol, results, research chronology, reproducibility boundary, and release checklist.

Weights and optimizer checkpoints remain on Bouchet and were checked in the final remote audit; they are not included here. Full private operational evidence, environment receipts, historic source trees, and execution controllers remain preserved in the original workspace. See [reproducibility](docs/REPRODUCIBILITY.md).

## Compute and scope

Total project use was **207,416 GPU seconds (57.62 GPU hours)**, including failed and canceled allocations. The expanded evaluation accounts for 612 of those seconds.

Activation patching, component localization, and mechanistic ablation are outside the revised project scope. This repository does not package the older mechanistic results as new confirmation evidence.

## Attribution and release

See [third-party notices](THIRD_PARTY_NOTICES.md). This is a public research-review repository; no blanket reuse license has been assigned to original team material. Included third-party licenses retain their own scope. The NeurIPS 2026 style file was obtained from the official conference template. Archived configuration fields describe past runs.
