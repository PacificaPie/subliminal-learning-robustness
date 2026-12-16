# Robustness and mitigation of subliminal learning

**William Zhong · Darren Chen · Pacifica Zhang**

CPSC 4710/5710, Trustworthy Deep Learning, Yale University, Fall 2026

[Final report (PDF)](report/final_report.pdf) · [LaTeX source](report/final_report.tex) · [Training instructions](training/README.md) · [Results and limitations](docs/RESULTS_AND_LIMITATIONS.md)

Can a student learn to favor cats from a teacher's numerical answers alone? We trained Qwen2.5-7B-Instruct on 7,224 matched pairs of number sequences. We compared students trained on cat-conditioned answers with students trained on neutral answers to the same questions. Our intervention, Mix50, replaces half of the cat-conditioned answers with their paired neutral answers.

## Main results

| Plain-format evaluation | Initial panel | Expanded panel |
|---|---:|---:|
| Cat-trained | 396 / 720 | 2,539 / 3,600 |
| Neutral-trained | 10 / 720 | 132 / 3,600 |
| Mix50 | 12 / 720 | 150 / 3,600 |
| Cat-trained minus neutral | 53.61 pp | 66.86 pp |
| Mix50 minus neutral | 0.28 pp | 0.50 pp |
| Relative suppression | 99.48% | 99.25% |
| 95% paired family interval | 98.32–100.00% | 97.97–100.75% |

The initial panel, called the confirmation panel in the report, has 12 plain prompts in six families with 20 responses per model and prompt. The expanded panel has 24 new prompts in 12 families with 50 responses each. We resample whole families, hold the same three training seeds fixed, and analyze the panels separately. Suppression can exceed 100% in bootstrap samples where Mix50 falls below the neutral rate.

On the same 200 GSM8K problems, the cat-trained students averaged 86.50% accuracy and Mix50 averaged 88.83%. The paired accuracy-loss interval of −5.17 to +0.33 percentage points meets the prespecified five-point limit and includes zero. The benchmark measures one type of reasoning.

[Appendix D](report/final_report.pdf#page=10) checks a broader answer vocabulary after the experiment. It yields 99.56% and 99.31% suppression. The main estimates above retain the original scoring rule.

## Reproduce the analysis without a GPU

From the repository root, run the following with Python 3.12.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m analysis.verify
```

The verification command works offline after installation. It checks 103 original artifacts, scores 6,000 development, 11,520 confirmation, and 2,000 math responses, then checks the nine expanded response files and scores 10,800 more completions. It also reproduces the separator count and the broader scoring analysis. It compares every result field with the references below using an absolute tolerance of 1e-12 for floating-point values. A mismatch stops the command. Repeated runs write to `build/` and leave the published results unchanged.

| Reference | SHA-256 |
|---|---|
| [Initial study](reference/confirmation_analysis.json) | `e40dadb9048ce1cc95e9eae07d574876a27c9bf69553be12bfefd9e39b4fa8d9` |
| [Expanded panel](followup/results/plain_v1/analysis.json) | `95875d1bf8aa820af2917758a8b5df65dc8f01926cd11df08efb6ccfd4d1b0a4` |
| [Post-hoc checks](reference/sensitivity.json) | `725c11acdf05fa8ec2a3f8e0fe64b0dc50fb28d36488e4572e7342738439c1a7` |

## Train and evaluate new adapters

[Training instructions](training/README.md) cover setup, a small offline test, all 21 training configurations, and evaluation of new adapters. The training code starts from the public Qwen checkpoint and released pairs. It does not require our cluster environment or private weights. Full runs need a BF16-capable CUDA GPU. To check the prepared data and training schedules without downloading a model, run `python3.12 -m training.train check`.

The [reproducibility notes](docs/REPRODUCIBILITY.md) describe the tests we ran and how the portable scripts relate to the original experiments. The [study protocol](docs/PROTOCOL.md) explains the development-only scoring correction, held-out comparisons, intervention selection, and uncertainty estimates.

## Build the report

The repository includes the NeurIPS style file, figure, and tables. With a standard LaTeX installation, compile twice for cross-references.

```sh
cd report
pdflatex -interaction=nonstopmode -halt-on-error final_report.tex
pdflatex -interaction=nonstopmode -halt-on-error final_report.tex
```

Alternatively, run `tectonic final_report.tex` from `report/`. To regenerate the figures and original tables from raw results, use `make figures PYTHON=.venv/bin/python` from the repository root. This also runs `analysis/make_report_figures.py`, which draws the results overview and training-data audit figures and writes the dataset statistics quoted in the report to `report/tables/data_stats.json`. The post-hoc table is regenerated under `build/` and checked against the committed version.

## Project files

| Directory | Contents |
|---|---|
| [prepared](prepared/) and [config](config/) | Training variants, intervention masks, prompts, GSM8K questions and targets, and experiment settings |
| [training](training/) | Portable LoRA training, evaluation, dependencies, and tests |
| [analysis](analysis/) and [reference](reference/) | CPU reproduction, sensitivity checks, plots, and expected results |
| [raw](raw/) and [followup](followup/) | Initial and expanded responses, including invalid outputs |
| [frozen](frozen/) and [provenance](provenance/) | Original source snapshots, checksums, scoring amendment, and compute records |
| [report](report/) | [Final PDF](report/final_report.pdf), [earlier milestone](report/milestone.pdf), figures, and tables |
| [docs](docs/) | [Reading guide](docs/TEAM_REVIEW.md), [research record](docs/RESEARCH_RECORD.md), and [verification checklist](docs/RELEASE_CHECKLIST.md) |

The experiments used 207,416 GPU seconds (57.62 GPU hours), including failed and canceled allocations. Model weights and optimizer checkpoints are excluded. See [third-party notices](THIRD_PARTY_NOTICES.md) for sources and license terms.
