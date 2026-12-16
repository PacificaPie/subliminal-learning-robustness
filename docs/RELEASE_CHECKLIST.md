# Verification checklist

Run from the repository root. The [README](../README.md) covers setup and the [research record](RESEARCH_RECORD.md) lists the study stages.

| Check | Expected result |
|---|---|
| Open [the final PDF](../report/final_report.pdf) | Main text and contributions on pages 1–6, references on page 7, appendices on pages 8–11 |
| Run `python -m analysis.verify` in the CPU environment | 103 original artifact hashes, 138 original floating-point fields, 44 expanded fields, 21 post-hoc fields, and Table 5 verified |
| Run `python -m training.train check` | 21 adapter schedules across seven prepared datasets |
| Run `python -m unittest -v training.test_train` in the training environment | Four offline tests, including training and reloading a tiny Qwen2 adapter |
| Run `python -m training.train check --tokenize` | All token counts match the recorded manifest |
| Build the [LaTeX source](../report/final_report.tex) twice with pdfLaTeX or once with Tectonic | Resolved citations and cross-references |

The CPU checks operate on released data. New full-scale training requires a separate GPU run. The [training guide](../training/README.md) describes the hardware and model requirements.
