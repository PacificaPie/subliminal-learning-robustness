# Research chronology and evidence

| Stage | Evidence and decisions |
|---|---|
| Earlier study | Generated paired numeric responses and trained three cat and three neutral adapters. Earlier animal and math tests were excluded from fresh confirmation. |
| October 19–20 | Focused the project on replication, behavioral robustness, and mitigation. |
| October 28 | Fixed training variants, the development selection rule, six confirmation prompt families, and 200 unused GSM8K questions. The [original research manifest](../provenance/research_LOCK.json) records input hashes. |
| October 28–29 | Completed a smoke test, seven screening training jobs, and nine development evaluations. The lowercase parser selected no eligible defense. |
| November 2 | Corrected the case requirement for development only, after inspecting those answers and before fresh confirmation. The same eligibility and ranking rules selected Mix50. Both decisions are archived. |
| November 2 | Cross-platform differences of at most 5.56e-17 motivated a 1e-12 tolerance for numerical regression checks. The selection and scoring rules stayed fixed. The final stage added eight training runs, six development evaluations, and 26 confirmation evaluations. |
| November 12 | Published the original study data and CPU verification. The original analysis matched all 138 floating-point fields exactly. |
| December 11 | Evaluated the same nine adapters on 24 new plain prompts from 12 families. A failed allocation used 145 seconds before inference. The successful retry generated 10,800 responses in 467 seconds. |
| Final analysis | Rescored the original and expanded plain responses with a broader vocabulary, counted separator conflicts, and added a portable training and evaluation implementation. These checks used no additional GPU time. |

## Compute accounting

The [allocation table](../provenance/allocations.json) and [compute summary](../provenance/compute_summary.json) cover the study through November 2. The 206,804 GPU seconds include 139,620 seconds from earlier work and count failed and canceled allocations. Adding 612 seconds for the expanded panel gives 207,416 seconds, or 57.62 GPU hours.

## Artifact records

[Original file checksums](../provenance/copied_files.json) cover the curated experimental inputs and raw responses. The [expanded run](../followup/results/plain_v1/run.json) records checkpoint hashes, and its [completion record](../followup/results/plain_v1/complete.json) identifies the nine output files. The [README](../README.md#reproduce-the-analysis-without-a-gpu) lists the result digests. The [reproduction guide](REPRODUCIBILITY.md) explains which checks can be performed from a public checkout.
