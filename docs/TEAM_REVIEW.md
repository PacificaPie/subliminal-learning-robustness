# Guide to the final report

The [eight-page PDF](../report/final_report.pdf) contains five pages of main text, one page of references, and two appendix pages. The [milestone](../report/milestone.pdf) records the earlier stage of the project. Its future-work section reflects the plan at that time.

| Question | Where to look |
|---|---|
| What does a cat preference tell us about data screening? | Pages 1–2 and [protocol](PROTOCOL.md) |
| How were the three interventions compared? | Page 3, Appendix A, and [development results](../reference/amended_selection.json) |
| How large was transfer on each panel? | Table 2, Figure 1, and [results](RESULTS_AND_LIMITATIONS.md) |
| Why does the formatting comparison need care? | Table 3, page 5, and [separator counts](../reference/sensitivity.json) |
| Did replacement affect math accuracy? | Section 5.3 and Appendix B |
| Does counting more words for cats change the conclusion? | Appendix C and [analysis code](../analysis/sensitivity.py) |
| What did each author contribute? | Page 5 and [contribution statement](../report/contributions.tex) |
| How can I check the numbers? | [CPU verification](../README.md#reproduce-the-analysis-without-a-gpu) and [retraining](../training/README.md) |

The two panels use the same nine adapters. The expanded evaluation changes the prompts and increases the completions per prompt. Its estimates apply to this new panel. The post-hoc vocabulary check uses the existing responses and had no role in selecting the intervention.
