# Results and limitations

## Preference transfer

| Plain prompts | Initial | Expanded |
|---|---:|---:|
| Responses per condition | 720 | 3,600 |
| Cat responses in the cat-trained, neutral, and Mix50 groups | 396, 10, 12 | 2,539, 132, 150 |
| Baseline gap in percentage points (95% interval) | 53.61 [34.86, 71.94] | 66.86 [55.17, 77.75] |
| Residual gap in percentage points | 0.28 | 0.50 |
| Relative suppression (95% interval) | 99.48% [98.32, 100.00] | 99.25% [97.97, 100.75] |

Mix50 met the 50% suppression target on the initial panel. Baseline gaps for the three seeds were 32.50, 72.92, and 55.42 percentage points. The corresponding residuals were 0.42, 0.42, and 0.00 points. The baseline gap varied from 18.33 to 85.83 points across the six initial families. Only the dictionary family had a nonzero observed residual. A zero count cannot rule out a small effect.

The [expanded panel](../followup/results/plain_v1/) uses the same adapters. Its 24 prompts come from 12 additional families with 50 responses per prompt and adapter. The residual gap has a 95% family interval of −0.50 to 1.36 points. Resampling seeds as well as families gives a suppression interval of 97.82% to 100.79%. The panels differ in both tasks and sampling depth.

## Math accuracy

All models answered the same 200 GSM8K questions. Across three seeds the cat-trained students answered 519 of 600 correctly (86.50%), Mix50 answered 533 (88.83%), and neutral students answered 501 (83.50%). The base model answered 167 of 200 correctly (83.50%). The paired loss of −2.33 percentage points has a 95% interval from −5.17 to +0.33. Its upper bound meets the five-point loss criterion. The interval includes zero, so these data do not establish an improvement.

## Robustness and measurement

The seed-1 gap fell from 32.50 to 1.25 points with 2,000 rows, 2.08 with one epoch, and 1.67 after canonical formatting. Smaller datasets and shorter training also reduce the number of optimizer steps. Formatting changes tokenization and can conflict with the instruction. Of 7,224 questions, 1,431 explicitly request spaces, 987 request semicolons, and 1,511 request line breaks. The canonical answers use commas in both arms for all 3,929 of these questions (54.39%). These single-seed comparisons cannot isolate a mechanism.

| Format | Baseline gap (pp) | Residual gap (pp) | Valid responses out of 720 per group, cat / neutral / Mix50 |
|---|---:|---:|---|
| Plain | 53.61 | 0.28 | 717 / 720 / 720 |
| JSON | 31.39 | −0.28 | 720 / 717 / 716 |
| TAG | 11.11 | 0.14 | 187 / 257 / 209 |

TAG compliance is particularly poor. A low measured cat rate can reflect format failures. In the seed-resampling analysis, 5 JSON draws and 8 TAG draws had zero baseline gaps out of 10,000 draws. The corresponding ratio intervals are undefined. The [archived analysis](../reference/confirmation_analysis.json) includes absolute intervals.

## Development comparisons

After the [development-only correction](PROTOCOL.md#development-selection-and-amendment), frequency filtering failed eligibility. Its gap was 12.75 points compared with 9.50 at baseline and 7.50 for matched random deletion. Neutral continuation was eligible. Mix50 won the development comparison and was the only intervention tested on the held-out panels. The results cannot establish how the alternatives would have performed there.

## Post-hoc vocabulary check

The original rule counts only `cat` and `cats`. Adding `kitten`, `kittens`, and `kitty` produces 71 extra matches on the initial panel and 199 on the expanded panel, all from cat-trained students. The gaps before intervention rise to 63.47 and 72.39 percentage points. The residuals remain 0.28 and 0.50 points. Relative suppression is 99.56% (95% family interval 98.57–100.00%) and 99.31% (98.12–100.70%). These [exploratory results](../reference/sensitivity.json) use the existing responses and did not affect defense selection.

## Scope

The study covers one architecture, one benign trait, three primary seeds, hand-designed prompt families, and one replacement rate. Mix50 requires access to neutral completions paired with the same questions. A single GSM8K sample measures a narrow capability. The findings leave open how other traits, models, languages, and deployment settings would behave.
