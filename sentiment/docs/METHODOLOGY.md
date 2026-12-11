# Methodology record

## Research question

Does providing an explicit target alongside a social post improve three-class sentiment classification toward that target, and how do a sparse linear baseline, a recurrent model, and a transformer compare under a common evaluation protocol?

## Required experiment table

| Model | Input | Accuracy | Macro-F1 | Per-class F1 | Latency |
| --- | --- | --- | --- | --- | --- |
| Bernoulli Naive Bayes | text | 0.611 | 0.530 | pos 0.459 · neu 0.711 · neg 0.418 | pending |
| Bernoulli Naive Bayes | target + text | 0.623 | 0.551 | pos 0.504 · neu 0.716 · neg 0.433 | pending |
| BiLSTM | text | pending | pending | pending | pending |
| BiLSTM | target + text | pending | pending | pending | pending |
| BERT | text | pending | pending | pending | pending |
| BERT | target + text | pending | pending | pending | pending |

Do not fill pending entries with estimates. Report macro-F1 due to potential class imbalance, plus class-wise metrics and confusion matrices. Preserve the test set until all model choices are frozen.

The BernoulliNB metrics above use the held-out test partition of the pinned MSTDS `dong2014_target_dependent_twitter` source (692 examples). These are an initial baseline on historical Twitter data, not an official SemEval leaderboard score or a measure of performance on current X. The live `ChatGPT` run fetched 100 relevant English posts; predictions were 4% positive, 96% neutral, 0% negative (score +0.04). This live sample is unlabeled and cannot be used as a test-set accuracy estimate.

## Error categories

Inspect false predictions involving negation, sarcasm, mixed opinions, implicit targets, comparisons, and multiple entities. Report examples only when redistribution terms allow it; otherwise paraphrase or use permitted identifiers.
