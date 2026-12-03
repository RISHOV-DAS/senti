# Data contract and research protocol

## Task and labels

The intended classification is sentiment **toward a target** with three labels: positive, neutral, negative. The primary comparison uses the same target-labeled examples for two input encodings: `text` alone and `target + [SEP] + text`. This isolates the input-context change more cleanly than comparing unrelated corpora.

## Dataset choice and caveat

Training uses the Hugging Face [MSTDS target-dependent sentiment dataset](https://huggingface.co/datasets/rvv-karma/mstds-multi-source-target-dependent-sentiment), pinned at revision `234accf51425d1d5331998f14bdd57fbe5766426`. The downloader filters to the `dong2014_target_dependent_twitter` source, which provides tweet text, a target, a three-class sentiment label, and separate train/test assignments. It excludes review, finance, and news sources in the larger compilation. This is a historical Twitter corpus, so the live model can face domain shift on current X language, products, and topics.

The pinned source contributed 6,240 training and 692 held-out test rows. The dataset card says license and redistribution requirements vary among underlying sources; review its licensing section and source citations before publication or commercial use. Data is downloaded locally and excluded from Git. The held-out rows are used only for evaluation, not fitting.

## CSV input format

Required columns:

| Column | Meaning |
| --- | --- |
| `text` | English post text |
| `target` | entity, topic, or proposition being evaluated |
| `label` | `positive`, `neutral`, or `negative`; alternatively `0`, `1`, `2` |

Optional `split` column: `train`, `validation`, or `test`. If absent, the trainer creates a stratified 80/20 split with seed 42; this is exploratory, not an official benchmark result. Preserve source partitions where possible and do not tune on the held-out test set. Use `--label-scheme semeval-five-point` only for five-level labels (strings or values -2 through 2).

Rows with blank text/target, unknown labels, or duplicate `(text,target,label)` values are dropped during loading. The metrics record the retained row and label counts. The text cleaner keeps emoji, hashtag content, and negation; it removes URL strings and normalizes whitespace.

## Example only

`data/demo_posts.csv` is hand-authored UI fixture data. It must never be used to claim benchmark accuracy or generalization.

## Live topic analysis

`POST /api/analyze/topic` requests up to 100 latest English posts through Twifork, deduplicates by post ID, and filters for text mentioning the target or an optional supplied keyword phrase. It reports the actual count and excluded irrelevant results. Fetched posts are saved in local analysis history. Twifork uses an unofficial X web-client interface and requires a valid session; X access restrictions and account limits can interrupt pagination. A search is a convenience sample, not a representative population sample. These live posts have no ground-truth sentiment labels, so they are model inference examples, not a labeled test set.
