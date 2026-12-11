# Data contract and research protocol

## Task and labels

The intended classification is sentiment **toward a target** with three labels: positive, neutral, negative. The primary comparison uses the same target-labeled examples for two input encodings: `text` alone and `target + [SEP] + text`. This isolates the input-context change more cleanly than comparing unrelated corpora.

## Dataset inventory and references

The repository contains several data files for different purposes. Only the pinned Dong Twitter subset in MSTDS is the default target-dependent benchmark used by the documented Naive Bayes and TD-BiLSTM commands. The other files are optional, task-mismatched, or illustrative; their presence does not mean the project trains on them.

| Local path | Contents and observed size | Intended use and limits |
| --- | --- | --- |
| `data/processed/mstds_twitter_target.csv` | 6,932 target-labeled English Twitter examples: 6,240 train and 692 test; labels are positive, neutral, negative. | Default target-dependent benchmark. Derived from the Dong et al. Twitter source within MSTDS at the pinned revision below. |
| `data/ranit_train.csv` | 2,358 laptop-review aspect annotations in `text`, `span`, `label`, and `ordinal`; labels include 987 positive, 866 negative, 460 neutral, and 45 conflict. | Optional target/aspect sentiment data. Counts and example text match the SemEval-2014 Task 4 laptop aspect-term data, but this checkout does not record a download URL or transformation history for these local files. Treat the attribution as a strong match, not verified file-level provenance. The three-class trainers omit `conflict` with a warning. |
| `data/ranit_test.csv` | 654 laptop-review aspect annotations with the same columns; all 654 local `label` values are blank. | Not usable for supervised evaluation until genuine gold labels are supplied. Do not infer or fill test labels from predictions. Its size matches the SemEval-2014 laptop aspect test set, but local provenance is not recorded. |
| `data/train.csv` | 27,481 rows; columns `textID`, `text`, `selected_text`, `sentiment`; three tweet-level sentiment classes. | Matches the Kaggle Tweet Sentiment Extraction competition training file. `selected_text` is a sentiment-bearing span, not an entity/aspect target. It is not suitable for target-conditioned evaluation as-is. |
| `data/test.csv` | 3,534 rows; columns `textID`, `text`, `sentiment`; three tweet-level sentiment classes. | Matches the Tweet Sentiment Extraction competition test-file shape, where sentiment is provided as input for the extraction task. It has no target annotation and is not a held-out test set for this project's target-conditioned sentiment task. |
| `data/demo_posts.csv` | 11 short, labeled example posts about Phone X. | Hand-authored UI/demo fixture only; not benchmark or training evidence. |
| `data/glove.twitter.27B.200d.pkl/glove.twitter.27B.200d.pkl` | Local pickle file consumed by the TD-BiLSTM trainer as 200-dimensional pretrained word vectors. | The filename indicates Stanford's Twitter GloVe 27B 200d vectors. The original text vectors were trained on 2 billion tweets / 27 billion tokens. The provenance and serialization steps for this particular pickle are not recorded in the checkout; confirm them before redistributing it. |

### Upstream references

1. **MSTDS and Dong Twitter examples.** The project downloads only source `dong2014_target_dependent_twitter` from the [MSTDS dataset card](https://huggingface.co/datasets/rvv-karma/mstds-multi-source-target-dependent-sentiment), pinned to revision [`234accf51425d1d5331998f14bdd57fbe5766426`](https://huggingface.co/datasets/rvv-karma/mstds-multi-source-target-dependent-sentiment/tree/234accf51425d1d5331998f14bdd57fbe5766426). Cite the original paper as well: Li Dong, Furu Wei, Chuanqi Tan, Duyu Tang, Ming Zhou, and Ke Xu. 2014. [“Adaptive Recursive Neural Network for Target-dependent Twitter Sentiment Classification.”](https://aclanthology.org/P14-2009/) ACL 2014, pages 49–54. The MSTDS card describes a multi-source compilation and says licensing/redistribution terms vary by source; follow the Dong source terms and cite both the compilation and original work.
2. **Laptop aspect annotations (probable SemEval match).** The [official SemEval-2014 Task 4 data and tools page](https://alt.qcri.org/semeval2014/task4/index.php?id=data-and-tools) hosts laptop train and test data and annotation guidelines. Cite Maria Pontiki et al. 2014, [“SemEval-2014 Task 4: Aspect Based Sentiment Analysis.”](https://aclanthology.org/S14-2004/) These are product-review aspect annotations, not social-media tweets. SemEval states the data were collected manually within fair-use and provider terms; consult its notice and guidelines. The local `ranit_*.csv` names alone do not establish that these files are the official release.
3. **Tweet Sentiment Extraction.** The local `textID` / `selected_text` schema matches the [Kaggle Tweet Sentiment Extraction competition](https://www.kaggle.com/competitions/tweet-sentiment-extraction), whose task is to select the sentiment-bearing phrase given tweet text and sentiment. The competition data are subject to its rules. The copies in this checkout have no recorded download URL or checksum; verify them against the original before reporting results.
4. **GloVe vectors.** Jeffrey Pennington, Richard Socher, and Christopher Manning. 2014. [“GloVe: Global Vectors for Word Representation.”](https://aclanthology.org/D14-1162/) See the [Stanford GloVe project and downloads](https://nlp.stanford.edu/projects/glove/), which describe the Twitter 27B vectors as uncased, 200-dimensional vectors trained on 2 billion tweets and 27 billion tokens. The project uses a local pickle conversion, not the upstream download format.
5. **Demo fixture.** `data/demo_posts.csv` is authored for this application and has no external dataset citation. Identify it as synthetic/illustrative material in any report.

### Dataset handling and reporting

Keep source files and derived data local unless the applicable terms explicitly allow sharing. Preserve source names, revisions, citations, label mappings, and split assignments. Record the exact file checksum and any conversion or filtering steps when making a research release. Do not combine these datasets into a single score: they differ in domain, task, target definition, and split design. In particular, tweet-level sentiment and selected sentiment spans do not provide the target-specific gold labels required by this project.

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

`POST /api/analyze/topic` requests up to 100 latest English posts through twscrape, deduplicates by post ID, and filters for text mentioning the target or an optional supplied keyword phrase. It reports the actual count and excluded irrelevant results. Fetched posts are saved in local analysis history. twscrape uses X's unofficial web interface and requires a valid authorized session; X access restrictions and account limits can interrupt pagination. A search is a convenience sample, not a representative population sample. These live posts have no ground-truth sentiment labels, so they are model inference examples, not a labeled test set.
