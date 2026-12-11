# LSTM dataset and runtime requirements

## Dataset files already in this project

The LSTM uses the existing CSV files directly. It does not create or require a
second, model-specific dataset.

- `data/processed/mstds_twitter_target.csv` is the default Dong Twitter
  benchmark with the supplied train/test split.
- `data/ranit_train.csv` is supported as an optional target-dependent dataset
  with `text`, `span`, `label`, and `ordinal` columns. The loader accepts
  `span` as the target field.
- `data/ranit_test.csv` currently has blank `label` values. It cannot be used
  for supervised evaluation until its sentiment labels are populated.
- `data/train.csv` and `data/test.csv` contain tweet sentiment data, but no
  target/span column. They are not target-dependent examples and cannot be
  used for the target-aware experiment without adding the target annotation
  for each row. `selected_text` is not reliably a target annotation.

## Keep the source structure

Keep the current files and columns as they are. The training loader accepts
`span` as an alias for `target`; `ordinal` is allowed as extra metadata and is
not used as the sentiment label. Each training row must provide:

| Field | Requirement |
| --- | --- |
| `text` | Non-empty post or sentence |
| `span` or `target` | Non-empty target/entity mentioned in the text |
| `label` | Sentiment: `positive`, `neutral`, `negative`, or `0`, `1`, `2` (0=negative, 1=neutral, 2=positive) |
| `ordinal` | Optional source metadata; may be retained unchanged |

Use one row per `(text, target, label)` annotation. A sentence can express
different sentiment toward different targets, so each target needs its own
training example and label. For example, “The screen is great but the battery
is awful” has a positive `screen` row and a negative `battery` row. This is the
target-conditioned task the model learns; it is not a requirement to rewrite
the sentence. The trainer groups rows by full text when making its random
train/validation/test folds, so another target row from the same sentence
cannot leak into a different fold.

The current RANIT training file contains 45 `conflict` labels. The project
predicts three classes, so those rows are excluded with a warning; do not
silently relabel `conflict` as neutral. Remove or correct rows with missing
text, target, or label. At least two supported sentiment classes must remain;
all three are needed for a meaningful three-class comparison. Do not put
ordinal values in `label` unless they actually encode sentiment using the
mapping above.

For a held-out score, the test file must have the same text, target/span, and
ground-truth label fields. If the test labels are unknown, train and make an
internal stratified validation/test split from the labeled training file and
report that as an exploratory split. Do not use an unlabeled test file to
claim evaluation metrics.

## Install and run

Install the optional PyTorch dependency group from the project root:

```powershell
python -m pip install -e ".[neural]"
```

Train the target-dependent GloVe BiLSTM using the Dong Twitter benchmark:

```powershell
python -m backend.app.training.td_bilstm --epochs 50
```

The trainer preserves Dong's test partition and makes its validation split
from training rows only. It accepts Dong three-line `.raw` files or CSV
headers `tweet,target,label`, `text,target,label`, and `text,span,label`.
Model weights, embedding cache, and metrics are written under `artifacts/`.

The original generic BiLSTM/BERT trainer remains in
`backend/app/training/train_deep.py`. The target-dependent GloVe BiLSTM is
implemented in `backend/app/training/td_bilstm.py`; it is the project BiLSTM
shown by the prediction API when its checkpoint is present. It requires
target-aware mode. See the README for the training command and inference call.
