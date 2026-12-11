# Context-Aware Twitter Sentiment Analysis

A local research prototype for predicting **sentiment toward a specified target** in social posts. The research pipeline compares tweet-only and target-plus-tweet inputs. The dashboard can use twscrape to search X for up to 100 latest posts on a topic, then score each post and summarize sentiment and common terms.

## Research task

Given a tweet and a target (for example, `"The camera is excellent"` and `iPhone 17`), predict sentiment toward that target as `positive`, `neutral`, or `negative`. This is target-conditioned sentiment, not stance detection. Topic search uses twscrape and requires your own authorized X session; no credentials are bundled.

## Quick start

Run the one-command setup script in PowerShell:

```powershell
./setup.ps1
```

It installs backend and frontend dependencies, including twscrape. It does not download research datasets or model weights.

### Backend

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
uvicorn backend.app.main:app --reload
```

The API is at `http://127.0.0.1:8000`; interactive API docs are at `/docs`.

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

Set `VITE_API_URL=http://127.0.0.1:8000` in `frontend/.env.local` if the API is hosted elsewhere. Vite proxies `/api` to the local API by default.

## Offline demo

The frontend calls `POST /api/analyze/text` with a target and one or more posts. If no trained model is installed, the API uses a small, transparent lexicon baseline and labels the result as `demo_lexicon`; this is for exercising the product flow, not reporting research results. `data/demo_posts.csv` is illustrative and is not a benchmark dataset.

## Fetch and analyze 100 X posts

The default dashboard mode searches the latest X posts matching the topic using twscrape. It requires an authorized X session cookie export containing `auth_token` and `ct0`. Save the browser cookie export locally (never commit it) and set its path in `.env`:

```dotenv
TWSCRAPE_COOKIES_FILE=artifacts/x-cookies.json
TWSCRAPE_DB_PATH=artifacts/twscrape.db
TWSCRAPE_SEARCH_PRODUCT=Latest
```

The first search imports the cookie export into the local twscrape account database; later searches reuse that session. Replace the cookie file with a fresh export when the X session expires. Restart the backend after changing `.env`, then enter a topic and click **Fetch 100 & analyze**. Topic length is capped at 100 characters. Optional context keywords are comma-separated: up to 10 phrases, 40 characters each, 200 characters total. Search is restricted to English to match the training corpus. Search results are filtered to retain posts mentioning the topic or one of those phrases, then deduplicated and paginated until 100 relevant posts are found or X stops returning pages. The API reports any shortfall and excluded irrelevant posts. Predictions are made by the locally trained target-aware model. twscrape uses X's unofficial web interface; session restrictions and rate limits can prevent a search.

The local SQLite analysis history stores returned post text and metadata. Keep `.env` and cookie files private. Delete the cookie file to remove the locally stored session.

## Research data and training

The complete local dataset inventory, source references, observed file schemas, provenance limits, and usage guidance are documented in [docs/DATA.md](docs/DATA.md).

The project uses the [MSTDS target-dependent sentiment dataset](https://huggingface.co/datasets/rvv-karma/mstds-multi-source-target-dependent-sentiment), pinned to revision `234accf51425d1d5331998f14bdd57fbe5766426`. Its original Dong et al. target-dependent Twitter subset provides tweet text, target, three-class sentiment labels and official train/test files. Only that source is downloaded; unrelated review, finance and news sources are excluded. The downloader keeps the raw CSV locally under the ignored `data/processed/` directory. Review the dataset card and upstream source terms before redistribution or commercial use.

Train both tweet-only and target-aware Bernoulli Naive Bayes models from the pinned dataset:

```powershell
python -m backend.app.training.train_hf_twitter
```

The feature vectors are binary unigram and bigram presence counts, as required by BernoulliNB. Target-aware input is `target + [SEP] + tweet`. Metrics are computed against the dataset's supplied held-out test split; the trainer writes model artifacts plus accuracy, macro-F1 and per-class metrics under `artifacts/`. For an already prepared CSV, `python -m backend.app.training.train_nb --data path/to/pairs.csv` uses the same BernoulliNB configuration.

Train the optional BERT model on a labeled CSV:

```powershell
python -m pip install -e ".[neural]"
python -m pip install -e ".[transformers]"
python -m backend.app.training.train_deep --model bert --data data/processed/mstds_twitter_target.csv --epochs 3
```

BERT downloads its base model the first time it runs. Metrics are read by the Experiments view. Restart the API after training so it loads new artifacts. The 100 live X posts are inference data, not a labeled test set; evaluate classifier quality on the held-out dataset split or manually annotate a separate live sample. Neural/transformer training is separate from setup and must be run explicitly.

### Target-dependent BiLSTM with Twitter GloVe

The TD-BiLSTM uses the pinned Dong Twitter subset at `data/processed/mstds_twitter_target.csv` by default, preserving its train/test partitions. If that CSV is absent, the trainer fetches the same pinned upstream snapshot used by the Naive Bayes downloader. The supplied GloVe pickle at `data/glove.twitter.27B.200d.pkl/glove.twitter.27B.200d.pkl` is used when present. Its first use builds a vocabulary-filtered cache under `artifacts/`; later runs reuse it.

```powershell
python -m pip install -e ".[neural]"
python -m backend.app.training.td_bilstm --epochs 50
```

Weights are saved to `artifacts/best_td_bilstm.pt`; test metrics are included in `artifacts/bilstm_metrics.json`. The API loads the checkpoint on startup and reports TD-BiLSTM under the BiLSTM result tab. It requires target-aware mode; tweet-only mode is marked not applicable. The trainer also accepts Dong three-line files with `--train-raw path\to\train.raw --test-raw path\to\test.raw`, and CSVs with `tweet,target,label` or the project’s `text,span,label` columns.

Inference from Python:

```python
from backend.app.training.td_bilstm import predict_sentiment

print(predict_sentiment("The camera is great, but the battery is awful.", "camera"))
```

## API

- `GET /api/health` — health and active predictor information.
- `POST /api/predict` — classify one `{text,target,mode?}` pair.
- `POST /api/analyze/text` — classify a batch, aggregate counts, and save a local analysis record.
- `POST /api/analyze/topic` — use twscrape to fetch and analyze up to 100 latest X posts for a topic and optional keywords.
- `POST /api/analyze/url` — fetch a single public X/Twitter post by status URL with Twscrape, then score it against the target.
- `GET /api/analyses/{analysis_id}` — retrieve a saved local analysis.

## Project layout

```text
backend/app/       FastAPI API, predictors, persistence, training
data/demo_posts.csv  illustrative UI examples only
docs/              data contract, methodology and limitations
frontend/           React + Vite local dashboard
artifacts/          generated model files and metrics (git-ignored)
```

## Limitations

- BernoulliNB is a traditional sparse baseline and can be wrong, especially for sarcasm, negation, slang, implicit targets, and domains unlike its historical training data.
- Live X/Twitter acquisition requires a configured session and may be affected by X availability, rate limits, and search behavior.
- The project does not claim a three-model comparison until Naive Bayes, LSTM, and BERT have each been trained and evaluated on the same documented splits.
- Analyze only data you are authorized to process; follow the dataset and platform terms, and avoid publishing raw post text where redistribution is restricted.

## Reproducibility

Record dataset name/version, acquisition date, license/terms, preprocessing version, split seed, package versions, and model configuration in the final report. Keep raw data local and excluded from Git.
