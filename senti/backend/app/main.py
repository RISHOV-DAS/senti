import json
import re
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .analytics import aggregate
from .config import settings
from .database import AnalysisStore, utc_now
from .insights import build_insights
from .predictor import Predictor
from .schemas import (
    AnalysisResponse,
    AnalyzeTextRequest,
    AnalyzeTopicRequest,
    PredictionRequest,
    PredictionResult,
    UrlAnalysisRequest,
)
from .twitter_service import TwiforkFetcher, TwitterCredentialsMissing, TwitterFetchError

store = AnalysisStore(settings.database_path)
predictor = Predictor(settings.model_dir)
twitter_fetcher = TwiforkFetcher()


@asynccontextmanager
async def lifespan(_: FastAPI):
    store.initialize()
    yield


app = FastAPI(
    title="Context-Aware Sentiment API",
    description="Predict sentiment toward a specified topic or entity in social posts.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware, allow_origins=settings.origins, allow_credentials=False,
    allow_methods=["GET", "POST"], allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok", "model": predictor.model_name,
        "live_fetch_enabled": twitter_fetcher.configured,
    }


@app.get("/api/experiments")
def experiments() -> dict:
    """Return recorded metrics without inventing values for untrained models."""
    files = {"Naive Bayes": settings.model_dir / "nb_metrics.json",
             "BiLSTM": settings.model_dir / "bilstm_metrics.json",
             "BERT": settings.model_dir / "bert_metrics.json"}
    output = {}
    for model_name, path in files.items():
        if not path.exists():
            output[model_name] = None
            continue
        try:
            output[model_name] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            output[model_name] = None
    return {"experiments": output}


@app.post("/api/predict", response_model=PredictionResult)
def predict(payload: PredictionRequest) -> dict:
    return predictor.predict(payload.text, payload.target, payload.mode)


@app.post("/api/analyze/text", response_model=AnalysisResponse)
def analyze_text(payload: AnalyzeTextRequest) -> dict:
    if len(payload.texts) > settings.max_batch_size:
        raise HTTPException(413, f"Batch limit is {settings.max_batch_size} posts")
    normalized = [text.strip() for text in payload.texts]
    if any(not text for text in normalized):
        raise HTTPException(422, "Posts cannot be blank")
    predictions = [predictor.predict(text, payload.target.strip(), payload.mode) for text in normalized]
    summary = aggregate(predictions)
    result = {
        "analysis_id": str(uuid4()), "target": payload.target.strip(), "mode": payload.mode,
        "total_posts": len(predictions), "aggregate": summary,
        "predictions": predictions, "created_at": utc_now(), "source": "text",
        "requested_posts": len(predictions),
        "insights": build_insights(payload.target.strip(), predictions, summary), "warnings": [],
    }
    store.save(result)
    return result


@app.post("/api/analyze/topic", response_model=AnalysisResponse)
async def analyze_topic(payload: AnalyzeTopicRequest) -> dict:
    """Fetch up to 100 context-matched X posts, then predict and summarize sentiment."""
    try:
        posts, warning = await twitter_fetcher.fetch(payload.topic, payload.count, payload.keywords)
    except TwitterCredentialsMissing as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except TwitterFetchError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    predictions = [
        {**predictor.predict(post["text"], payload.topic, payload.mode), **post}
        for post in posts
    ]
    summary = aggregate(predictions)
    result = {
        "analysis_id": str(uuid4()), "target": payload.topic, "mode": payload.mode,
        "total_posts": len(predictions), "aggregate": summary, "predictions": predictions,
        "created_at": utc_now(), "source": "twifork_x_search", "requested_posts": payload.count,
        "insights": build_insights(payload.topic, predictions, summary),
        "warnings": [warning] if warning else [],
    }
    store.save(result)
    return result


@app.post("/api/analyze/url", response_model=AnalysisResponse)
async def analyze_url(payload: UrlAnalysisRequest) -> dict:
    """Fetch the post represented by an X status URL, then analyze it in target context."""
    match = re.search(r"/status/(\d+)", payload.url.path)
    if not match:  # Kept as a defensive check alongside the request-model validation.
        raise HTTPException(status_code=422, detail="URL must point to a post status")
    try:
        post = await twitter_fetcher.fetch_tweet(match.group(1))
    except TwitterCredentialsMissing as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except TwitterFetchError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    prediction = {**predictor.predict(post["text"], payload.target.strip(), payload.mode), **post}
    summary = aggregate([prediction])
    result = {
        "analysis_id": str(uuid4()), "target": payload.target.strip(), "mode": payload.mode,
        "total_posts": 1, "aggregate": summary, "predictions": [prediction],
        "created_at": utc_now(), "source": "twifork_x_url", "requested_posts": 1,
        "insights": build_insights(payload.target.strip(), [prediction], summary), "warnings": [],
    }
    store.save(result)
    return result


@app.get("/api/analyses/{analysis_id}", response_model=AnalysisResponse)
def get_analysis(analysis_id: str) -> dict:
    result = store.get(analysis_id)
    if result is None:
        raise HTTPException(404, "Analysis not found")
    return result
