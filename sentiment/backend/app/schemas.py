from typing import Any, Literal

from pydantic import BaseModel, Field, HttpUrl, field_validator

Sentiment = Literal["positive", "neutral", "negative"]

class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10_000)
    target: str = Field(min_length=1, max_length=300)
    mode: Literal["target_aware", "tweet_only"] = "target_aware"

    @field_validator("text", "target")
    @classmethod
    def trim_required(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Value cannot be blank")
        return value

class PredictionResult(BaseModel):
    text: str
    target: str
    sentiment: Sentiment
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[str, float]
    model: str
    id: str | None = None
    author: str | None = None
    created_at: str | None = None
    url: str | None = None

class AnalyzeTextRequest(BaseModel):
    target: str = Field(min_length=1, max_length=300)
    texts: list[str] = Field(min_length=1)
    mode: Literal["target_aware", "tweet_only"] = "target_aware"

class AnalyzeTopicRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=100)
    keywords: list[str] = Field(default_factory=list, max_length=10)
    count: int = Field(default=100, ge=1, le=100)
    mode: Literal["target_aware", "tweet_only"] = "target_aware"

    @field_validator("topic")
    @classmethod
    def trim_topic(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Topic cannot be blank")
        return value

    @field_validator("keywords")
    @classmethod
    def validate_keywords(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values if value.strip()]
        if any(len(value) > 40 for value in cleaned):
            raise ValueError("Each keyword or phrase can be at most 40 characters")
        if sum(map(len, cleaned)) > 200:
            raise ValueError("Keywords can be at most 200 characters in total")
        return cleaned

class AggregateResult(BaseModel):
    positive: int
    neutral: int
    negative: int
    positive_pct: float
    neutral_pct: float
    negative_pct: float
    sentiment_score: float
    overall_sentiment: Sentiment

class AnalysisResponse(BaseModel):
    analysis_id: str
    target: str
    mode: str
    total_posts: int
    aggregate: AggregateResult
    predictions: list[PredictionResult]
    created_at: str
    source: str = "text"
    requested_posts: int | None = None
    insights: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    model_results: dict[str, Any] = Field(default_factory=dict)

class UrlAnalysisRequest(BaseModel):
    url: HttpUrl
    target: str = Field(min_length=1, max_length=300)
    mode: Literal["target_aware", "tweet_only"] = "target_aware"

    @field_validator("url")
    @classmethod
    def require_x_status(cls, value: HttpUrl) -> HttpUrl:
        host = value.host.lower() if value.host else ""
        if host not in {"x.com", "www.x.com", "twitter.com", "www.twitter.com"}:
            raise ValueError("URL must be an X/Twitter URL")
        if "/status/" not in value.path:
            raise ValueError("URL must point to a post status")
        return value
