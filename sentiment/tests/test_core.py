import asyncio
from types import SimpleNamespace

import pytest

from backend.app.analytics import aggregate
from backend.app.main import (
    analyze_text,
    analyze_topic,
    analyze_url,
    get_analysis,
    store,
    twitter_fetcher,
)
from backend.app.predictor import Predictor, clean_text
from backend.app.schemas import (
    AnalysisResponse,
    AnalyzeTextRequest,
    AnalyzeTopicRequest,
    UrlAnalysisRequest,
)
from backend.app.training.train_nb import format_input, load_data, prepare_split
from backend.app.twitter_service import TwscrapeFetcher, build_search_query, is_context_relevant

def test_clean_text_removes_urls_but_keeps_social_markers():
    assert clean_text("Love it! #Great 😍 https://example.com/a") == "Love it! #Great 😍"

def test_demo_predictor_returns_valid_distribution():
    prediction = Predictor(model_dir=__import__("pathlib").Path("missing-artifacts")).predict(
        "I love this fantastic camera", "Phone X"
    )
    assert prediction["sentiment"] == "positive"
    assert prediction["model"] == "demo_lexicon"
    assert sum(prediction["probabilities"].values()) == pytest.approx(1.0)

def test_input_format_is_target_conditioned_only_when_enabled():
    assert format_input("great camera", "Phone X", "target_aware") == "Phone X [SEP] great camera"
    assert format_input("great camera", "Phone X", "tweet_only") == "great camera"

def test_context_query_and_relevance_filter():
    assert build_search_query("Phone X", ["battery", "camera quality"]) == (
        '"Phone X" ("battery" OR "camera quality") lang:en'
    )
    assert is_context_relevant("Phone X has excellent battery life", "Phone X")
    assert is_context_relevant("Camera quality is excellent", "Phone X", ["camera quality"])
    assert not is_context_relevant("Unrelated post about lunch", "Phone X", ["battery"])

def test_topic_keyword_limits():
    payload = AnalyzeTopicRequest(topic="Phone X", keywords=["battery life", "camera"])
    assert payload.keywords == ["battery life", "camera"]
    with pytest.raises(ValueError):
        AnalyzeTopicRequest(topic="Phone X", keywords=["x" * 41])
    with pytest.raises(ValueError):
        AnalyzeTopicRequest(topic="x" * 101)

def test_five_point_label_collapse_and_split(tmp_path):
    data = tmp_path / "pairs.csv"
    data.write_text(
        "text,target,label,split\n"
        "Love it,Phone,-2,train\n"
        "It is fine,Phone,0,validation\n"
        "Hate it,Phone,2,test\n"
        "Great,Phone,highlypositive,test\n",
        encoding="utf-8",
    )
    frame = load_data(data, "semeval-five-point")
    train, test = prepare_split(frame, seed=42)
    assert set(frame.label) == {"positive", "neutral", "negative"}
    assert len(train) == 2
    assert len(test) == 2

def test_aggregate_counts_and_score():
    summary = aggregate([
        {"sentiment": "positive"}, {"sentiment": "negative"}, {"sentiment": "neutral"},
    ])
    assert summary["positive"] == summary["neutral"] == summary["negative"] == 1
    assert summary["sentiment_score"] == 0
    assert summary["overall_sentiment"] == "neutral"

def test_analysis_api_persists_results_and_analyzes_post_url(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "path", tmp_path / "analyses.sqlite3")
    store.initialize()
    analysis = analyze_text(AnalyzeTextRequest(
        target="Phone X", texts=["Great camera", "The price is ridiculous"],
    ))
    assert analysis["total_posts"] == 2
    assert analysis["aggregate"]["positive"] + analysis["aggregate"]["negative"] + analysis["aggregate"]["neutral"] == 2
    assert get_analysis(analysis["analysis_id"])["analysis_id"] == analysis["analysis_id"]
    async def fake_fetch_tweet(tweet_id):
        assert tweet_id == "123"
        return {
            "id": tweet_id, "text": "Phone X has a great camera", "author": "example",
            "created_at": "today", "url": "https://x.com/example/status/123",
        }

    monkeypatch.setattr(twitter_fetcher, "fetch_tweet", fake_fetch_tweet)
    url_analysis = asyncio.run(analyze_url(UrlAnalysisRequest(
        url="https://x.com/example/status/123", target="Phone X",
    )))
    assert url_analysis["source"] == "twscrape_x_url"
    assert url_analysis["total_posts"] == 1
    assert url_analysis["predictions"][0]["url"] == "https://x.com/example/status/123"

def test_twscrape_fetcher_returns_one_hundred_relevant_posts(tmp_path):
    cookies = tmp_path / "cookies.json"
    cookies.write_text('{"auth_token":"token","ct0":"csrf"}', encoding="utf-8")

    class FakePool:
        async def add_account_cookies(self, username, cookie_export):
            assert username == "context-sentiment-local"
            assert cookie_export == cookies.read_text(encoding="utf-8")

    class FakeAPI:
        pool = FakePool()

        async def search(self, query, limit, kv):
            assert (query, limit, kv) == ('"Phone X" lang:en', 500, {"product": "Latest"})
            for index in range(100):
                yield SimpleNamespace(
                    id=index,
                    rawContent=f"Phone X post {index}",
                    user=SimpleNamespace(username="tester"),
                    date="today",
                )

    config = SimpleNamespace(
        twscrape_cookies_file=cookies,
        twscrape_db_path=tmp_path / "twscrape.db",
        twscrape_search_product="Latest",
    )
    posts, warning = asyncio.run(
        TwscrapeFetcher(config, api_factory=FakeAPI).fetch("Phone X", 100)
    )
    assert len(posts) == 100
    assert warning is None

def test_topic_analysis_scores_and_summarizes_fetched_posts(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "path", tmp_path / "topic-analyses.sqlite3")
    store.initialize()

    async def fake_fetch(topic, count, keywords):
        assert (topic, count, keywords) == ("Phone X", 100, [])
        return ([{"id": "1", "text": "Phone X battery is amazing", "author": "tester",
                  "created_at": "today", "url": "https://x.com/tester/status/1"}],
                "X returned 1 of 100 requested posts.")

    monkeypatch.setattr(twitter_fetcher, "fetch", fake_fetch)
    result = asyncio.run(analyze_topic(AnalyzeTopicRequest(topic="Phone X", count=100)))
    validated = AnalysisResponse.model_validate(result)
    assert validated.source == "twscrape_x_search"
    assert validated.total_posts == 1
    assert validated.requested_posts == 100
    assert validated.predictions[0].url == "https://x.com/tester/status/1"
    assert validated.warnings
    assert any("Across 1 posts about Phone X" in insight for insight in validated.insights)
