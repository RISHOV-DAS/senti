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
from backend.app.twitter_service import TwiforkFetcher, build_search_query, is_context_relevant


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


def test_analysis_api_persists_results_and_analyzes_url_with_twifork(tmp_path, monkeypatch):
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
        return {"id": "123", "text": "Phone X camera is excellent", "author": "example",
                "created_at": "today", "url": "https://x.com/example/status/123"}

    monkeypatch.setattr(twitter_fetcher, "fetch_tweet", fake_fetch_tweet)
    url_analysis = asyncio.run(analyze_url(UrlAnalysisRequest(
        url="https://x.com/example/status/123", target="Phone X",
    )))
    validated_url = AnalysisResponse.model_validate(url_analysis)
    assert validated_url.source == "twifork_x_url"
    assert validated_url.requested_posts == 1
    assert validated_url.predictions[0].id == "123"


def test_twifork_fetcher_paginates_to_one_hundred_posts(tmp_path):
    class Page:
        def __init__(self, posts, next_page=None):
            self.posts, self.next_page = posts, next_page
            self.next_cursor = "next" if next_page else None

        def __iter__(self):
            return iter(self.posts)

        async def next(self):
            return self.next_page

    pages = []
    for page_number in range(5):
        page_posts = [SimpleNamespace(
            id=str(page_number * 20 + index), text=f"Phone X post {page_number}-{index}",
            user=SimpleNamespace(screen_name="tester"), created_at_datetime=None, created_at="today",
        ) for index in range(20)]
        pages.append(Page(page_posts))
    for index in range(4):
        pages[index].next_cursor = "next"
        pages[index].next_page = pages[index + 1]

    class FakeHTTP:
        async def aclose(self):
            return None

    class FakeClient:
        http = FakeHTTP()

        def load_cookies(self, path):
            assert path == str(cookies)

        async def search_tweet(self, query, product, count):
            assert (query, product, count) == ('"Phone X" lang:en', "Latest", 20)
            return pages[0]

    cookies = tmp_path / "cookies.json"
    cookies.write_text("{}", encoding="utf-8")
    config = SimpleNamespace(
        twifork_cookies_file=cookies, twifork_auth_info_1=None,
        twifork_auth_info_2=None, twifork_password=None,
        twifork_search_product="Latest",
    )
    posts, warning = asyncio.run(
        TwiforkFetcher(config, client_factory=FakeClient).fetch("Phone X", 100)
    )
    assert len(posts) == 100
    assert warning is None


def test_twifork_fetcher_gets_one_post_by_status_id(tmp_path):
    class FakeHTTP:
        closed = False

        async def aclose(self):
            self.closed = True

    class FakeClient:
        def __init__(self):
            self.http = FakeHTTP()

        def load_cookies(self, path):
            assert path == str(cookies)

        async def get_tweet_by_id(self, tweet_id):
            assert tweet_id == "123"
            return SimpleNamespace(
                id=tweet_id, text="Phone X camera is excellent",
                user=SimpleNamespace(screen_name="tester"),
                created_at_datetime=None, created_at="today",
            )

    cookies = tmp_path / "cookies.json"
    cookies.write_text("{}", encoding="utf-8")
    config = SimpleNamespace(twifork_cookies_file=cookies)
    client = FakeClient()
    post = asyncio.run(TwiforkFetcher(config, client_factory=lambda: client).fetch_tweet("123"))
    assert post["id"] == "123"
    assert post["url"] == "https://x.com/tester/status/123"
    assert client.http.closed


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
    assert validated.source == "twifork_x_search"
    assert validated.total_posts == 1
    assert validated.requested_posts == 100
    assert validated.predictions[0].url == "https://x.com/tester/status/1"
    assert validated.warnings
    assert any("Across 1 posts about Phone X" in insight for insight in validated.insights)
