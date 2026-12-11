import logging
import re
from contextlib import aclosing
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import Settings, settings

logger = logging.getLogger(__name__)


class TwitterFetchError(RuntimeError):
    """A safe-to-display X search failure; never include credentials in its message."""


class TwitterCredentialsMissing(TwitterFetchError):
    pass


def build_search_query(topic: str, keywords: list[str] | None = None) -> str:
    """Build a phrase-focused X query with optional OR keywords as an AND clause."""
    quote = lambda value: '"' + value.replace('"', "").strip() + '"'
    target = quote(topic)
    terms = [quote(value) for value in (keywords or []) if value.strip()]
    query = f"{target} ({' OR '.join(terms)})" if terms else target
    return f"{query} lang:en"


def is_context_relevant(text: str, topic: str, keywords: list[str] | None = None) -> bool:
    """Keep posts that mention the target (or a supplied target alias/context phrase)."""
    tokens = set(re.findall(r"[\w$]+", text.casefold()))

    def matches(term: str) -> bool:
        expected = re.findall(r"[\w$]+", term.casefold())
        return bool(expected) and set(expected).issubset(tokens)

    return matches(topic) or any(matches(term) for term in (keywords or []))


class TwscrapeFetcher:
    """Search X with twscrape, importing an authorized cookie export when available."""

    account_name = "context-sentiment-local"

    def __init__(self, config: Settings = settings, api_factory: Callable | None = None):
        self.config = config
        self.api_factory = api_factory

    @property
    def configured(self) -> bool:
        return self.config.twscrape_cookies_file.exists() or self.config.twscrape_db_path.exists()

    def _api(self):
        if self.api_factory:
            return self.api_factory()
        try:
            from twscrape import API
        except ImportError as exc:
            raise TwitterFetchError("twscrape is not installed. Run the project setup script.") from exc

        db_path: Path = self.config.twscrape_db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return API(str(db_path), raise_when_no_account=True, wait_timeout=30, wait_interval=1)

    async def _ensure_session(self, api) -> None:
        cookie_path: Path = self.config.twscrape_cookies_file
        if cookie_path.exists():
            cookie_export = cookie_path.read_text(encoding="utf-8")
            try:
                await api.pool.add_account_cookies(self.account_name, cookie_export)
            except (ValueError, TypeError) as exc:
                raise TwitterCredentialsMissing(
                    "The X cookies file must contain valid cookies, including auth_token and ct0."
                ) from exc
            return

        accounts = await api.pool.accounts_info()
        if not any(account["active"] and account["logged_in"] for account in accounts):
            raise TwitterCredentialsMissing(
                "No X session is configured. Set TWSCRAPE_COOKIES_FILE to an authorized "
                "cookie export or add an account to the configured twscrape database."
            )

    async def fetch(
        self, topic: str, limit: int = 100, keywords: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        limit = min(max(int(limit), 1), 100)
        api = self._api()
        posts: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        irrelevant = 0

        try:
            await self._ensure_session(api)

            query = build_search_query(topic, keywords)
            search = api.search(
                query,
                limit=limit * 5,
                kv={"product": self.config.twscrape_search_product},
            )
            async with aclosing(search) as tweets:
                async for tweet in tweets:
                    post = self._serialize(tweet)
                    if not post or post["id"] in seen_ids:
                        continue
                    seen_ids.add(post["id"])
                    if not is_context_relevant(post["text"], topic, keywords):
                        irrelevant += 1
                        continue
                    posts.append(post)
                    if len(posts) >= limit:
                        break

            if not posts:
                raise TwitterFetchError(
                    "X returned no posts that matched the topic context. Try a broader topic or add a relevant keyword."
                )
            warning = f"X returned {len(posts)} of {limit} requested posts." if len(posts) < limit else None
            if irrelevant:
                relevance_note = f"Filtered out {irrelevant} posts that did not mention the target or a keyword."
                warning = f"{warning} {relevance_note}" if warning else relevance_note
            return posts, warning
        except TwitterFetchError:
            raise
        except Exception as exc:
            raise TwitterFetchError(
                f"twscrape could not complete the X search ({type(exc).__name__}). "
                "Check that the saved X session is current and try again."
            ) from exc

    async def fetch_tweet(self, tweet_id: str | int) -> dict[str, Any]:
        """Fetch one X post by its numeric ID using the configured Twscrape session."""
        api = self._api()
        try:
            await self._ensure_session(api)
            tweet = await api.tweet_details(int(tweet_id))
            post = self._serialize(tweet) if tweet is not None else None
            if post is None:
                raise TwitterFetchError("X did not return a post for that URL.")
            return post
        except TwitterFetchError:
            raise
        except Exception as exc:
            raise TwitterFetchError(
                f"twscrape could not fetch the X post ({type(exc).__name__}). "
                "Check that the URL is public and the saved X session is current."
            ) from exc

    @staticmethod
    def _serialize(tweet: Any) -> dict[str, Any] | None:
        text = str(getattr(tweet, "rawContent", "") or getattr(tweet, "text", "") or "").strip()
        tweet_id = str(getattr(tweet, "id", "") or "")
        if not text or not tweet_id:
            return None
        author = getattr(tweet, "user", None)
        screen_name = str(
            getattr(author, "username", "") or getattr(author, "screen_name", "") or ""
        ) if author else ""
        created = getattr(tweet, "date", None) or getattr(tweet, "created_at_datetime", None)
        if isinstance(created, datetime):
            created_at = created.isoformat()
        else:
            created_at = str(created or getattr(tweet, "created_at", "") or "")
        return {
            "id": tweet_id,
            "text": text,
            "author": screen_name or None,
            "created_at": created_at or None,
            "url": f"https://x.com/{screen_name}/status/{tweet_id}" if screen_name else None,
        }
