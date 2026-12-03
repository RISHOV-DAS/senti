import logging
import re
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
    # The training subset is English; keep live examples in the same language.
    return f"{query} lang:en"


def is_context_relevant(text: str, topic: str, keywords: list[str] | None = None) -> bool:
    """Keep posts that mention the target (or a supplied target alias/context phrase)."""
    tokens = set(re.findall(r"[\w$]+", text.casefold()))

    def matches(term: str) -> bool:
        expected = re.findall(r"[\w$]+", term.casefold())
        return bool(expected) and set(expected).issubset(tokens)

    return matches(topic) or any(matches(term) for term in (keywords or []))


class TwiforkFetcher:
    """Search public X posts through twifork's async twikit-compatible client."""

    def __init__(self, config: Settings = settings, client_factory: Callable | None = None):
        self.config = config
        self.client_factory = client_factory

    @property
    def configured(self) -> bool:
        return self.config.twifork_cookies_file.exists()

    def _client(self):
        if self.client_factory:
            return self.client_factory()
        try:
            from twikit import Client
        except ImportError as exc:  # pragma: no cover - covered by installation metadata
            raise TwitterFetchError("Twifork is not installed. Run the project setup script.") from exc
        return Client(language="en-US")

    async def _authenticate(self, client: Any) -> None:
        """Load the browser-exported X session required by Twifork."""
        cookie_path: Path = self.config.twifork_cookies_file
        if cookie_path.exists():
            client.load_cookies(str(cookie_path))
            return
        raise TwitterCredentialsMissing(
            "Configure an X session by exporting browser cookies and providing them at "
            "TWIFORK_COOKIES_FILE."
        )

    async def _close(self, client: Any) -> None:
        http = getattr(client, "http", None)
        close = getattr(http, "aclose", None)
        if close:
            try:
                await close()
            except (OSError, RuntimeError) as exc:
                logger.debug("Twifork client cleanup failed: %s", exc)

    async def fetch(
        self, topic: str, limit: int = 100, keywords: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        limit = min(max(int(limit), 1), 100)
        client = self._client()
        warning = None
        posts: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        irrelevant = 0

        try:
            await self._authenticate(client)

            page = await client.search_tweet(
                build_search_query(topic, keywords), self.config.twifork_search_product,
                count=min(20, limit),
            )
            while page and len(posts) < limit:
                for tweet in page:
                    post = self._serialize(tweet)
                    if post and post["id"] not in seen_ids:
                        seen_ids.add(post["id"])
                        if not is_context_relevant(post["text"], topic, keywords):
                            irrelevant += 1
                            continue
                        posts.append(post)
                        if len(posts) >= limit:
                            break
                if len(posts) >= limit or not getattr(page, "next_cursor", None):
                    break
                try:
                    page = await page.next()
                except Exception as exc:
                    if not posts:
                        raise TwitterFetchError(
                            f"Twifork search failed ({type(exc).__name__}). Check the session and try again."
                        ) from exc
                    warning = ("X stopped pagination before the requested count; "
                               "the results below contain the posts fetched so far.")
                    break
            if not posts:
                raise TwitterFetchError(
                    "X returned no posts that matched the topic context. Try a broader topic or add a relevant keyword."
                )
            if len(posts) < limit and not warning:
                warning = f"X returned {len(posts)} of {limit} requested posts."
            if irrelevant:
                relevance_note = f"Filtered out {irrelevant} posts that did not mention the target or a keyword."
                warning = f"{warning} {relevance_note}" if warning else relevance_note
            return posts, warning
        except TwitterFetchError:
            raise
        except Exception as exc:
            raise TwitterFetchError(
                f"Twifork could not complete the search ({type(exc).__name__}). "
                "The X session may have expired or search may be temporarily restricted."
            ) from exc
        finally:
            await self._close(client)

    async def fetch_tweet(self, tweet_id: str) -> dict[str, Any]:
        """Fetch one X post by its status ID through the configured Twifork session."""
        client = self._client()
        try:
            await self._authenticate(client)
            tweet = await client.get_tweet_by_id(tweet_id)
            post = self._serialize(tweet)
            if not post:
                raise TwitterFetchError("X returned an empty post for that URL.")
            return post
        except TwitterFetchError:
            raise
        except Exception as exc:
            raise TwitterFetchError(
                f"Twifork could not fetch that post ({type(exc).__name__}). "
                "The post may be unavailable, or the X session may have expired."
            ) from exc
        finally:
            await self._close(client)

    @staticmethod
    def _serialize(tweet: Any) -> dict[str, Any] | None:
        text = str(getattr(tweet, "text", "") or "").strip()
        tweet_id = str(getattr(tweet, "id", "") or "")
        if not text or not tweet_id:
            return None
        author = getattr(tweet, "user", None)
        screen_name = str(getattr(author, "screen_name", "") or "") if author else ""
        created = getattr(tweet, "created_at_datetime", None)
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
