"""Budgeted web retrieval: DuckDuckGo search, page extraction, and YouTube verification."""
import asyncio
import logging
from collections.abc import Sequence
from itertools import zip_longest
from typing import Any, Protocol
from urllib.parse import urlsplit
import httpx
import trafilatura
from ddgs import DDGS

# local improts
from schemas import SourceDoc

logger = logging.getLogger("agents_app")
YOUTUBE_HOSTS = frozenset({"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"})
OEMBED_ENDPOINT = "https://www.youtube.com/oembed"
USER_AGENT = "Mozilla/5.0 (compatible; agents-app/0.2; research-bot)"
MAX_HTML_CHARS = 2_000_000
FETCH_CONCURRENCY = 4


def is_youtube_url(url: str) -> bool:
    """Return whether a URL points at a recognized YouTube host."""
    return (urlsplit(url).hostname or "").lower() in YOUTUBE_HOSTS


def canonical_url(url: str) -> str:
    """Normalize a URL for de-duplication (lowercase host, no fragment or trailing slash)."""
    parts = urlsplit(url)
    return f"{parts.netloc.lower()}{parts.path.rstrip('/')}?{parts.query}"


class Retriever(Protocol):
    """Contract for pluggable retrieval backends."""

    async def gather(self, queries: Sequence[str], *, limit: int, chars_per_source: int, chars_budget: int, exclude: set[str]) -> list[SourceDoc]:
        """Search, fetch, and truncate sources within a hard content budget."""
        ...


class WebRetriever:
    """DuckDuckGo-backed retriever enforcing per-source and per-round character budgets."""

    def __init__(self, timeout: float = 10.0, locale: str = "en-US") -> None:
        """Configure request timeout and the DuckDuckGo region derived from the locale."""
        lang, _, country = locale.partition("-")
        self.timeout = timeout
        self.region = f"{country.lower()}-{lang.lower()}" if country else "wt-wt"

    def _search_sync(self, query: str, limit: int) -> list[dict[str, Any]]:
        """Blocking DuckDuckGo text search (executed in a worker thread)."""
        return DDGS().text(query, region=self.region, max_results=limit)

    async def _search(self, query: str, limit: int) -> list[dict[str, Any]]:
        """Run one search, degrading to no hits when the backend errors or rate-limits."""
        try:
            return await asyncio.to_thread(self._search_sync, query, limit)
        except Exception as exc:  # noqa: BLE001
            logger.warning("search failed for %r: %r", query, exc)
            return []

    async def _read(self, client: httpx.AsyncClient, hit: dict[str, Any]) -> SourceDoc:
        """Fetch one hit; fall back to the search snippet when extraction fails."""
        url, snippet = hit["href"], hit.get("body") or ""
        text, verified = "", False
        try:
            if is_youtube_url(url):
                resp = await client.get(OEMBED_ENDPOINT, params={"url": url, "format": "json"})
                verified = resp.status_code == 200
                text = f"{snippet} (YouTube video by {resp.json().get('author_name', 'unknown channel')})" if verified else ""
            else:
                resp = await client.get(url)
                if resp.status_code == 200 and "html" in resp.headers.get("content-type", ""):
                    text = await asyncio.to_thread(trafilatura.extract, resp.text[:MAX_HTML_CHARS], include_comments=False, include_tables=False) or ""
                    verified = bool(text)
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("fetch failed for %s: %r", url, exc)
        return SourceDoc(title=hit.get("title") or url, url=url, content=text or snippet, verified=verified)

    async def gather(self, queries: Sequence[str], *, limit: int, chars_per_source: int, chars_budget: int, exclude: set[str]) -> list[SourceDoc]:
        """Search all queries, interleave results, fetch the top hits, and enforce budgets.

        Args:
            queries: Search queries issued concurrently.
            limit: Maximum number of sources to fetch.
            chars_per_source: Character cap applied to each source.
            chars_budget: Total character budget across all returned sources.
            exclude: Canonical URLs already used; updated in place with new ones.

        Returns:
            Non-empty SourceDoc records whose combined content fits the budget.
        """
        groups = await asyncio.gather(*(self._search(q, limit + 2) for q in queries))
        seen, hits = set(exclude), []
        for hit in (h for row in zip_longest(*groups) for h in row if h and h.get("href")):
            if (key := canonical_url(hit["href"])) not in seen:
                seen.add(key)
                hits.append(hit)
        gate = asyncio.Semaphore(FETCH_CONCURRENCY)

        async def _bounded(client: httpx.AsyncClient, hit: dict[str, Any]) -> SourceDoc:
            async with gate:
                return await self._read(client, hit)

        async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True, headers={"User-Agent": USER_AGENT}) as client:
            docs = await asyncio.gather(*(_bounded(client, h) for h in hits[:limit]))
        remaining, kept = chars_budget, []
        for doc in docs:
            if remaining <= 0:
                break
            doc.content = doc.content.strip()[: min(chars_per_source, remaining)]
            if doc.content:
                remaining -= len(doc.content)
                kept.append(doc)
        exclude.update(canonical_url(d.url) for d in kept)
        return kept