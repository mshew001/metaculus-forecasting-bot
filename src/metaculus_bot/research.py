"""News and web research pipeline with AskNews primary and Google News RSS fallback."""

from __future__ import annotations

import asyncio
import logging
import re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import requests

logger = logging.getLogger(__name__)

GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search"
_STOPWORDS = {
    "will", "what", "when", "where", "which", "would", "could", "should",
    "before", "after", "between", "during", "there", "their", "about",
    "more", "than", "less", "least", "most", "into", "from", "with",
    "that", "this", "have", "been", "does", "date", "number", "total",
    "percent", "percentage", "average", "practice",
}


def build_search_query(question_text: str, max_terms: int = 10) -> str:
    """Distill a Metaculus question title into a concise news search query."""
    cleaned = re.sub(r"\[[^\]]*\]", " ", question_text)
    cleaned = re.sub(r"[^A-Za-z0-9\s\-]", " ", cleaned)
    tokens = [t for t in cleaned.split() if len(t) > 2]
    filtered = [t for t in tokens if t.lower() not in _STOPWORDS]
    chosen = filtered[:max_terms] if filtered else tokens[:max_terms]
    return " ".join(chosen).strip()


def parse_google_news_rss(xml_text: str, max_items: int = 8) -> list[dict[str, str]]:
    """Parse Google News RSS XML into structured article dicts."""
    if not xml_text.strip():
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.warning("Failed to parse Google News RSS XML: %s", exc)
        return []

    articles: list[dict[str, str]] = []
    for item in root.findall(".//item")[:max_items]:
        title = (item.findtext("title") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source = (source_el.text or "").strip() if source_el is not None and source_el.text else ""
        link = (item.findtext("link") or "").strip()
        if title:
            articles.append(
                {
                    "title": title,
                    "pub_date": pub_date,
                    "source": source,
                    "link": link,
                }
            )
    return articles


def format_rss_articles(query: str, articles: list[dict[str, str]]) -> str:
    """Format parsed RSS articles into a clean research block for forecaster prompts."""
    if not articles:
        return f"No recent news articles found via Google News RSS for query: '{query}'."

    lines = [f"Recent news headlines (Google News RSS, query: '{query}'):"]
    for idx, art in enumerate(articles, start=1):
        meta_parts = [p for p in (art.get("source"), art.get("pub_date")) if p]
        meta = f" ({' | '.join(meta_parts)})" if meta_parts else ""
        lines.append(f"{idx}. {art['title']}{meta}")
    return "\n".join(lines)


@dataclass
class ResearchPipeline:
    """Fetches timely news via AskNews (primary) or Google News RSS (fallback)."""

    asknews_client_id: str | None = None
    asknews_secret: str | None = None
    enable_rss_fallback: bool = True
    rss_timeout_seconds: int = 12
    max_rss_items: int = 8

    @property
    def has_asknews(self) -> bool:
        return bool(self.asknews_client_id and self.asknews_secret)

    async def fetch_research(self, question_text: str) -> str:
        """Fetch research context with graceful degradation."""
        if self.has_asknews:
            try:
                news = await self._fetch_asknews(question_text)
                if news and news.strip():
                    return news.strip()
            except Exception as exc:
                logger.warning("AskNews lookup failed, falling back: %s", exc)

        if self.enable_rss_fallback:
            query = build_search_query(question_text)
            if query:
                try:
                    rss_text = await asyncio.to_thread(self._fetch_google_news_rss, query)
                    if rss_text:
                        return rss_text
                except Exception as exc:
                    logger.warning("Google News RSS fallback failed: %s", exc)

        return (
            "No external news articles were retrieved for this question. "
            "Rely on careful base-rate reasoning, question background, and resolution criteria."
        )

    async def _fetch_asknews(self, question_text: str) -> str:
        from forecasting_tools import AskNewsSearcher

        searcher = AskNewsSearcher(
            client_id=self.asknews_client_id,
            client_secret=self.asknews_secret,
        )
        return await searcher.get_formatted_news_async(question_text)

    def _fetch_google_news_rss(self, query: str) -> str:
        params = urllib.parse.urlencode(
            {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
        )
        url = f"{GOOGLE_NEWS_RSS_URL}?{params}"
        resp = requests.get(
            url,
            timeout=self.rss_timeout_seconds,
            headers={"User-Agent": "metaculus-bot/0.1 (autonomous forecaster)"},
        )
        resp.raise_for_status()
        articles = parse_google_news_rss(resp.text, max_items=self.max_rss_items)
        return format_rss_articles(query, articles)
