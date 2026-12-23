"""Unit tests for AskNews primary + Google News RSS fallback research pipeline."""

import pytest

from metaculus_bot.research import (
    ResearchPipeline,
    build_search_query,
    format_rss_articles,
    parse_google_news_rss,
)

SAMPLE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Google News</title>
    <item>
      <title>Federal Reserve signals steady interest rates through Q1</title>
      <link>https://example.com/1</link>
      <pubDate>Tue, 22 Dec 2026 15:00:00 GMT</pubDate>
      <source url="https://reuters.com">Reuters</source>
    </item>
    <item>
      <title>Inflation eases slightly in November CPI release</title>
      <link>https://example.com/2</link>
      <pubDate>Mon, 21 Dec 2026 12:30:00 GMT</pubDate>
      <source url="https://apnews.com">AP News</source>
    </item>
  </channel>
</rss>
"""


def test_build_search_query():
    q = build_search_query("[PRACTICE] Will the Federal Reserve cut interest rates before June 2027?")
    assert "Federal" in q
    assert "Reserve" in q
    assert "PRACTICE" not in q


def test_parse_and_format_google_news_rss():
    articles = parse_google_news_rss(SAMPLE_RSS, max_items=5)
    assert len(articles) == 2
    assert articles[0]["source"] == "Reuters"
    formatted = format_rss_articles("Federal Reserve rates", articles)
    assert "1. Federal Reserve signals steady interest rates" in formatted
    assert "Reuters" in formatted


@pytest.mark.asyncio
async def test_research_pipeline_uses_asknews_when_configured(monkeypatch):
    pipe = ResearchPipeline(asknews_client_id="cid", asknews_secret="sec")

    async def fake_asknews(self, q):
        return "AskNews summary: strong recent signal."

    monkeypatch.setattr(ResearchPipeline, "_fetch_asknews", fake_asknews)
    res = await pipe.fetch_research("Will AI benchmarks saturate?")
    assert "AskNews summary" in res


@pytest.mark.asyncio
async def test_research_pipeline_falls_back_to_rss_then_clean_notice(monkeypatch):
    pipe = ResearchPipeline(enable_rss_fallback=True)

    def fake_rss(self, query):
        return format_rss_articles(query, parse_google_news_rss(SAMPLE_RSS))

    monkeypatch.setattr(ResearchPipeline, "_fetch_google_news_rss", fake_rss)
    res = await pipe.fetch_research("Will the Federal Reserve cut rates?")
    assert "Federal Reserve signals steady interest rates" in res

    def fail_rss(self, query):
        raise RuntimeError("network offline")

    monkeypatch.setattr(ResearchPipeline, "_fetch_google_news_rss", fail_rss)
    fallback = await pipe.fetch_research("Will the Federal Reserve cut rates?")
    assert "No external news articles were retrieved" in fallback
