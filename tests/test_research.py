"""Unit tests for AskNews primary + Google News RSS fallback research pipeline."""

import pytest

from metaculus_bot.research import (
    ResearchPipeline,
    build_search_query,
    filter_relevant_articles,
    format_rss_articles,
    parse_google_news_rss,
)

SAMPLE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Google News</title>
    <item>
      <title>Federal Reserve signals steady interest rates through Q1 - Reuters</title>
      <link>https://example.com/1</link>
      <pubDate>Tue, 22 Dec 2026 15:00:00 GMT</pubDate>
      <source url="https://reuters.com">Reuters</source>
    </item>
    <item>
      <title>Inflation eases slightly in November CPI release - AP News</title>
      <link>https://example.com/2</link>
      <pubDate>Mon, 21 Dec 2026 12:30:00 GMT</pubDate>
      <source url="https://apnews.com">AP News</source>
    </item>
    <item>
      <title>Local weather forecasters warn of winter storm closures - WXII</title>
      <link>https://example.com/3</link>
      <pubDate>Tue, 22 Dec 2026 11:00:00 GMT</pubDate>
      <source url="https://wxii12.com">WXII</source>
    </item>
  </channel>
</rss>
"""


def test_build_search_query_domain_questions():
    q = build_search_query("[PRACTICE] Will the Federal Reserve cut interest rates before June 2027?")
    assert q == "Federal Reserve cut interest rates"
    assert "PRACTICE" not in q
    assert "June" not in q
    assert "2027" not in q

    q_ai = build_search_query("Will OpenAI release GPT-5 before July 1, 2027?")
    assert "OpenAI" in q_ai
    assert "GPT-5" in q_ai
    assert "July" not in q_ai
    assert "2027" not in q_ai

    q_acronyms = build_search_query("Will the US unemployment rate exceed 5.0% in Q1 2027?")
    assert "US" in q_acronyms
    assert "unemployment" in q_acronyms
    assert "5.0" not in q_acronyms
    assert "Q1" not in q_acronyms

    q_possessive = build_search_query("Will Bitcoin's price reach $150,000 before December 31, 2027?")
    assert q_possessive == "Bitcoin price"

    q_sp = build_search_query("What will the S&P 500 closing value be on March 31, 2027?")
    assert "S&P" in q_sp


def test_build_search_query_strips_metaculus_meta_question():
    # Actual Spring 2027 practice question 47325
    q = build_search_query(
        '[PRACTICE] What will the average "new forecasters per day" be on this question before this question closes?'
    )
    assert q == ""


def test_build_search_query_deduplicates_and_caps_terms():
    q = build_search_query(
        "How many SpaceX Starship orbital launches will SpaceX complete from Texas before 2027?"
    )
    terms = q.split()
    assert len(terms) <= 6
    assert terms.count("SpaceX") == 1
    assert "Starship" in terms


def test_filter_relevant_articles_drops_unrelated_headlines():
    articles = parse_google_news_rss(SAMPLE_RSS, max_items=10)
    filtered = filter_relevant_articles("Federal Reserve cut interest rates", articles, max_items=5)
    assert len(filtered) == 1
    assert "Federal Reserve signals steady interest rates" in filtered[0]["title"]


def test_filter_relevant_articles_returns_empty_when_nothing_matches():
    articles = parse_google_news_rss(SAMPLE_RSS, max_items=10)
    filtered = filter_relevant_articles("SpaceX Starship orbital launch", articles, max_items=5)
    assert filtered == []


def test_filter_relevant_articles_handles_plurals_and_ranks_best_first():
    articles = [
        {"title": "Semiconductor tariffs spark debate in Washington - Politico", "source": "Politico", "pub_date": "", "link": ""},
        {"title": "Taiwan semiconductor exports surge amid tariff talks - Reuters", "source": "Reuters", "pub_date": "", "link": ""},
        {"title": "Celebrity chef opens downtown bistro - Eater", "source": "Eater", "pub_date": "", "link": ""},
    ]
    filtered = filter_relevant_articles("Taiwan semiconductor tariff", articles, max_items=5)
    assert len(filtered) == 2
    # Article matching all 3 terms (Taiwan + semiconductor + tariff) ranks first
    assert "Taiwan semiconductor exports" in filtered[0]["title"]
    assert all("Celebrity chef" not in a["title"] for a in filtered)


def test_parse_and_format_google_news_rss():
    articles = parse_google_news_rss(SAMPLE_RSS, max_items=5)
    assert len(articles) == 3
    assert articles[0]["source"] == "Reuters"
    formatted = format_rss_articles("Federal Reserve rates", articles)
    assert "1. Federal Reserve signals steady interest rates" in formatted
    assert "Reuters" in formatted

    empty_formatted = format_rss_articles("SpaceX Starship", [])
    assert "No relevant recent news articles found" in empty_formatted


@pytest.mark.asyncio
async def test_research_pipeline_uses_asknews_when_configured(monkeypatch):
    pipe = ResearchPipeline(asknews_client_id="cid", asknews_secret="sec")

    async def fake_asknews(self, q):
        return "AskNews summary: strong recent signal."

    monkeypatch.setattr(ResearchPipeline, "_fetch_asknews", fake_asknews)
    res = await pipe.fetch_research("Will AI benchmarks saturate?")
    assert "AskNews summary" in res


@pytest.mark.asyncio
async def test_research_pipeline_skips_rss_for_meta_question(monkeypatch):
    pipe = ResearchPipeline(enable_rss_fallback=True)
    called = False

    def should_not_call(self, query):
        nonlocal called
        called = True
        return "unexpected"

    monkeypatch.setattr(ResearchPipeline, "_fetch_google_news_rss", should_not_call)
    res = await pipe.fetch_research(
        '[PRACTICE] What will the average "new forecasters per day" be on this question before this question closes?'
    )
    assert not called
    assert "No relevant external news query could be extracted" in res


@pytest.mark.asyncio
async def test_research_pipeline_falls_back_to_rss_then_clean_notice(monkeypatch):
    pipe = ResearchPipeline(enable_rss_fallback=True)

    def fake_rss(self, query):
        raw = parse_google_news_rss(SAMPLE_RSS)
        rel = filter_relevant_articles(query, raw)
        return format_rss_articles(query, rel)

    monkeypatch.setattr(ResearchPipeline, "_fetch_google_news_rss", fake_rss)
    res = await pipe.fetch_research("Will the Federal Reserve cut rates?")
    assert "Federal Reserve signals steady interest rates" in res
    assert "Local weather forecasters" not in res

    def fail_rss(self, query):
        raise RuntimeError("network offline")

    monkeypatch.setattr(ResearchPipeline, "_fetch_google_news_rss", fail_rss)
    fallback = await pipe.fetch_research("Will the Federal Reserve cut rates?")
    assert "No external news articles were retrieved" in fallback
