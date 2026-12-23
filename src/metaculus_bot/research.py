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

# Boilerplate question-framing phrases stripped before tokenization.
_BOILERPLATE_PHRASES: tuple[str, ...] = (
    r"\bhow\s+many\b",
    r"\bhow\s+much\b",
    r"\bwill\s+there\s+be\b",
    r"\bwhat\s+will\s+(?:be\s+)?the\b",
    r"\bwhat\s+is\s+the\b",
    r"\b(?:on|for|in|of)\s+this\s+question\b",
    r"\bbefore\s+this\s+question\s+closes?\b",
    r"\bwhen\s+this\s+question\s+closes?\b",
    r"\bthis\s+question\b",
    r"\bnew\s+forecasters?\s+per\s+day\b",
    r"\bforecasters?\s+per\s+day\b",
    r"\bby\s+the\s+end\s+of\b",
    r"\bat\s+the\s+end\s+of\b",
    r"\baccording\s+to\b",
    r"\bresolves?\s+(?:to|as)\b",
    r"\bresolution\s+criteria\b",
    r"\b(?:open|close|closing|resolution)\s+date\b",
)
_BOILERPLATE_RE = re.compile("|".join(_BOILERPLATE_PHRASES), flags=re.IGNORECASE)

_STOPWORDS: frozenset[str] = frozenset({
    # Standard English function words
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can",
    "had", "her", "was", "one", "our", "out", "has", "his", "how", "its",
    "may", "now", "old", "see", "two", "way", "who", "did", "get", "let",
    "put", "say", "she", "too", "use", "per", "via", "nor", "yet", "off",
    "will", "what", "when", "where", "which", "would", "could", "should",
    "shall", "might", "must", "have", "been", "being", "does", "doing",
    "done", "were", "with", "from", "into", "onto", "upon", "over", "under",
    "after", "before", "between", "during", "through", "throughout", "until",
    "since", "while", "whether", "about", "above", "below", "across", "along",
    "among", "against", "around", "behind", "beyond", "despite", "except",
    "inside", "outside", "toward", "towards", "within", "without", "there",
    "their", "theirs", "them", "they", "these", "those", "this", "that",
    "than", "then", "here", "such", "same", "other", "another", "each",
    "every", "either", "neither", "both", "some", "many", "much", "more",
    "most", "less", "least", "few", "several", "only", "just", "also",
    "even", "still", "already", "ever", "never", "always", "often", "very",
    "well", "back", "down", "make", "made", "take", "took", "taken", "give",
    "given", "become", "becomes", "became", "come", "comes", "came", "used",
    "using", "occur", "occurs", "happen", "happens", "happened", "place",
    "based", "listed", "reported", "official", "following", "prior", "next",
    "last", "first", "second", "third", "new", "current", "recent", "future",
    "past", "high", "higher", "highest", "low", "lower", "lowest", "exceed",
    "exceeds", "reach", "reaches", "reached", "above", "below", "least",
    "roughly", "nearly", "almost", "approximately", "including", "excluding",
    "additional", "further", "total", "number", "count", "amount", "value",
    "level", "percent", "percentage", "average", "mean", "median", "share",
    "ratio", "change", "increase", "decrease", "greater", "fewer", "smaller",
    "larger", "bigger",
    # Metaculus & forecasting meta-terms
    "metaculus", "forecaster", "forecasters", "forecast", "forecasts",
    "forecasting", "prediction", "predictions", "question", "questions",
    "practice", "warmup", "warm-up", "tournament", "futureeval", "minibench",
    "community", "resolve", "resolves", "resolved", "resolution", "resolving",
    "close", "closes", "closed", "closing", "open", "opens", "opened",
    "opening", "criteria", "ambiguous", "ambiguously", "annulled",
    # Calendar & time noise
    "january", "february", "march", "april", "june", "july", "august",
    "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "day", "days", "week", "weeks", "month", "months", "year",
    "years", "quarter", "quarters", "q1", "q2", "q3", "q4", "date", "dates",
    "time", "today", "tomorrow", "yesterday", "daily", "weekly", "monthly",
    "yearly", "annual", "annually", "end", "start", "beginning",
})

_PURE_NUMBER_RE = re.compile(
    r"^(?:[$€£¥]?\d+(?:[.,]\d+)*[%kmbKMB]?|\d+(?:st|nd|rd|th))$",
    flags=re.IGNORECASE,
)

# Short 2-letter uppercase acronyms that carry strong domain signal.
_ALLOWED_TWO_LETTER_ACRONYMS: frozenset[str] = frozenset({
    "AI", "US", "UK", "EU", "UN", "G7", "G8", "F1", "ML", "EV", "FX",
    "BP", "GE", "GM", "HP", "LG", "VW", "BA", "AA", "UA",
})


def _is_numeric_noise(token: str) -> bool:
    return bool(_PURE_NUMBER_RE.match(token))


def _is_entity_token(token: str, index: int) -> bool:
    """Heuristic for proper nouns, acronyms, and alphanumeric identifiers."""
    if "&" in token or any(ch.isdigit() for ch in token):
        return True
    if token.isupper() and len(token) >= 2:
        return True
    # Capitalized word not at the very start of the cleaned text, or mixed-case like OpenAI / SpaceX
    if any(ch.isupper() for ch in token[1:]):
        return True
    if index > 0 and token[0].isupper():
        return True
    return False


def _normalize_match_token(token: str) -> str:
    """Normalize a word for lightweight relevance matching (handles simple plurals)."""
    t = token.lower().strip("-&'")
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("es") and not t.endswith(("ses", "xes", "zes")):
        return t[:-1]
    if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def build_search_query(question_text: str, max_terms: int = 6) -> str:
    """Distill a Metaculus question title into a focused news search query.

    Strips bracketed tags, Metaculus/question-framing boilerplate, stopwords,
    calendar/date words, and standalone numbers. Returns an empty string when
    no meaningful external-news domain keywords remain.
    """
    if not question_text or not question_text.strip():
        return ""

    # Remove bracketed tags like [PRACTICE] or [META]
    cleaned = re.sub(r"\[[^\]]*\]", " ", question_text)
    # Normalize possessives like "Bitcoin's" -> "Bitcoin"
    cleaned = re.sub(r"['’]s\b", "", cleaned)
    # Remove framing boilerplate phrases
    cleaned = _BOILERPLATE_RE.sub(" ", cleaned)
    # Keep letters, digits, internal hyphens, and '&' (for S&P, R&D, AT&T)
    cleaned = re.sub(r"[^A-Za-z0-9\s\-&]", " ", cleaned)
    # Clean standalone hyphens/ampersands
    cleaned = re.sub(r"(?<!\w)[-&]+|[-&]+(?!\w)", " ", cleaned)

    raw_tokens = cleaned.split()
    candidates: list[tuple[int, str, bool]] = []
    seen_lower: set[str] = set()

    for idx, tok in enumerate(raw_tokens):
        low = tok.lower()
        if low in seen_lower:
            continue
        if _is_numeric_noise(tok):
            continue
        if low in _STOPWORDS:
            continue
        if len(tok) < 2:
            continue
        if len(tok) == 2 and tok not in _ALLOWED_TWO_LETTER_ACRONYMS:
            continue
        seen_lower.add(low)
        candidates.append((idx, tok, _is_entity_token(tok, idx)))

    if not candidates:
        return ""

    if len(candidates) <= max_terms:
        chosen = candidates
    else:
        # Prioritize entities/acronyms/identifiers while preserving original token order
        entities = [c for c in candidates if c[2]]
        others = [c for c in candidates if not c[2]]
        selected = (entities + others)[:max_terms]
        chosen = sorted(selected, key=lambda c: c[0])

    return " ".join(tok for _, tok, _ in chosen).strip()


def _strip_rss_source_suffix(title: str, source: str = "") -> str:
    """Remove trailing ' - Source Name' from Google News RSS titles."""
    cleaned = title.strip()
    if source and cleaned.endswith(f" - {source}"):
        cleaned = cleaned[: -(len(source) + 3)].strip()
    elif " - " in cleaned:
        head, tail = cleaned.rsplit(" - ", 1)
        if len(tail) <= 40 and len(head) >= 15:
            cleaned = head.strip()
    return cleaned


def filter_relevant_articles(
    query: str,
    articles: list[dict[str, str]],
    max_items: int = 8,
) -> list[dict[str, str]]:
    """Filter out Google News RSS articles whose headlines do not match the query."""
    if not query.strip() or not articles:
        return []

    raw_query_terms = [t for t in query.split() if len(t) >= 2]
    query_terms: list[tuple[str, bool]] = []
    seen: set[str] = set()
    for idx, term in enumerate(raw_query_terms):
        norm = _normalize_match_token(term)
        if norm and norm not in seen:
            seen.add(norm)
            query_terms.append((norm, _is_entity_token(term, idx)))

    if not query_terms:
        return []

    min_matches = 1 if len(query_terms) <= 2 else 2

    scored: list[tuple[int, float, int, dict[str, str]]] = []
    for pos, art in enumerate(articles):
        headline = _strip_rss_source_suffix(art.get("title", ""), art.get("source", ""))
        headline_clean = re.sub(r"['’]s\b", "", headline)
        headline_clean = re.sub(r"[^A-Za-z0-9\s\-&]", " ", headline_clean)
        headline_tokens = {
            _normalize_match_token(t)
            for t in headline_clean.split()
            if len(t) >= 2
        }

        matched_count = 0
        score = 0.0
        for q_norm, is_entity in query_terms:
            if q_norm in headline_tokens or (
                len(q_norm) >= 5 and any(ht.startswith(q_norm) or q_norm.startswith(ht) for ht in headline_tokens if len(ht) >= 5)
            ):
                matched_count += 1
                score += 1.5 if is_entity else 1.0

        if matched_count >= min_matches:
            scored.append((matched_count, score, -pos, art))

    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return [item[3] for item in scored[:max_items]]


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
        return f"No relevant recent news articles found via Google News RSS for query: '{query}'."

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
            else:
                return (
                    "No relevant external news query could be extracted for this question "
                    "(meta/internal question). Rely on careful base-rate reasoning, "
                    "question background, and resolution criteria."
                )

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
        candidate_limit = max(self.max_rss_items * 2, 16)
        raw_articles = parse_google_news_rss(resp.text, max_items=candidate_limit)
        relevant_articles = filter_relevant_articles(
            query, raw_articles, max_items=self.max_rss_items
        )
        return format_rss_articles(query, relevant_articles)
