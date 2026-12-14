"""Real-time commodity news & sentiment aggregator (Google News RSS, Yahoo Finance RSS, optional NewsAPI)."""

from __future__ import annotations

import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import requests

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 900  # 15-minute per-underlying cache

GOOGLE_NEWS_QUERIES: Dict[str, str] = {
    "GOLDM": '("gold price" OR "COMEX gold" OR "MCX gold" OR "spot gold") when:1d',
    "SILVERM": '("silver price" OR "COMEX silver" OR "MCX silver" OR "spot silver") when:1d',
    "CRUDEOILM": '("crude oil" OR WTI OR Brent OR OPEC) price when:1d',
    "NATGASMINI": '("natural gas" OR "Henry Hub" OR "EIA storage") price when:1d',
}

NOISE_KEYWORDS: Tuple[str, ...] = (
    "gold miners", "mining", "retirees", "dividend", "stock pick", "etf inflows",
)

YAHOO_SYMBOLS = "GC=F,SI=F,CL=F,NG=F"
YAHOO_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "GOLDM": ("gold", "bullion", "xau"),
    "SILVERM": ("silver", "xag"),
    "CRUDEOILM": ("crude", "oil", "wti", "brent", "opec"),
    "NATGASMINI": ("natural gas", "natgas", "lng", "henry hub"),
}

BULLISH_WORDS: Dict[str, float] = {
    "surge": 1.4, "surges": 1.4, "rally": 1.3, "rallies": 1.3, "jump": 1.2, "jumps": 1.2,
    "soar": 1.5, "soars": 1.5, "rise": 1.0, "rises": 1.0, "gain": 1.0, "gains": 1.0,
    "rebound": 1.1, "rebounds": 1.1, "higher": 0.9, "climbs": 1.1, "climb": 1.1,
    "bullish": 1.4, "supply risk": 1.3, "supply concern": 1.3, "supply concerns": 1.3,
    "attack": 1.1, "attacks": 1.1, "conflict": 1.1, "sanctions": 1.0, "cut": 0.8,
    "cuts": 0.8, "drawdown": 1.2, "draw": 1.0, "cold": 0.9, "freeze": 1.1, "safe-haven": 1.2,
    "rate cut": 1.3, "weak dollar": 1.2, "dollar falls": 1.2, "tightening supply": 1.3,
    "breakout": 1.2, "record high": 1.3,
}

BEARISH_WORDS: Dict[str, float] = {
    "fall": 1.0, "falls": 1.0, "drop": 1.1, "drops": 1.1, "plunge": 1.5, "plunges": 1.5,
    "slump": 1.3, "slumps": 1.3, "slide": 1.1, "slides": 1.1, "sink": 1.3, "sinks": 1.3,
    "decline": 1.0, "declines": 1.0, "lower": 0.9, "tumble": 1.4, "tumbles": 1.4,
    "bearish": 1.4, "glut": 1.4, "oversupply": 1.4, "surplus": 1.2, "build": 0.9,
    "inventory build": 1.3, "ceasefire": 1.2, "peace": 0.9, "warm": 0.9, "mild weather": 1.2,
    "strong dollar": 1.2, "dollar rises": 1.2, "rate hike": 1.3, "hawkish": 1.2,
    "demand fears": 1.2, "demand concern": 1.2, "recession": 1.1, "selloff": 1.4, "sell-off": 1.4,
}


@dataclass(frozen=True)
class NewsSentiment:
    """Aggregated news sentiment for an MCX commodity underlying."""

    underlying: str
    bias: str  # "BULLISH", "BEARISH", or "NEUTRAL"
    score: float  # [-1.0, +1.0]
    headline_count: int
    top_headline: str
    headlines: List[str]


class NewsSentimentFetcher:
    """Fetches and scores live commodity headlines with in-memory TTL caching."""

    def __init__(self, ttl_seconds: int = CACHE_TTL_SECONDS) -> None:
        self.ttl_seconds = ttl_seconds
        self._cache: Dict[str, Tuple[float, NewsSentiment]] = {}

    def _fetch_google_rss(self, underlying: str) -> List[str]:
        query = GOOGLE_NEWS_QUERIES.get(underlying)
        if not query:
            return []
        try:
            resp = requests.get(
                "https://news.google.com/rss/search",
                params={"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
            )
            if resp.status_code != 200:
                return []
            root = ET.fromstring(resp.text)
            titles = []
            for item in root.findall(".//item")[:8]:
                title = (item.findtext("title") or "").strip()
                if title:
                    titles.append(title)
            return titles
        except Exception as exc:
            logger.debug("Google News RSS fetch failed for %s: %s", underlying, exc)
            return []

    def _fetch_yahoo_rss(self, underlying: str) -> List[str]:
        keywords = YAHOO_KEYWORDS.get(underlying, ())
        try:
            resp = requests.get(
                "https://feeds.finance.yahoo.com/rss/2.0/headline",
                params={"s": YAHOO_SYMBOLS, "region": "US", "lang": "en-US"},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
            )
            if resp.status_code != 200:
                return []
            root = ET.fromstring(resp.text)
            titles = []
            for item in root.findall(".//item"):
                title = (item.findtext("title") or "").strip()
                low = title.lower()
                if title and any(k in low for k in keywords):
                    titles.append(title)
            return titles[:5]
        except Exception as exc:
            logger.debug("Yahoo Finance RSS fetch failed for %s: %s", underlying, exc)
            return []

    def _fetch_newsapi(self, underlying: str) -> List[str]:
        api_key = os.getenv("NEWS_API_KEY", "").strip()
        if not api_key:
            return []
        query = GOOGLE_NEWS_QUERIES.get(underlying, underlying).replace(" when:1d", "")
        try:
            resp = requests.get(
                "https://newsapi.org/v2/everything",
                params={
                    "q": query,
                    "language": "en",
                    "sortBy": "publishedAt",
                    "pageSize": 5,
                    "apiKey": api_key,
                },
                timeout=10,
            )
            if resp.status_code != 200:
                return []
            articles = resp.json().get("articles") or []
            return [a["title"].strip() for a in articles if a.get("title")]
        except Exception as exc:
            logger.debug("NewsAPI fetch failed for %s: %s", underlying, exc)
            return []

    def _score_headlines(self, headlines: List[str]) -> Tuple[str, float]:
        if not headlines:
            return "NEUTRAL", 0.0

        total_score = 0.0
        matched_items = 0
        for h in headlines:
            low = h.lower()
            pos = sum(w for term, w in BULLISH_WORDS.items() if re.search(rf"\b{re.escape(term)}\b", low))
            neg = sum(w for term, w in BEARISH_WORDS.items() if re.search(rf"\b{re.escape(term)}\b", low))
            item_net = pos - neg
            if item_net != 0:
                matched_items += 1
                total_score += max(-2.0, min(2.0, item_net))

        if matched_items == 0:
            return "NEUTRAL", 0.0

        norm = max(-1.0, min(1.0, total_score / (len(headlines) * 1.1)))
        if norm >= 0.15:
            return "BULLISH", norm
        if norm <= -0.15:
            return "BEARISH", norm
        return "NEUTRAL", norm

    def get_sentiment(self, underlying: str, force_refresh: bool = False) -> NewsSentiment:
        """Return cached or fresh commodity news sentiment for `underlying`."""
        now = time.monotonic()
        cached = self._cache.get(underlying)
        if not force_refresh and cached and (now - cached[0]) < self.ttl_seconds:
            return cached[1]

        seen = set()
        combined: List[str] = []
        for title in (
            self._fetch_newsapi(underlying)
            + self._fetch_google_rss(underlying)
            + self._fetch_yahoo_rss(underlying)
        ):
            clean = re.sub(r"\s+", " ", title).strip()
            key = clean.lower()
            if any(noise in key for noise in NOISE_KEYWORDS):
                continue
            if clean and key not in seen:
                seen.add(key)
                combined.append(clean)

        top_list = combined[:6]
        bias, score = self._score_headlines(top_list)
        result = NewsSentiment(
            underlying=underlying,
            bias=bias,
            score=score,
            headline_count=len(top_list),
            top_headline=top_list[0] if top_list else "No fresh headlines available",
            headlines=top_list,
        )
        self._cache[underlying] = (now, result)
        return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    fetcher = NewsSentimentFetcher()
    for und in ("GOLDM", "SILVERM", "CRUDEOILM", "NATGASMINI"):
        s = fetcher.get_sentiment(und)
        print(f"{und:10s} -> {s.bias:8s} ({s.score:+.2f}) | {s.top_headline}")
