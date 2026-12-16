"""Real-time Gold & Silver commodity news + breaking macro alert detector."""

from __future__ import annotations

import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Dict, List, Optional, Tuple

import requests

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 300  # 5-minute refresh for fast breaking-news detection
URGENT_MAX_AGE_SECONDS = 5400  # 90 minutes freshness window for urgent pre-alerts

GOOGLE_NEWS_QUERIES: Dict[str, str] = {
    "GOLDM": '("gold price" OR "COMEX gold" OR "MCX gold" OR "spot gold" OR "Fed rate" gold) when:1d',
    "SILVERM": '("silver price" OR "COMEX silver" OR "MCX silver" OR "spot silver") when:1d',
    "NIFTY": '("Nifty 50" OR "Sensex" OR "Gift Nifty" OR "RBI" OR "FII") market when:1d',
}

YAHOO_SYMBOLS = "GC=F,SI=F,DX-Y.NYB,^NSEI,^GSPC,^IXIC"
YAHOO_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "GOLDM": ("gold", "bullion", "xau", "fed", "fomc", "inflation", "dollar"),
    "SILVERM": ("silver", "xag", "bullion", "industrial metal"),
    "NIFTY": ("nifty", "india", "sensex", "rbi", "s&p 500", "nasdaq", "wall street", "fed"),
}

NOISE_KEYWORDS: Tuple[str, ...] = (
    "gold miners", "mining", "retirees", "dividend", "stock pick", "etf inflows",
    "jewelry", "wedding", "necklace", "coin collector",
)

BULLISH_WORDS: Dict[str, float] = {
    "surge": 1.4, "surges": 1.4, "rally": 1.3, "rallies": 1.3, "jump": 1.2, "jumps": 1.2,
    "soar": 1.5, "soars": 1.5, "rise": 1.0, "rises": 1.0, "gain": 1.0, "gains": 1.0,
    "rebound": 1.1, "rebounds": 1.1, "higher": 0.9, "climbs": 1.1, "climb": 1.1,
    "bullish": 1.4, "safe-haven": 1.3, "safe haven": 1.3, "rate cut": 1.4, "dovish": 1.3,
    "weak dollar": 1.2, "dollar falls": 1.2, "dollar drops": 1.2, "inflation cools": 1.0,
    "war": 1.2, "conflict": 1.1, "attack": 1.1, "attacks": 1.1, "sanctions": 1.0,
    "tariff": 1.0, "tariffs": 1.0, "breakout": 1.2, "record high": 1.4, "all-time high": 1.4,
    "central bank buying": 1.3, "squeeze": 1.3,
}

BEARISH_WORDS: Dict[str, float] = {
    "fall": 1.0, "falls": 1.0, "drop": 1.1, "drops": 1.1, "plunge": 1.5, "plunges": 1.5,
    "slump": 1.3, "slumps": 1.3, "slide": 1.1, "slides": 1.1, "sink": 1.3, "sinks": 1.3,
    "decline": 1.0, "declines": 1.0, "lower": 0.9, "tumble": 1.4, "tumbles": 1.4,
    "bearish": 1.4, "crash": 1.5, "crashes": 1.5, "selloff": 1.4, "sell-off": 1.4,
    "strong dollar": 1.2, "dollar rises": 1.2, "dollar surges": 1.3, "rate hike": 1.4,
    "hawkish": 1.3, "higher yields": 1.1, "yields surge": 1.2, "ceasefire": 1.2,
    "margin hike": 1.3, "profit booking": 1.1, "profit-taking": 1.1,
}

HIGH_IMPACT_TRIGGERS: Tuple[str, ...] = (
    "fed ", "fomc", "powell", "cpi", "inflation", "rate cut", "rate hike", "payrolls", "nfp",
    "tariff", "tariffs", "war ", "missile", "airstrike", "ceasefire", "sanctions",
    "surge", "plunge", "crash", "record high", "all-time high", "margin hike", "squeeze",
    "rbi", "repo rate", "budget", "sebi", "fii", "import duty", "flash crash", "circuit",
)


@dataclass(frozen=True)
class NewsItem:
    """Single headline with publication timestamp."""

    title: str
    published_ts: Optional[float] = None


@dataclass(frozen=True)
class NewsSentiment:
    """Aggregated news sentiment & breaking-news alert info for GOLDM / SILVERM."""

    underlying: str
    bias: str  # "BULLISH", "BEARISH", or "NEUTRAL"
    score: float  # [-1.0, +1.0]
    headline_count: int
    top_headline: str
    headlines: List[str]
    is_confirmed_news: bool
    urgent_headline: Optional[str] = None


def _parse_pub_ts(pub_raw: str) -> Optional[float]:
    if not pub_raw:
        return None
    try:
        dt = parsedate_to_datetime(pub_raw.strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


class NewsSentimentFetcher:
    """Fetches and scores live Gold & Silver headlines with TTL caching."""

    def __init__(self, ttl_seconds: int = CACHE_TTL_SECONDS) -> None:
        self.ttl_seconds = ttl_seconds
        self._cache: Dict[str, Tuple[float, NewsSentiment]] = {}

    def _fetch_google_rss(self, underlying: str) -> List[NewsItem]:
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
            items: List[NewsItem] = []
            for item in root.findall(".//item")[:10]:
                title = (item.findtext("title") or "").strip()
                pub_ts = _parse_pub_ts(item.findtext("pubDate") or "")
                if title:
                    items.append(NewsItem(title=title, published_ts=pub_ts))
            return items
        except Exception as exc:
            logger.debug("Google News RSS fetch failed for %s: %s", underlying, exc)
            return []

    def _fetch_yahoo_rss(self, underlying: str) -> List[NewsItem]:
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
            items: List[NewsItem] = []
            for item in root.findall(".//item"):
                title = (item.findtext("title") or "").strip()
                low = title.lower()
                if title and any(k in low for k in keywords):
                    pub_ts = _parse_pub_ts(item.findtext("pubDate") or "")
                    items.append(NewsItem(title=title, published_ts=pub_ts))
            return items[:6]
        except Exception as exc:
            logger.debug("Yahoo Finance RSS fetch failed for %s: %s", underlying, exc)
            return []

    def _fetch_newsapi(self, underlying: str) -> List[NewsItem]:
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
                    "pageSize": 6,
                    "apiKey": api_key,
                },
                timeout=10,
            )
            if resp.status_code != 200:
                return []
            items: List[NewsItem] = []
            for art in resp.json().get("articles") or []:
                title = (art.get("title") or "").strip()
                pub_str = (art.get("publishedAt") or "").replace("Z", "+00:00")
                pub_ts = None
                if pub_str:
                    try:
                        pub_ts = datetime.fromisoformat(pub_str).timestamp()
                    except ValueError:
                        pub_ts = None
                if title:
                    items.append(NewsItem(title=title, published_ts=pub_ts))
            return items
        except Exception as exc:
            logger.debug("NewsAPI fetch failed for %s: %s", underlying, exc)
            return []

    def _score_items(self, items: List[NewsItem]) -> Tuple[str, float, Optional[str]]:
        if not items:
            return "NEUTRAL", 0.0, None

        now_epoch = time.time()
        total_score = 0.0
        matched_items = 0
        urgent_headline: Optional[str] = None

        for item in items:
            low = item.title.lower()
            pos = sum(w for term, w in BULLISH_WORDS.items() if re.search(rf"\b{re.escape(term)}\b", low))
            neg = sum(w for term, w in BEARISH_WORDS.items() if re.search(rf"\b{re.escape(term)}\b", low))
            item_net = pos - neg
            if item_net != 0:
                matched_items += 1
                total_score += max(-2.0, min(2.0, item_net))

            # Detect fresh breaking macro/shock headline within last 90 minutes
            is_fresh = item.published_ts is not None and (now_epoch - item.published_ts) <= URGENT_MAX_AGE_SECONDS
            if urgent_headline is None and is_fresh and abs(item_net) >= 1.2:
                if any(trig in low for trig in HIGH_IMPACT_TRIGGERS):
                    urgent_headline = item.title

        if matched_items == 0:
            return "NEUTRAL", 0.0, urgent_headline

        norm = max(-1.0, min(1.0, total_score / (len(items) * 1.1)))
        if norm >= 0.15:
            return "BULLISH", norm, urgent_headline
        if norm <= -0.15:
            return "BEARISH", norm, urgent_headline
        return "NEUTRAL", norm, urgent_headline

    def get_sentiment(self, underlying: str, force_refresh: bool = False) -> NewsSentiment:
        """Return cached or fresh Gold/Silver news sentiment and urgent breaking alert."""
        now_mono = time.monotonic()
        cached = self._cache.get(underlying)
        if not force_refresh and cached and (now_mono - cached[0]) < self.ttl_seconds:
            return cached[1]

        seen = set()
        combined: List[NewsItem] = []
        for item in (
            self._fetch_newsapi(underlying)
            + self._fetch_google_rss(underlying)
            + self._fetch_yahoo_rss(underlying)
        ):
            clean = re.sub(r"\s+", " ", item.title).strip()
            key = clean.lower()
            if any(noise in key for noise in NOISE_KEYWORDS):
                continue
            if clean and key not in seen:
                seen.add(key)
                combined.append(NewsItem(title=clean, published_ts=item.published_ts))

        # Sort freshest first when timestamps are present
        combined.sort(key=lambda x: x.published_ts or 0.0, reverse=True)
        top_items = combined[:7]
        bias, score, urgent = self._score_items(top_items)
        titles = [x.title for x in top_items]
        confirmed = (bias != "NEUTRAL" and abs(score) >= 0.30) or (urgent is not None)

        result = NewsSentiment(
            underlying=underlying,
            bias=bias,
            score=score,
            headline_count=len(titles),
            top_headline=titles[0] if titles else "No fresh headlines available",
            headlines=titles,
            is_confirmed_news=confirmed,
            urgent_headline=urgent,
        )
        self._cache[underlying] = (now_mono, result)
        return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    fetcher = NewsSentimentFetcher()
    for und in ("GOLDM", "SILVERM", "NIFTY"):
        s = fetcher.get_sentiment(und)
        print(f"{und:8s} -> {s.bias:8s} ({s.score:+.2f}) confirmed={s.is_confirmed_news} urgent={s.urgent_headline!r}")
        print(f"  Top: {s.top_headline}")
