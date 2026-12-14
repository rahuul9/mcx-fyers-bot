"""MCX Mini V2 Confluence, Option Liquidity, News Sentiment & Telegram Signal Engine."""

from __future__ import annotations

import html
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Deque, Dict, List, Optional, Tuple

import requests
from fyers_apiv3 import fyersModel
from fyers_apiv3.FyersWebsocket import data_ws
from google import genai
from google.genai import types

from mcx_symbol_resolver import MCXContract, MCXSymbolResolver, trading_days_remaining
from news_sentiment import NewsSentiment, NewsSentimentFetcher

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
CANDLE_3M_SECONDS = 180
CANDLE_15M_SECONDS = 900
ATR_PERIOD = 14
ATR_EXPANSION_THRESHOLD = 1.8
VOLUME_DELTA_THRESHOLD_PCT = 25.0
DEFAULT_COOLDOWN_SECONDS = 300
GEMINI_MODELS = ("gemini-4-hydrogen", "gemini-3.5-flash", "gemini-3.5-flash-lite")

logger = logging.getLogger(__name__)


@dataclass
class Bar:
    """Represents an OHLCV + buy/sell delta candle."""

    bucket_ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    buy_volume: float = 0.0
    sell_volume: float = 0.0


@dataclass
class SymbolState:
    """Tracks live order-flow, 3m/15m candles, key levels, OI, and cooldown per symbol."""

    contract: MCXContract
    bars_3m: Deque[Bar] = field(default_factory=lambda: deque(maxlen=60))
    bars_15m: Deque[Bar] = field(default_factory=lambda: deque(maxlen=45))
    current_bar_3m: Optional[Bar] = None
    current_bar_15m: Optional[Bar] = None
    last_ltp: Optional[float] = None
    last_vol_today: Optional[float] = None
    last_bid: float = 0.0
    last_ask: float = 0.0
    tot_buy_qty: float = 0.0
    tot_sell_qty: float = 0.0
    current_oi: float = 0.0
    baseline_oi: float = 0.0
    session_start_oi: float = 0.0
    avg_trade_price: float = 0.0
    session_high: float = 0.0
    session_low: float = 0.0
    prev_day_high: float = 0.0
    prev_day_low: float = 0.0
    prev_day_close: float = 0.0
    last_alert_ts: float = 0.0


@dataclass
class OptionHealth:
    """Selected option contract with live bid-ask spread and liquidity details."""

    contract: MCXContract
    is_itm1: bool
    ltp: Optional[float]
    bid: float
    ask: float
    spread_pct: float
    volume: float
    liquidity_tag: str
    delta_est: float


@dataclass
class TradePlan:
    """Concrete futures and estimated option entry, SL, T1, and T2 levels."""

    entry_fut: float
    sl_fut: float
    t1_fut: float
    t2_fut: float
    opt_entry: Optional[float]
    opt_sl: Optional[float]
    opt_t1: Optional[float]
    opt_t2: Optional[float]


@dataclass
class SignalSnapshot:
    """Complete multi-factor volatility, trend, OI, option-health, and news snapshot."""

    contract: MCXContract
    ltp: float
    direction: str  # "CE" or "PE"
    atr_14: float
    current_tr: float
    atr_ratio: float
    buy_vol: float
    sell_vol: float
    volume_delta_pct: float
    obi_5_pct: float
    turnover_cr: float
    oi: float
    oi_change: float
    oi_change_pct: float
    vwap: float
    vwap_aligned: bool
    trend_15m: str  # "UP", "DOWN", "SIDEWAYS"
    key_level_tag: str
    oi_quadrant: str
    session_tag: str
    news: NewsSentiment
    option_health: OptionHealth
    trade_plan: TradePlan
    score: float  # 0.0 to 10.0
    final_call: str
    checklist: List[str]


@dataclass
class TrackedSignal:
    """Tracks live outcome (T1/T2/SL) of an emitted alert during the session."""

    signal_id: int
    created_ist: str
    symbol: str
    underlying: str
    direction: str
    option_symbol: str
    score: float
    entry_fut: float
    sl_fut: float
    t1_fut: float
    t2_fut: float
    status: str = "OPEN"  # OPEN, T1_HIT, T2_HIT, SL_HIT
    t1_announced: bool = False


def _compute_atr_14(bars: List[Bar]) -> float:
    """Compute 14-period average True Range across completed bars."""
    if len(bars) < 2:
        return 0.0
    trs: List[float] = []
    for idx in range(1, len(bars)):
        cur = bars[idx]
        prev_close = bars[idx - 1].close
        trs.append(max(cur.high - cur.low, abs(cur.high - prev_close), abs(cur.low - prev_close)))
    recent = trs[-ATR_PERIOD:]
    return sum(recent) / len(recent) if recent else 0.0


def _compute_ema(values: List[float], period: int) -> float:
    """Compute Exponential Moving Average over a list of closes."""
    if not values:
        return 0.0
    alpha = 2.0 / (period + 1.0)
    ema = values[0]
    for price in values[1:]:
        ema = (price * alpha) + (ema * (1.0 - alpha))
    return ema


def _compute_15m_trend(bars_15m: List[Bar], current_ltp: float) -> str:
    """Classify 15-minute trend using EMA9 vs EMA21."""
    closes = [b.close for b in bars_15m]
    if current_ltp > 0:
        closes.append(current_ltp)
    if len(closes) < 10:
        return "SIDEWAYS"
    ema9 = _compute_ema(closes[-30:], 9)
    ema21 = _compute_ema(closes[-30:], 21)
    if current_ltp > ema9 > ema21:
        return "UP"
    if current_ltp < ema9 < ema21:
        return "DOWN"
    if ema9 > ema21 * 1.0005:
        return "UP"
    if ema9 < ema21 * 0.9995:
        return "DOWN"
    return "SIDEWAYS"


def _compute_5level_obi(depth_payload: dict, fallback_buy: float = 0.0, fallback_sell: float = 0.0) -> float:
    """Compute 5-level Order Book Imbalance (%) in [-100, +100]."""
    bids = depth_payload.get("bids") or []
    asks = depth_payload.get("ask") or []
    bid_5 = sum(float(lvl.get("volume", 0)) for lvl in bids[:5])
    ask_5 = sum(float(lvl.get("volume", 0)) for lvl in asks[:5])

    if bid_5 + ask_5 <= 0:
        bid_5 = float(depth_payload.get("totalbuyqty", fallback_buy) or 0.0)
        ask_5 = float(depth_payload.get("totalsellqty", fallback_sell) or 0.0)

    denom = bid_5 + ask_5
    return ((bid_5 - ask_5) / denom) * 100.0 if denom > 0 else 0.0


def _classify_oi_quadrant(price_chg: float, oi_chg_pct: float) -> str:
    """Classify Futures Price + OI change into classic derivatives quadrant."""
    if abs(oi_chg_pct) < 0.25:
        return "Neutral OI"
    if price_chg >= 0 and oi_chg_pct > 0:
        return "Long Buildup"
    if price_chg >= 0 and oi_chg_pct < 0:
        return "Short Covering"
    if price_chg < 0 and oi_chg_pct > 0:
        return "Short Buildup"
    return "Long Unwinding"


def _session_context(underlying: str, now_ist: Optional[datetime] = None) -> Tuple[str, float]:
    """Return (session_label, score_adjustment) based on IST trading window & EIA days."""
    now = now_ist or datetime.now(IST)
    hhmm = now.hour * 60 + now.minute

    if hhmm >= 23 * 60 + 10:
        return "Late-Night Square-Off ⚠️ (Scalp Only)", -2.0

    # US NYMEX / COMEX overlap (18:00 - 22:30 IST)
    if 18 * 60 <= hhmm <= 22 * 60 + 30:
        if now.weekday() == 2 and underlying == "CRUDEOILM" and 19 * 60 + 30 <= hhmm <= 22 * 60:
            return "US Prime + EIA Crude Window ⚡", 0.5
        if now.weekday() == 3 and underlying == "NATGASMINI" and 19 * 60 + 30 <= hhmm <= 22 * 60:
            return "US Prime + EIA NatGas Window ⚡", 0.5
        return "US NYMEX/COMEX Prime Window 🔥", 0.5

    if 13 * 60 + 30 <= hhmm <= 16 * 60 + 30:
        return "London / EU Session", 0.25
    if 9 * 60 <= hhmm <= 10 * 60 + 30:
        return "MCX Morning ORB", 0.25
    return "Mid-Day Range Session", 0.0


def _round_tick(price: float, tick_size: float) -> float:
    if tick_size <= 0:
        return round(price, 2)
    return round(round(price / tick_size) * tick_size, 2)


def _call_gemini(prompt: str, fallback_text: str, api_key: Optional[str]) -> Tuple[str, str]:
    """Call strongest available Gemini model with low-latency config and cascading fallbacks."""
    if not api_key:
        return fallback_text, "raw-fallback"

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=18000))
    fast_cfg = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    for model_name in GEMINI_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=fast_cfg,
            )
            text = (response.text or "").strip()
            if text:
                return text, model_name
        except Exception as exc:
            logger.warning("Gemini model %s failed (%s); trying next fallback.", model_name, exc)

    logger.warning("All Gemini models failed; falling back to deterministic raw summary.")
    return fallback_text, "raw-fallback"


def _raw_summary(sig: SignalSnapshot) -> str:
    """Plain-English deterministic fallback summary combining chart flow + news sentiment."""
    opt = sig.option_health
    return (
        f"{sig.final_call} on {sig.contract.underlying}: 3m ATR expanded {sig.atr_ratio:.2f}x "
        f"with {sig.volume_delta_pct:+.1f}% volume delta, {sig.oi_quadrant}, and {sig.news.bias} news. "
        f"Option {opt.contract.symbol} has {opt.spread_pct:.2f}% spread ({opt.liquidity_tag}); "
        f"follow Future SL {sig.trade_plan.sl_fut:g} strictly."
    )


def summarize_with_gemini(sig: SignalSnapshot, api_key: Optional[str]) -> Tuple[str, str]:
    """Summarize technical + option + news confluence in 2 plain-English sentences."""
    prompt = (
        "You are an MCX commodity options coach writing for a trader who wants a clear, simple final decision. "
        "Compare the technical flow AND news sentiment below, and write 2 short plain-English sentences (under 55 words) "
        "explaining why the Final Call makes sense and the main risk to watch:\n"
        f"- Final Call: {sig.final_call} (Score {sig.score:.1f}/10)\n"
        f"- Underlying Future: {sig.contract.symbol} @ {sig.ltp:g} (VWAP {sig.vwap:g}, 15m Trend {sig.trend_15m})\n"
        f"- Volatility & Flow: 3m ATR {sig.atr_ratio:.2f}x | Vol Delta {sig.volume_delta_pct:+.1f}% | 5L OBI {sig.obi_5_pct:+.1f}%\n"
        f"- OI & Structure: {sig.oi_quadrant} ({sig.oi_change_pct:+.2f}%) | {sig.key_level_tag}\n"
        f"- Option: {sig.option_health.contract.symbol} (Spread {sig.option_health.spread_pct:.2f}%, {sig.option_health.liquidity_tag})\n"
        f"- News Sentiment: {sig.news.bias} ({sig.news.score:+.2f}) — {sig.news.top_headline}"
    )
    return _call_gemini(prompt, _raw_summary(sig), api_key)


def send_telegram_alert(message: str, bot_token: Optional[str] = None, chat_id: Optional[str] = None) -> dict:
    """Send an HTML-formatted alert message to Telegram with transient connection retries."""
    token = (bot_token or os.environ["TELEGRAM_BOT_TOKEN"]).strip()
    target_chat = (chat_id or os.environ["TELEGRAM_CHAT_ID"]).strip()
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    last_exc: Optional[Exception] = None
    for attempt in range(4):
        try:
            resp = requests.post(
                url,
                json={
                    "chat_id": target_chat,
                    "text": message,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=20,
            )
            resp.raise_for_status()
            data = resp.json()
            if not data.get("ok"):
                raise RuntimeError(f"Telegram API error: {data}")
            return data
        except requests.RequestException as exc:
            last_exc = exc
            logger.warning("Telegram send attempt %d failed (%s)", attempt + 1, exc)
            if attempt < 3:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Telegram alert delivery failed after retries: {last_exc}")


def format_alert_message(
    sig: SignalSnapshot,
    summary: str,
    summary_source: str,
    is_test: bool = False,
) -> str:
    """Format a super-simple, actionable HTML Telegram card with Final Call, Trade Box, Checklist & News."""
    badge = "🧪 [TEST] " if is_test else ""
    now_str = datetime.now(IST).strftime("%d %b %Y %H:%M IST")
    opt = sig.option_health
    tp = sig.trade_plan
    strike_kind = "1-Step ITM" if opt.is_itm1 else "ATM"
    opt_ltp_str = f"₹{opt.ltp:,.2f}" if opt.ltp is not None else "N/A"
    opt_levels_line = (
        f"• <b>Est. Option Plan:</b> Buy near <b>₹{tp.opt_entry:,.1f}</b> | "
        f"SL <b>₹{tp.opt_sl:,.1f}</b> | T1 <b>₹{tp.opt_t1:,.1f}</b> | T2 <b>₹{tp.opt_t2:,.1f}</b>\n"
        if tp.opt_entry is not None and tp.opt_sl is not None and tp.opt_t1 is not None and tp.opt_t2 is not None
        else ""
    )
    checklist_block = "\n".join(sig.checklist)
    headline_clean = html.escape(sig.news.top_headline[:120])

    return (
        f"{badge}<b>FINAL CALL: {html.escape(sig.final_call)} ({sig.score:.1f}/10)</b>\n"
        f"📌 <b>{sig.contract.underlying}</b> | {now_str} | {html.escape(sig.session_tag)}\n\n"
        f"🎯 <b>OPTION TO TRADE ({strike_kind}):</b> <code>{opt.contract.symbol}</code>\n"
        f"• Price: <b>{opt_ltp_str}</b> | Spread: <b>{opt.spread_pct:.2f}%</b> ({opt.liquidity_tag}) | Vol: {opt.volume:,.0f}\n\n"
        f"📐 <b>SIMPLE TRADE PLAN (Follow Future Levels)</b>\n"
        f"• <b>Future Entry:</b> {tp.entry_fut:g} | <b>Stop-Loss:</b> {tp.sl_fut:g}\n"
        f"• <b>Target 1:</b> {tp.t1_fut:g} <i>(Book 50%, move SL to Entry)</i>\n"
        f"• <b>Target 2:</b> {tp.t2_fut:g} <i>(Trail remaining 50%)</i>\n"
        f"{opt_levels_line}\n"
        f"🔎 <b>CONFLUENCE CHECKLIST</b>\n"
        f"{checklist_block}\n"
        f"📰 <b>News ({sig.news.bias} {sig.news.score:+.2f}):</b> <i>\"{headline_clean}\"</i>\n\n"
        f"💰 Turnover: <b>₹{sig.turnover_cr:,.1f} Cr</b> | OI: {sig.oi:,.0f} ({sig.oi_change_pct:+.2f}%)\n"
        f"🤖 <b>AI Verdict ({html.escape(summary_source)}):</b>\n{html.escape(summary)}"
    )


class VolatilityEngine:
    """Streams live MCX ticks, scores multi-factor confluence + news, and tracks outcomes."""

    def __init__(
        self,
        fyers_client: fyersModel.FyersModel,
        ws_access_token: str,
        resolver: MCXSymbolResolver,
        cooldown_seconds: int = DEFAULT_COOLDOWN_SECONDS,
    ) -> None:
        self.fyers = fyers_client
        self.ws_access_token = ws_access_token
        self.resolver = resolver
        self.cooldown_seconds = cooldown_seconds
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip() or None
        self.news_fetcher = NewsSentimentFetcher()

        self.futures_map = self.resolver.resolve_all_active_futures()
        self.states: Dict[str, SymbolState] = {
            contract.symbol: SymbolState(contract=contract)
            for contract in self.futures_map.values()
        }
        self._lock = threading.Lock()
        self._socket: Optional[data_ws.FyersDataSocket] = None
        self._stop_event = threading.Event()
        self.tick_count = 0
        self.tracked_signals: List[TrackedSignal] = []
        self._next_signal_id = 1

    def _fetch_history_paced(self, symbol: str, resolution: str, days_back: int) -> List[list]:
        now_ist = datetime.now(IST)
        range_to = now_ist.strftime("%Y-%m-%d")
        range_from = (now_ist - timedelta(days=days_back)).strftime("%Y-%m-%d")
        for attempt, cont_flag in enumerate(("1", "0")):
            try:
                hist = self.fyers.history(
                    {
                        "symbol": symbol,
                        "resolution": resolution,
                        "date_format": "1",
                        "range_from": range_from,
                        "range_to": range_to,
                        "cont_flag": cont_flag,
                    }
                )
                candles = hist.get("candles") or []
                if candles:
                    return candles
            except Exception as exc:
                logger.debug("History(%s, %s) failed: %s", symbol, resolution, exc)
            if attempt == 0:
                time.sleep(0.5)
        return []

    def seed_baselines(self) -> None:
        """Seed 3m & 15m candles, previous-day levels, and baseline OI/depth from FYERS REST APIs."""
        for symbol, state in self.states.items():
            # 1. 3-minute candles (for ATR14)
            c3 = self._fetch_history_paced(symbol, "3", days_back=4)
            for c in c3[-45:]:
                state.bars_3m.append(Bar(int(c[0]), float(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5])))
            if state.bars_3m:
                state.last_ltp = state.bars_3m[-1].close
            time.sleep(0.35)

            # 2. 15-minute candles (for EMA9/EMA21 trend)
            c15 = self._fetch_history_paced(symbol, "15", days_back=7)
            for c in c15[-35:]:
                state.bars_15m.append(Bar(int(c[0]), float(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5])))
            time.sleep(0.35)

            # 3. Daily candles (for Previous Day High/Low/Close)
            cd = self._fetch_history_paced(symbol, "D", days_back=10)
            if len(cd) >= 2:
                prev_day = cd[-2]
                state.prev_day_high = float(prev_day[2])
                state.prev_day_low = float(prev_day[3])
                state.prev_day_close = float(prev_day[4])
            elif len(cd) == 1:
                state.prev_day_close = float(cd[0][4])
            time.sleep(0.35)

            # 4. Depth & OI snapshot
            depth_resp = self._fetch_depth(symbol)
            if depth_resp:
                state.current_oi = float(depth_resp.get("oi", 0) or 0)
                state.baseline_oi = float(depth_resp.get("pdoi", 0) or state.current_oi or 0)
                state.session_start_oi = state.current_oi
                state.avg_trade_price = float(depth_resp.get("atp", 0) or depth_resp.get("ltp", 0) or 0)
                state.last_vol_today = float(depth_resp.get("v", 0) or 0)
                state.last_ltp = float(depth_resp.get("ltp", 0) or state.last_ltp or 0)
                state.session_high = float(depth_resp.get("h", 0) or state.last_ltp or 0)
                state.session_low = float(depth_resp.get("l", 0) or state.last_ltp or 0)
                state.tot_buy_qty = float(depth_resp.get("totalbuyqty", 0) or 0)
                state.tot_sell_qty = float(depth_resp.get("totalsellqty", 0) or 0)
                if state.prev_day_close <= 0:
                    state.prev_day_close = float(depth_resp.get("c", 0) or state.last_ltp or 0)

            logger.info(
                "Seeded %s: 3m=%d (ATR14=%.2f), 15m=%d (%s), PDH=%.1f PDL=%.1f",
                symbol,
                len(state.bars_3m),
                _compute_atr_14(list(state.bars_3m)),
                len(state.bars_15m),
                _compute_15m_trend(list(state.bars_15m), state.last_ltp or 0),
                state.prev_day_high,
                state.prev_day_low,
            )
            time.sleep(0.35)

    def _fetch_depth(self, symbol: str) -> dict:
        try:
            resp = self.fyers.depth({"symbol": symbol, "ohlcv_flag": "1"})
            return (resp.get("d") or {}).get(symbol) or {}
        except Exception as exc:
            logger.warning("Depth fetch failed for %s: %s", symbol, exc)
            return {}

    def _select_best_option(self, underlying: str, ltp: float, direction: str) -> OptionHealth:
        """Compare ATM vs 1-step ITM option liquidity & bid-ask spread and pick best contract."""
        atm, itm1 = self.resolver.resolve_option_candidates(underlying, ltp, direction)
        symbols_query = atm.symbol if atm.symbol == itm1.symbol else f"{atm.symbol},{itm1.symbol}"

        quote_map: Dict[str, dict] = {}
        try:
            resp = self.fyers.quotes({"symbols": symbols_query})
            for item in resp.get("d") or []:
                sym = item.get("n") or item.get("v", {}).get("symbol")
                if sym:
                    quote_map[sym] = item.get("v") or {}
        except Exception as exc:
            logger.warning("Option quotes fetch failed for %s: %s", symbols_query, exc)

        def build_health(contract: MCXContract, is_itm: bool) -> OptionHealth:
            v = quote_map.get(contract.symbol, {})
            bid = float(v.get("bid", 0) or 0)
            ask = float(v.get("ask", 0) or 0)
            lp = v.get("lp")
            opt_ltp = float(lp) if lp is not None else None
            vol = float(v.get("volume", 0) or 0)

            mid = (bid + ask) / 2.0 if (bid > 0 and ask >= bid) else (opt_ltp or 0.0)
            spread_pct = ((ask - bid) / mid * 100.0) if (bid > 0 and ask >= bid and mid > 0) else 9.99

            if spread_pct <= 1.2 and vol >= 50:
                tag = "Liquid ✅"
            elif spread_pct <= 2.5 and vol >= 10:
                tag = "Moderate ⚠️"
            else:
                tag = "Wide Spread ❌"

            return OptionHealth(
                contract=contract,
                is_itm1=is_itm,
                ltp=opt_ltp,
                bid=bid,
                ask=ask,
                spread_pct=spread_pct,
                volume=vol,
                liquidity_tag=tag,
                delta_est=0.60 if is_itm else 0.50,
            )

        atm_h = build_health(atm, is_itm=False)
        itm_h = build_health(itm1, is_itm=True) if itm1.symbol != atm.symbol else atm_h

        days_left = trading_days_remaining(atm.expiry_date)
        # Prefer 1-step ITM near expiry (<= 5 trading days) if reasonably liquid, or if ATM spread is wide
        if itm1.symbol != atm.symbol:
            if days_left <= 5 and itm_h.spread_pct <= 2.5 and itm_h.volume > 0:
                return itm_h
            if atm_h.spread_pct > 2.5 and itm_h.spread_pct < atm_h.spread_pct and itm_h.volume > 0:
                return itm_h
        return atm_h

    def _compute_trade_plan(
        self,
        ltp: float,
        direction: str,
        bar: Bar,
        atr_14: float,
        tick_size: float,
        opt: OptionHealth,
    ) -> TradePlan:
        """Compute Futures and estimated Option Entry, SL, T1 (1.5R), T2 (2.5R)."""
        atr_safe = atr_14 if atr_14 > 0 else max(tick_size * 5.0, ltp * 0.002)
        if direction == "CE":
            raw_sl = min(bar.low, ltp - atr_safe * 1.1)
            sl_fut = _round_tick(raw_sl, tick_size)
            risk = max(ltp - sl_fut, atr_safe * 0.8)
            t1_fut = _round_tick(ltp + 1.5 * risk, tick_size)
            t2_fut = _round_tick(ltp + 2.5 * risk, tick_size)
        else:
            raw_sl = max(bar.high, ltp + atr_safe * 1.1)
            sl_fut = _round_tick(raw_sl, tick_size)
            risk = max(sl_fut - ltp, atr_safe * 0.8)
            t1_fut = _round_tick(ltp - 1.5 * risk, tick_size)
            t2_fut = _round_tick(ltp - 2.5 * risk, tick_size)

        if opt.ltp is not None and opt.ltp > 0:
            opt_tick = opt.contract.tick_size or 0.05
            opt_risk = risk * opt.delta_est
            opt_sl = max(opt_tick, _round_tick(opt.ltp - opt_risk, opt_tick))
            opt_t1 = _round_tick(opt.ltp + 1.5 * opt_risk, opt_tick)
            opt_t2 = _round_tick(opt.ltp + 2.5 * opt_risk, opt_tick)
            opt_entry = opt.ltp
        else:
            opt_entry = opt_sl = opt_t1 = opt_t2 = None

        return TradePlan(
            entry_fut=_round_tick(ltp, tick_size),
            sl_fut=sl_fut,
            t1_fut=t1_fut,
            t2_fut=t2_fut,
            opt_entry=opt_entry,
            opt_sl=opt_sl,
            opt_t1=opt_t1,
            opt_t2=opt_t2,
        )

    def _score_confluence(
        self,
        direction: str,
        atr_ratio: float,
        vol_delta_pct: float,
        obi_5_pct: float,
        vwap_aligned: bool,
        trend_15m: str,
        key_level_tag: str,
        oi_quadrant: str,
        news: NewsSentiment,
        opt: OptionHealth,
        session_adj: float,
    ) -> Tuple[float, str, List[str]]:
        """Score 0..10 multi-factor confluence and produce Final Call + plain-English checklist."""
        score = 0.0
        checklist: List[str] = []

        # 1. Volatility + Order-Flow Ignition (up to 2.5)
        if atr_ratio >= ATR_EXPANSION_THRESHOLD and abs(vol_delta_pct) >= VOLUME_DELTA_THRESHOLD_PCT:
            score += 2.5
            checklist.append(f"✅ <b>Volatility Spike:</b> {atr_ratio:.2f}x 3m ATR | Delta {vol_delta_pct:+.1f}%")
        elif atr_ratio >= 1.2 and abs(vol_delta_pct) >= 15.0:
            score += 1.5
            checklist.append(f"🟡 <b>Building Momentum:</b> {atr_ratio:.2f}x 3m ATR | Delta {vol_delta_pct:+.1f}%")
        else:
            checklist.append(f"⏸️ <b>No Volatility Spike:</b> {atr_ratio:.2f}x 3m ATR | Delta {vol_delta_pct:+.1f}%")

        # 2. 5-Level OBI alignment (up to 1.5)
        obi_ok = (direction == "CE" and obi_5_pct >= 10.0) or (direction == "PE" and obi_5_pct <= -10.0)
        obi_mild = (direction == "CE" and obi_5_pct > 0) or (direction == "PE" and obi_5_pct < 0)
        if obi_ok:
            score += 1.5
            checklist.append(f"✅ <b>Order Book:</b> Strong 5L OBI {obi_5_pct:+.1f}% aligned")
        elif obi_mild:
            score += 0.75
            checklist.append(f"🟡 <b>Order Book:</b> Mild 5L OBI {obi_5_pct:+.1f}% aligned")
        else:
            checklist.append(f"⚠️ <b>Order Book:</b> Opposing 5L OBI {obi_5_pct:+.1f}%")

        # 3. VWAP & 15m Trend (up to 3.0)
        trend_ok = (direction == "CE" and trend_15m == "UP") or (direction == "PE" and trend_15m == "DOWN")
        if vwap_aligned:
            score += 1.5
        if trend_ok:
            score += 1.5
        elif trend_15m == "SIDEWAYS":
            score += 0.5
        vwap_txt = "Aligned ✅" if vwap_aligned else "Counter-VWAP ⚠️"
        trend_txt = f"15m {trend_15m} {'✅' if trend_ok else '⚠️'}"
        checklist.append(f"{'✅' if (vwap_aligned and trend_ok) else '⚠️'} <b>Structure:</b> VWAP {vwap_txt} | {trend_txt}")

        # 4. Key Level + OI Quadrant (up to 2.0)
        lvl_ok = (
            (direction == "CE" and ("High" in key_level_tag or "PDH" in key_level_tag))
            or (direction == "PE" and ("Low" in key_level_tag or "PDL" in key_level_tag))
        )
        if lvl_ok:
            score += 1.0

        oi_strong = (direction == "CE" and oi_quadrant == "Long Buildup") or (
            direction == "PE" and oi_quadrant == "Short Buildup"
        )
        oi_scalp = (direction == "CE" and oi_quadrant == "Short Covering") or (
            direction == "PE" and oi_quadrant == "Long Unwinding"
        )
        if oi_strong:
            score += 1.0
        elif oi_scalp:
            score += 0.5
        checklist.append(
            f"{'✅' if (oi_strong or lvl_ok) else '🟡'} <b>OI &amp; Level:</b> {oi_quadrant} | {key_level_tag}"
        )

        # 5. News Sentiment (up to +1.0 / -1.0)
        news_aligned = (direction == "CE" and news.bias == "BULLISH") or (
            direction == "PE" and news.bias == "BEARISH"
        )
        news_opposed = (direction == "CE" and news.bias == "BEARISH") or (
            direction == "PE" and news.bias == "BULLISH"
        )
        if news_aligned:
            score += 1.0
        elif news_opposed:
            score -= 1.0

        # 6. Option Liquidity & Session Penalty/Bonus
        if opt.spread_pct > 2.5 or opt.volume < 10:
            score -= 1.5
        score += session_adj
        score = max(0.0, min(10.0, round(score, 1)))

        side_word = "BUY CALL (CE)" if direction == "CE" else "BUY PUT (PE)"
        emoji = "🟢" if direction == "CE" else "🔴"
        if score >= 7.0 and opt.spread_pct <= 2.5 and session_adj >= 0:
            final_call = f"{emoji} {side_word} — HIGH CONVICTION"
        elif score >= 5.0 and opt.spread_pct <= 3.0 and atr_ratio >= 1.3:
            final_call = f"🟡 {side_word} — MODERATE SCALP"
        else:
            final_call = "⏸️ WAIT / NO TRADE"

        return score, final_call, checklist

    def _build_snapshot(self, state: SymbolState, direction_override: Optional[str] = None) -> SignalSnapshot:
        """Capture thread-safe metrics + live depth + option guard + news sentiment + trade plan."""
        with self._lock:
            bars_3m_copy = list(state.bars_3m)
            bars_15m_copy = list(state.bars_15m)
            cur_bar = state.current_bar_3m
            last_ltp = state.last_ltp
            avg_tp = state.avg_trade_price
            vol_today_cached = state.last_vol_today
            oi_cached = state.current_oi
            base_oi_cached = state.baseline_oi
            tot_buy_cached = state.tot_buy_qty
            tot_sell_cached = state.tot_sell_qty
            pdh = state.prev_day_high
            pdl = state.prev_day_low
            pdc = state.prev_day_close
            sess_high = state.session_high
            sess_low = state.session_low

        bar = cur_bar or (
            bars_3m_copy[-1]
            if bars_3m_copy
            else Bar(0, last_ltp or 0, last_ltp or 0, last_ltp or 0, last_ltp or 0)
        )
        atr_14 = _compute_atr_14(bars_3m_copy)
        prev_close_3m = bars_3m_copy[-1].close if bars_3m_copy else bar.open
        current_tr = max(bar.high - bar.low, abs(bar.high - prev_close_3m), abs(bar.low - prev_close_3m))
        atr_ratio = (current_tr / atr_14) if atr_14 > 0 else 1.0

        buy_vol = bar.buy_volume
        sell_vol = bar.sell_volume
        total_delta_vol = buy_vol + sell_vol
        vol_delta_pct = ((buy_vol - sell_vol) / total_delta_vol * 100.0) if total_delta_vol > 0 else 0.0

        depth_data = self._fetch_depth(state.contract.symbol)
        obi_5 = _compute_5level_obi(depth_data, fallback_buy=tot_buy_cached, fallback_sell=tot_sell_cached)

        ltp = float(depth_data.get("ltp", 0) or last_ltp or bar.close)
        vwap = float(depth_data.get("atp", 0) or avg_tp or ltp)
        vol_today = float(depth_data.get("v", 0) or vol_today_cached or 0)
        turnover_cr = (vol_today * vwap * state.contract.lot_multiplier) / 1e7

        oi = float(depth_data.get("oi", 0) or oi_cached or 0)
        base_oi = float(depth_data.get("pdoi", 0) or base_oi_cached or oi or 0)
        oi_change = oi - base_oi
        oi_change_pct = (oi_change / base_oi * 100.0) if base_oi > 0 else 0.0

        sess_high = max(sess_high, float(depth_data.get("h", 0) or 0), ltp)
        sess_low_raw = float(depth_data.get("l", 0) or 0)
        if sess_low_raw > 0:
            sess_low = sess_low_raw if sess_low <= 0 else min(sess_low, sess_low_raw)

        trend_15m = _compute_15m_trend(bars_15m_copy, ltp)
        price_chg = ltp - (pdc if pdc > 0 else bar.open)
        oi_quadrant = _classify_oi_quadrant(price_chg, oi_change_pct)
        session_tag, session_adj = _session_context(state.contract.underlying)
        news = self.news_fetcher.get_sentiment(state.contract.underlying)

        direction = direction_override
        if direction is None:
            ce_bias = (
                (2.0 if vol_delta_pct >= 15.0 else (1.0 if vol_delta_pct >= 5.0 else 0.0))
                + (1.5 if ltp >= vwap else 0.0)
                + (1.5 if trend_15m == "UP" else 0.0)
                + (1.5 if obi_5 >= 8.0 else (0.5 if obi_5 > 0 else 0.0))
                + (1.0 if news.bias == "BULLISH" else 0.0)
                + (1.0 if oi_quadrant in ("Long Buildup", "Short Covering") else 0.0)
            )
            pe_bias = (
                (2.0 if vol_delta_pct <= -15.0 else (1.0 if vol_delta_pct <= -5.0 else 0.0))
                + (1.5 if ltp < vwap else 0.0)
                + (1.5 if trend_15m == "DOWN" else 0.0)
                + (1.5 if obi_5 <= -8.0 else (0.5 if obi_5 < 0 else 0.0))
                + (1.0 if news.bias == "BEARISH" else 0.0)
                + (1.0 if oi_quadrant in ("Short Buildup", "Long Unwinding") else 0.0)
            )
            direction = "CE" if ce_bias >= pe_bias else "PE"

        vwap_aligned = (direction == "CE" and ltp >= vwap) or (direction == "PE" and ltp <= vwap)

        if pdh > 0 and ltp >= pdh:
            key_level_tag = "PDH Breakout"
        elif pdl > 0 and ltp <= pdl:
            key_level_tag = "PDL Breakdown"
        elif sess_high > 0 and ltp >= sess_high * 0.9992:
            key_level_tag = "Day High Zone"
        elif sess_low > 0 and ltp <= sess_low * 1.0008:
            key_level_tag = "Day Low Zone"
        else:
            key_level_tag = "Mid-Range"

        opt_health = self._select_best_option(state.contract.underlying, ltp, direction)
        trade_plan = self._compute_trade_plan(ltp, direction, bar, atr_14, state.contract.tick_size, opt_health)

        score, final_call, checklist = self._score_confluence(
            direction=direction,
            atr_ratio=atr_ratio,
            vol_delta_pct=vol_delta_pct,
            obi_5_pct=obi_5,
            vwap_aligned=vwap_aligned,
            trend_15m=trend_15m,
            key_level_tag=key_level_tag,
            oi_quadrant=oi_quadrant,
            news=news,
            opt=opt_health,
            session_adj=session_adj,
        )

        return SignalSnapshot(
            contract=state.contract,
            ltp=ltp,
            direction=direction,
            atr_14=atr_14,
            current_tr=current_tr,
            atr_ratio=atr_ratio,
            buy_vol=buy_vol,
            sell_vol=sell_vol,
            volume_delta_pct=vol_delta_pct,
            obi_5_pct=obi_5,
            turnover_cr=turnover_cr,
            oi=oi,
            oi_change=oi_change,
            oi_change_pct=oi_change_pct,
            vwap=vwap,
            vwap_aligned=vwap_aligned,
            trend_15m=trend_15m,
            key_level_tag=key_level_tag,
            oi_quadrant=oi_quadrant,
            session_tag=session_tag,
            news=news,
            option_health=opt_health,
            trade_plan=trade_plan,
            score=score,
            final_call=final_call,
            checklist=checklist,
        )

    def _classify_volume(self, state: SymbolState, ltp: float, vol_delta: float, bid: float, ask: float) -> Tuple[float, float]:
        if vol_delta <= 0:
            return 0.0, 0.0
        if bid > 0 and ask > 0 and ask >= bid:
            if ltp >= ask:
                return vol_delta, 0.0
            if ltp <= bid:
                return 0.0, vol_delta
        if state.last_ltp is not None:
            if ltp > state.last_ltp:
                return vol_delta, 0.0
            if ltp < state.last_ltp:
                return 0.0, vol_delta
        return vol_delta * 0.5, vol_delta * 0.5

    def _update_bar_deque(self, deque_bars: Deque[Bar], cur_bar: Optional[Bar], bucket_ts: int, ltp: float, vol_dv: float, buy_dv: float, sell_dv: float) -> Bar:
        if cur_bar is None or cur_bar.bucket_ts != bucket_ts:
            if cur_bar is not None:
                deque_bars.append(cur_bar)
            return Bar(bucket_ts, ltp, ltp, ltp, ltp, vol_dv, buy_dv, sell_dv)
        cur_bar.high = max(cur_bar.high, ltp)
        cur_bar.low = min(cur_bar.low, ltp)
        cur_bar.close = ltp
        cur_bar.volume += vol_dv
        cur_bar.buy_volume += buy_dv
        cur_bar.sell_volume += sell_dv
        return cur_bar

    def _record_signal(self, sig: SignalSnapshot) -> None:
        if "NO TRADE" in sig.final_call:
            return
        with self._lock:
            self.tracked_signals.append(
                TrackedSignal(
                    signal_id=self._next_signal_id,
                    created_ist=datetime.now(IST).strftime("%H:%M"),
                    symbol=sig.contract.symbol,
                    underlying=sig.contract.underlying,
                    direction=sig.direction,
                    option_symbol=sig.option_health.contract.symbol,
                    score=sig.score,
                    entry_fut=sig.trade_plan.entry_fut,
                    sl_fut=sig.trade_plan.sl_fut,
                    t1_fut=sig.trade_plan.t1_fut,
                    t2_fut=sig.trade_plan.t2_fut,
                )
            )
            self._next_signal_id += 1

    def _check_tracked_outcomes(self) -> None:
        """Evaluate open tracked signals against live LTP and send T1/T2/SL updates."""
        updates: List[str] = []
        with self._lock:
            for ts in self.tracked_signals:
                if ts.status in ("T2_HIT", "SL_HIT"):
                    continue
                state = self.states.get(ts.symbol)
                if not state or state.last_ltp is None:
                    continue
                ltp = state.last_ltp
                is_ce = ts.direction == "CE"

                hit_t2 = (ltp >= ts.t2_fut) if is_ce else (ltp <= ts.t2_fut)
                hit_t1 = (ltp >= ts.t1_fut) if is_ce else (ltp <= ts.t1_fut)
                hit_sl = (ltp <= ts.sl_fut) if is_ce else (ltp >= ts.sl_fut)

                if hit_t2:
                    ts.status = "T2_HIT"
                    updates.append(
                        f"🏆 <b>TARGET 2 HIT (#{ts.signal_id} {ts.underlying} {ts.direction})</b>\n"
                        f"Future reached <b>{ltp:g}</b> (Target {ts.t2_fut:g}) — Full profit booked! ✅"
                    )
                elif hit_t1 and not ts.t1_announced:
                    ts.status = "T1_HIT"
                    ts.t1_announced = True
                    updates.append(
                        f"🎯 <b>TARGET 1 HIT (#{ts.signal_id} {ts.underlying} {ts.direction})</b>\n"
                        f"Future reached <b>{ltp:g}</b> — Book 50% &amp; move SL to Entry (<b>{ts.entry_fut:g}</b>)!"
                    )
                elif hit_sl and not ts.t1_announced:
                    ts.status = "SL_HIT"
                    updates.append(
                        f"🛑 <b>STOP-LOSS HIT (#{ts.signal_id} {ts.underlying} {ts.direction})</b>\n"
                        f"Future hit <b>{ltp:g}</b> (SL {ts.sl_fut:g}) — Exit cleanly to protect capital."
                    )

        for msg in updates:
            try:
                send_telegram_alert(msg)
            except Exception as exc:
                logger.warning("Failed sending outcome update: %s", exc)

    def _format_stats_report(self, title: str = "📊 MCX Session Scorecard") -> str:
        with self._lock:
            items = list(self.tracked_signals)

        if not items:
            return f"<b>{title}</b>\nNo trade alerts triggered in this session yet."

        t2_cnt = sum(1 for x in items if x.status == "T2_HIT")
        t1_cnt = sum(1 for x in items if x.status == "T1_HIT")
        sl_cnt = sum(1 for x in items if x.status == "SL_HIT")
        open_cnt = sum(1 for x in items if x.status == "OPEN")
        closed = t2_cnt + t1_cnt + sl_cnt
        wins = t2_cnt + t1_cnt
        win_rate = (wins / closed * 100.0) if closed > 0 else 0.0

        rows = [
            f"• #{x.signal_id} {x.created_ist} <b>{x.underlying} {x.direction}</b> ({x.score:.1f}/10) → <b>{x.status}</b>"
            for x in items[-10:]
        ]
        return (
            f"<b>{title}</b>\n"
            f"Total: <b>{len(items)}</b> | Wins (T1/T2): <b>{wins}</b> | SL: <b>{sl_cnt}</b> | Open: <b>{open_cnt}</b>\n"
            f"Closed Win Rate: <b>{win_rate:.0f}%</b>\n\n" + "\n".join(rows)
        )

    def process_tick(self, msg: dict) -> None:
        """Process a single SymbolUpdate tick and trigger alert if ATR >= 1.8x & |VolDelta| >= 25%."""
        if not isinstance(msg, dict):
            return
        symbol = msg.get("symbol")
        ltp_raw = msg.get("ltp")
        if not symbol or ltp_raw is None or symbol not in self.states:
            return

        self.tick_count += 1
        ltp = float(ltp_raw)
        tick_ts = int(msg.get("exch_feed_time") or msg.get("last_traded_time") or time.time())
        b3 = (tick_ts // CANDLE_3M_SECONDS) * CANDLE_3M_SECONDS
        b15 = (tick_ts // CANDLE_15M_SECONDS) * CANDLE_15M_SECONDS

        bid = float(msg.get("bid_price", 0) or 0)
        ask = float(msg.get("ask_price", 0) or 0)
        vol_today = msg.get("vol_traded_today")
        ltq = float(msg.get("last_traded_qty", 0) or 0)

        with self._lock:
            state = self.states[symbol]
            if bid > 0:
                state.last_bid = bid
            if ask > 0:
                state.last_ask = ask
            if msg.get("tot_buy_qty") is not None:
                state.tot_buy_qty = float(msg["tot_buy_qty"])
            if msg.get("tot_sell_qty") is not None:
                state.tot_sell_qty = float(msg["tot_sell_qty"])
            if msg.get("avg_trade_price") is not None:
                state.avg_trade_price = float(msg["avg_trade_price"])
            if msg.get("OI") is not None:
                state.current_oi = float(msg["OI"])
                if state.baseline_oi <= 0:
                    state.baseline_oi = state.current_oi
            state.session_high = max(state.session_high, ltp)
            if state.session_low <= 0 or ltp < state.session_low:
                state.session_low = ltp

            vol_delta = 0.0
            if vol_today is not None:
                vt_f = float(vol_today)
                if state.last_vol_today is not None and vt_f >= state.last_vol_today:
                    vol_delta = vt_f - state.last_vol_today
                else:
                    vol_delta = ltq
                state.last_vol_today = vt_f
            else:
                vol_delta = ltq

            buy_dv, sell_dv = self._classify_volume(state, ltp, vol_delta, state.last_bid, state.last_ask)
            state.current_bar_3m = self._update_bar_deque(state.bars_3m, state.current_bar_3m, b3, ltp, vol_delta, buy_dv, sell_dv)
            state.current_bar_15m = self._update_bar_deque(state.bars_15m, state.current_bar_15m, b15, ltp, vol_delta, buy_dv, sell_dv)
            state.last_ltp = ltp

            completed_3m = list(state.bars_3m)
            atr_14 = _compute_atr_14(completed_3m)
            if atr_14 <= 0 or state.current_bar_3m is None:
                return

            prev_c = completed_3m[-1].close if completed_3m else state.current_bar_3m.open
            cur_tr = max(
                state.current_bar_3m.high - state.current_bar_3m.low,
                abs(state.current_bar_3m.high - prev_c),
                abs(state.current_bar_3m.low - prev_c),
            )
            atr_ratio = cur_tr / atr_14
            total_dv = state.current_bar_3m.buy_volume + state.current_bar_3m.sell_volume
            if total_dv <= 0 or atr_ratio < ATR_EXPANSION_THRESHOLD:
                return

            vol_delta_pct = ((state.current_bar_3m.buy_volume - state.current_bar_3m.sell_volume) / total_dv) * 100.0
            if abs(vol_delta_pct) < VOLUME_DELTA_THRESHOLD_PCT:
                return

            now_mono = time.monotonic()
            if now_mono - state.last_alert_ts < self.cooldown_seconds:
                return
            state.last_alert_ts = now_mono
            direction = "CE" if vol_delta_pct > 0 else "PE"

        try:
            snapshot = self._build_snapshot(state, direction_override=direction)
            # Suppress late-night low-conviction noise automatically, still send >=5.0 setups
            if snapshot.score < 5.0 and "Late-Night" in snapshot.session_tag:
                logger.info("Suppressed late-night low-score breakout on %s (%.1f/10)", symbol, snapshot.score)
                return
            summary, source = summarize_with_gemini(snapshot, self.gemini_api_key)
            alert_text = format_alert_message(snapshot, summary, source, is_test=False)
            send_telegram_alert(alert_text)
            self._record_signal(snapshot)
            logger.info("Sent %s alert for %s (Score %.1f/10, ATR %.2fx)", direction, symbol, snapshot.score, snapshot.atr_ratio)
        except Exception as exc:
            logger.exception("Failed to dispatch alert for %s: %s", symbol, exc)

    def _on_message(self, message) -> None:
        if isinstance(message, list):
            for item in message:
                self.process_tick(item)
        elif isinstance(message, dict):
            self.process_tick(message)

    def _on_connect(self) -> None:
        symbols = list(self.states.keys())
        logger.info("FyersDataSocket connected; subscribing to %s (SymbolUpdate)", symbols)
        if self._socket is not None:
            self._socket.subscribe(symbols=symbols, data_type="SymbolUpdate")
            self._socket.keep_running()

    def _on_error(self, error) -> None:
        logger.error("FyersDataSocket error: %s", error)

    def _on_close(self, message) -> None:
        logger.warning("FyersDataSocket closed: %s", message)

    def _send_startup_notification(self) -> None:
        try:
            now_str = datetime.now(IST).strftime("%d %b %Y %H:%M:%S IST")
            lines = [f"• <b>{u}:</b> <code>{c.symbol}</code> (exp {c.expiry_date})" for u, c in self.futures_map.items()]
            msg = (
                f"🟢 <b>MCX Mini V2 Scanner Online</b>\n"
                f"🕒 {now_str}\n\n"
                f"📡 <b>Monitoring (Charts + OI + Option Spread + News):</b>\n" + "\n".join(lines) + "\n\n"
                f"🎯 <b>Auto-Alert Triggers:</b> 3m ATR ≥ {ATR_EXPANSION_THRESHOLD:.1f}x &amp; |Vol Delta| ≥ {VOLUME_DELTA_THRESHOLD_PCT:.0f}%\n"
                f"💬 <b>Commands:</b> /scan, /gold, /silver, /crude, /ng, /news, /stats, or ask anything."
            )
            send_telegram_alert(msg)
            logger.info("Sent Telegram startup notification.")
        except Exception as exc:
            logger.warning("Failed to send startup notification: %s", exc)

    def build_on_demand_report(self, underlyings: List[str], user_query: str = "") -> str:
        """Scan requested commodities live and return a crystal-clear Final Call card."""
        snapshots: List[SignalSnapshot] = []
        for und in underlyings:
            contract = self.futures_map.get(und)
            if not contract:
                continue
            snapshots.append(self._build_snapshot(self.states[contract.symbol]))

        if not snapshots:
            return "⚠️ No active contracts matched your request."

        # Single commodity requested -> return full simple Action Card
        if len(snapshots) == 1:
            sig = snapshots[0]
            summary, source = summarize_with_gemini(sig, self.gemini_api_key)
            return format_alert_message(sig, summary, source, is_test=False)

        # Multi-commodity /scan -> rank by conviction score and show Final Call per commodity
        snapshots.sort(key=lambda s: s.score, reverse=True)
        now_str = datetime.now(IST).strftime("%d %b %Y %H:%M IST")
        lines = [f"📊 <b>MCX Live Scan &amp; Final Calls</b> — {now_str}\n"]
        llm_rows: List[str] = []

        for s in snapshots:
            opt = s.option_health
            tp = s.trade_plan
            opt_px = f"₹{opt.ltp:,.1f}" if opt.ltp is not None else "N/A"
            lines.append(
                f"<b>{s.contract.underlying} @ {s.ltp:,.2f}</b> → <b>{html.escape(s.final_call)}</b> (<b>{s.score:.1f}/10</b>)\n"
                f"• Option: <code>{opt.contract.symbol}</code> ({opt_px}, Spread {opt.spread_pct:.2f}% {opt.liquidity_tag})\n"
                f"• Plan: Entry {tp.entry_fut:g} | SL {tp.sl_fut:g} | T1 {tp.t1_fut:g} | T2 {tp.t2_fut:g}\n"
                f"• Flow: ATR {s.atr_ratio:.2f}x | Delta {s.volume_delta_pct:+.1f}% | 15m {s.trend_15m} | {s.oi_quadrant} | News <b>{s.news.bias}</b>\n"
            )
            llm_rows.append(
                f"{s.contract.underlying}: Call={s.final_call} ({s.score:.1f}/10), LTP={s.ltp:g}, "
                f"ATR={s.atr_ratio:.2f}x, Delta={s.volume_delta_pct:+.1f}%, 15m={s.trend_15m}, "
                f"OI={s.oi_quadrant}, News={s.news.bias} ({s.news.top_headline}), Spread={opt.spread_pct:.2f}%"
            )

        best = snapshots[0]
        fallback_verdict = (
            f"Strongest setup right now is {best.contract.underlying} ({best.final_call}, {best.score:.1f}/10). "
            f"Wait for 7.0/10+ high-conviction alignment before risking capital."
        )
        prompt = (
            "You are an MCX commodity options coach. Compare ALL 4 commodities (technicals + option liquidity + news sentiment) "
            "and give ONE clear, simple recommendation in 2-3 short sentences (under 70 words): pick the single best trade right now "
            "(or say 'Stay on sidelines / wait' if all scores are below 6.5) and state why.\n"
            f"User query: {user_query or 'Where is the best option trade right now?'}\n" + "\n".join(llm_rows)
        )
        verdict, source = _call_gemini(prompt, fallback_verdict, self.gemini_api_key)
        lines.append(f"\n🤖 <b>Final Verdict ({html.escape(source)}):</b>\n{html.escape(verdict)}")
        return "\n".join(lines)

    def _build_news_report(self) -> str:
        lines = [f"📰 <b>Live MCX Commodity News Sentiment</b> — {datetime.now(IST).strftime('%H:%M IST')}\n"]
        for und in self.futures_map:
            ns = self.news_fetcher.get_sentiment(und, force_refresh=True)
            icon = "🟢" if ns.bias == "BULLISH" else ("🔴" if ns.bias == "BEARISH" else "⚪")
            lines.append(
                f"{icon} <b>{und}:</b> <b>{ns.bias}</b> ({ns.score:+.2f})\n"
                f"   <i>\"{html.escape(ns.top_headline[:125])}\"</i>"
            )
        return "\n".join(lines)

    def _handle_telegram_command(self, text: str) -> None:
        q = text.strip().lower()
        if q in ("/start", "/help", "help"):
            help_msg = (
                "🤖 <b>MCX Mini V2 Bot Commands</b>\n"
                "• /scan or /status — Compare all 4 contracts + get Final Call\n"
                "• /gold, /silver, /crude, /ng — Detailed trade plan + news for one commodity\n"
                "• /news — Live commodity news sentiment across all 4\n"
                "• /stats — Today's win-rate &amp; T1/T2/SL scorecard\n"
                "• Or ask any question (e.g. <i>\"should I buy crude call now?\"</i>)"
            )
            send_telegram_alert(help_msg)
            return

        if q == "/stats":
            send_telegram_alert(self._format_stats_report())
            return

        if q == "/news":
            send_telegram_alert(self._build_news_report())
            return

        targets: List[str] = []
        if "/gold" in q or "gold" in q:
            targets.append("GOLDM")
        if "/silver" in q or "silver" in q:
            targets.append("SILVERM")
        if "/crude" in q or "crude" in q or "oil" in q:
            targets.append("CRUDEOILM")
        if "/ng" in q or "natgas" in q or "natural gas" in q or q == "gas":
            targets.append("NATGASMINI")

        if not targets or "/scan" in q or "/status" in q or "/all" in q:
            targets = list(self.futures_map.keys())

        send_telegram_alert(self.build_on_demand_report(targets, user_query=text.strip()))

    def _telegram_command_loop(self) -> None:
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        allowed_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
        if not token or not allowed_chat_id:
            return

        url = f"https://api.telegram.org/bot{token}/getUpdates"
        offset: Optional[int] = None
        startup_epoch = time.time()

        while not self._stop_event.is_set():
            try:
                params: Dict[str, object] = {"timeout": 15, "allowed_updates": ["message"]}
                if offset is not None:
                    params["offset"] = offset
                resp = requests.get(url, params=params, timeout=22)
                if resp.status_code != 200:
                    time.sleep(3)
                    continue
                for update in resp.json().get("result", []):
                    offset = int(update["update_id"]) + 1
                    msg = update.get("message") or {}
                    chat_id = str(msg.get("chat", {}).get("id", ""))
                    msg_date = int(msg.get("date", 0) or 0)
                    text = (msg.get("text") or "").strip()
                    if chat_id != allowed_chat_id or not text or msg_date < startup_epoch - 120:
                        continue
                    logger.info("Processing Telegram command from %s: %s", chat_id, text)
                    self._handle_telegram_command(text)
            except requests.RequestException as exc:
                logger.debug("Telegram getUpdates polling transient error: %s", exc)
                time.sleep(3)
            except Exception as exc:
                logger.warning("Telegram command loop error: %s", exc)
                time.sleep(3)

    def start(self, duration_seconds: int = 0) -> None:
        """Start streaming live ticks, tracking outcomes, and listening for Telegram commands."""
        self.seed_baselines()
        self._socket = data_ws.FyersDataSocket(
            access_token=self.ws_access_token,
            litemode=False,
            reconnect=True,
            on_connect=self._on_connect,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )
        threading.Thread(target=self._socket.connect, daemon=True).start()
        self._send_startup_notification()
        threading.Thread(target=self._telegram_command_loop, daemon=True).start()

        start_mono = time.monotonic()
        last_outcome_check = 0.0
        try:
            while not self._stop_event.is_set():
                now_mono = time.monotonic()
                if duration_seconds > 0 and (now_mono - start_mono) >= duration_seconds:
                    logger.info("Reached configured duration (%ds); stopping scanner.", duration_seconds)
                    break
                now_ist = datetime.now(IST)
                if now_ist.hour == 23 and now_ist.minute >= 56:
                    logger.info("MCX market closed (23:56 IST); stopping scanner.")
                    break
                if now_mono - last_outcome_check >= 30.0:
                    last_outcome_check = now_mono
                    self._check_tracked_outcomes()
                time.sleep(1.0)
        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt received; shutting down.")
        finally:
            if self.tracked_signals:
                try:
                    send_telegram_alert(self._format_stats_report("🏁 MCX End-of-Session Scorecard"))
                except Exception as exc:
                    logger.warning("Failed sending end-of-session scorecard: %s", exc)
            self.stop()

    def stop(self) -> None:
        """Close the WebSocket connection cleanly."""
        self._stop_event.set()
        if self._socket is not None:
            try:
                self._socket.close_connection()
            except Exception as exc:
                logger.warning("Error closing FyersDataSocket: %s", exc)

    def build_test_snapshot(self) -> Tuple[SignalSnapshot, int]:
        """Run a full V2 diagnostic snapshot across all 4 futures + WebSocket tick verification."""
        self.seed_baselines()
        self._socket = data_ws.FyersDataSocket(
            access_token=self.ws_access_token,
            litemode=False,
            reconnect=True,
            on_connect=self._on_connect,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )
        threading.Thread(target=self._socket.connect, daemon=True).start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and self.tick_count < 4:
            time.sleep(0.25)
        ticks_received = self.tick_count
        self.stop()

        best_snapshot: Optional[SignalSnapshot] = None
        best_rank = -1.0
        for symbol, state in self.states.items():
            snap = self._build_snapshot(state)
            rank = snap.score + (snap.turnover_cr / 1000.0)
            if rank > best_rank:
                best_rank = rank
                best_snapshot = snap

        assert best_snapshot is not None
        return best_snapshot, ticks_received
