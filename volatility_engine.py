"""Professional NIFTY, Gold Mini & Silver Mini Option Engine (₹2,000-₹3,000/Day Target & Risk Guard)."""

from __future__ import annotations

import html
import logging
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Deque, Dict, List, Optional, Set, Tuple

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
CANDLE_1H_SECONDS = 3600
ATR_PERIOD = 14
ATR_EXPANSION_THRESHOLD = 1.8
VOLUME_DELTA_THRESHOLD_PCT = 25.0
SHOCK_ATR_THRESHOLD = 2.6
CONFIRMED_MIN_SCORE = 7.5
DEFAULT_COOLDOWN_SECONDS = 300
NIFTY_SPOT_SYMBOL = "NSE:NIFTY50-INDEX"
INDIA_VIX_SYMBOL = "NSE:INDIAVIX-INDEX"
DAILY_PROFIT_GOAL_INR = 2500.0
DAILY_MAX_LOSS_INR = -2800.0
DAILY_MAX_SL_COUNT = 2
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
class NiftyChainContext:
    """Live NIFTY Option Chain PCR, VIX, and Call/Put OI resistance/support walls."""

    spot_ltp: float = 0.0
    pcr: float = 1.0
    vix: float = 0.0
    vix_chg_pct: float = 0.0
    call_wall_strike: float = 0.0
    put_wall_strike: float = 0.0
    fetched_at: float = 0.0


@dataclass
class SymbolState:
    """Tracks multi-timeframe bars, order flow, key levels, OI, and cooldowns."""

    contract: MCXContract
    bars_3m: Deque[Bar] = field(default_factory=lambda: deque(maxlen=60))
    bars_15m: Deque[Bar] = field(default_factory=lambda: deque(maxlen=45))
    bars_1h: Deque[Bar] = field(default_factory=lambda: deque(maxlen=40))
    current_bar_3m: Optional[Bar] = None
    current_bar_15m: Optional[Bar] = None
    current_bar_1h: Optional[Bar] = None
    last_ltp: Optional[float] = None
    spot_ltp: Optional[float] = None
    last_vol_today: Optional[float] = None
    last_bid: float = 0.0
    last_ask: float = 0.0
    tot_buy_qty: float = 0.0
    tot_sell_qty: float = 0.0
    current_oi: float = 0.0
    baseline_oi: float = 0.0
    avg_trade_price: float = 0.0
    session_high: float = 0.0
    session_low: float = 0.0
    prev_day_high: float = 0.0
    prev_day_low: float = 0.0
    prev_day_close: float = 0.0
    last_alert_ts: float = 0.0
    last_shock_ts: float = 0.0
    last_news_trade_ts: float = 0.0


@dataclass
class OptionHealth:
    """Selected option contract with live bid-ask spread and liquidity status."""

    contract: MCXContract
    is_itm1: bool
    ltp: Optional[float]
    bid: float
    ask: float
    spread_pct: float
    volume: float
    liquidity_ok: bool
    delta_est: float


@dataclass
class TradePlan:
    """Exact option & futures Entry, SL, Target 1, Target 2 + estimated 1-Lot INR P&L."""

    entry_fut: float
    sl_fut: float
    t1_fut: float
    t2_fut: float
    opt_entry: Optional[float]
    opt_sl: Optional[float]
    opt_t1: Optional[float]
    opt_t2: Optional[float]
    lot_qty: int
    sl_inr: Optional[float]
    t1_inr: Optional[float]
    t2_inr: Optional[float]


@dataclass
class SignalSnapshot:
    """Full backend multi-technique evaluation for NIFTY, GOLDM, or SILVERM."""

    contract: MCXContract
    ltp: float
    strike_ref_price: float
    direction: str  # "CE" or "PE"
    atr_14: float
    current_tr: float
    atr_ratio: float
    volume_delta_pct: float
    obi_5_pct: float
    vwap: float
    trend_15m: str
    trend_1h: str
    rsi_15m: float
    bb_breakout: bool
    key_level_tag: str
    oi_quadrant: str
    oi_change_pct: float
    news: NewsSentiment
    option_health: OptionHealth
    trade_plan: TradePlan
    score: float
    is_confirmed: bool
    confirmation_label: str
    blocked_reason: Optional[str]
    pcr_note: str = ""


@dataclass
class TrackedSignal:
    """Tracks live outcome (T1/T2/SL) and estimated 1-lot INR P&L during the day."""

    signal_id: int
    created_ist: str
    symbol: str
    underlying: str
    direction: str
    option_symbol: str
    expiry_str: str
    entry_fut: float
    sl_fut: float
    t1_fut: float
    t2_fut: float
    sl_inr_est: float
    t1_inr_est: float
    t2_inr_est: float
    status: str = "OPEN"
    t1_announced: bool = False
    realized_inr: float = 0.0


def _compute_atr_14(bars: List[Bar]) -> float:
    if len(bars) < 2:
        return 0.0
    trs = [
        max(bars[i].high - bars[i].low, abs(bars[i].high - bars[i - 1].close), abs(bars[i].low - bars[i - 1].close))
        for i in range(1, len(bars))
    ]
    recent = trs[-ATR_PERIOD:]
    return sum(recent) / len(recent) if recent else 0.0


def _compute_ema(values: List[float], period: int) -> float:
    if not values:
        return 0.0
    alpha = 2.0 / (period + 1.0)
    ema = values[0]
    for price in values[1:]:
        ema = (price * alpha) + (ema * (1.0 - alpha))
    return ema


def _compute_trend(bars: List[Bar], current_ltp: float) -> str:
    closes = [b.close for b in bars]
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


def _compute_rsi_14(bars: List[Bar], current_ltp: float) -> float:
    closes = [b.close for b in bars[-25:]]
    if current_ltp > 0:
        closes.append(current_ltp)
    if len(closes) < 15:
        return 50.0
    gains: List[float] = []
    losses: List[float] = []
    for i in range(-14, 0):
        diff = closes[i] - closes[i - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))
    avg_gain = sum(gains) / 14.0
    avg_loss = sum(losses) / 14.0
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _check_bollinger_breakout(bars: List[Bar], current_ltp: float, direction: str) -> bool:
    closes = [b.close for b in bars[-20:]]
    if len(closes) < 20 or current_ltp <= 0:
        return False
    mean = sum(closes) / 20.0
    variance = sum((c - mean) ** 2 for c in closes) / 20.0
    std = math.sqrt(variance)
    upper = mean + 1.8 * std
    lower = mean - 1.8 * std
    return current_ltp >= upper if direction == "CE" else current_ltp <= lower


def _compute_5level_obi(depth_payload: dict, fallback_buy: float = 0.0, fallback_sell: float = 0.0) -> float:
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
    if abs(oi_chg_pct) < 0.25:
        return "Neutral OI"
    if price_chg >= 0 and oi_chg_pct > 0:
        return "Long Buildup"
    if price_chg >= 0 and oi_chg_pct < 0:
        return "Short Covering"
    if price_chg < 0 and oi_chg_pct > 0:
        return "Short Buildup"
    return "Long Unwinding"


def _round_tick(price: float, tick_size: float) -> float:
    if tick_size <= 0:
        return round(price, 2)
    return round(round(price / tick_size) * tick_size, 2)


def _is_market_window(underlying: str, for_trade: bool, now_ist: Optional[datetime] = None) -> Tuple[bool, str]:
    """Check whether `underlying` is currently inside its active exchange / safe entry hours."""
    now = now_ist or datetime.now(IST)
    if now.weekday() >= 5:
        return False, "Weekend market closed"
    hhmm = now.hour * 60 + now.minute

    if underlying == "NIFTY":
        if hhmm < 9 * 60 + 15 or hhmm > 15 * 60 + 30:
            return False, "NSE NIFTY closed (hours 09:15-15:30 IST)"
        if for_trade:
            if hhmm < 9 * 60 + 20:
                return False, "Waiting for 09:20 IST opening settle"
            if hhmm >= 15 * 60 + 10:
                return False, "Late NSE close window (after 15:10 IST)"
        return True, ""

    # MCX GOLDM / SILVERM
    if hhmm < 9 * 60 or hhmm > 23 * 60 + 55:
        return False, "MCX closed (hours 09:00-23:55 IST)"
    if for_trade and hhmm >= 23 * 60 + 10:
        return False, "Late-night MCX close window (after 23:10 IST)"
    return True, ""


def _call_gemini(prompt: str, fallback_text: str, api_key: Optional[str]) -> Tuple[str, str]:
    """Call strongest available Gemini model with low-latency config and cascading fallbacks."""
    if not api_key:
        return fallback_text, "rule-engine"

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=15000))
    fast_cfg = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_budget=0))
    for model_name in GEMINI_MODELS:
        try:
            kwargs = {"model": model_name, "contents": prompt}
            if "lite" not in model_name:
                kwargs["config"] = fast_cfg
            response = client.models.generate_content(**kwargs)
            text = (response.text or "").strip()
            if text:
                return text, model_name
        except Exception as exc:
            logger.warning("Gemini model %s failed (%s); trying next fallback.", model_name, exc)
    return fallback_text, "rule-engine"


def summarize_trade_why(sig: SignalSnapshot, api_key: Optional[str]) -> str:
    """Return a single crisp plain-English reason combining chart, OI, PCR, and news."""
    news_part = f"{sig.news.bias.title()} news" if sig.news.bias != "NEUTRAL" else "neutral news"
    fallback = (
        f"15m {sig.trend_15m} & 1H {sig.trend_1h} trend aligned with {sig.oi_quadrant}"
        f"{', ' + sig.pcr_note if sig.pcr_note else ''}, and {news_part}."
    )
    prompt = (
        "Write ONE short, ultra-simple plain-English sentence (max 22 words, no jargon dump, no numbers list) "
        "explaining why this trade setup makes sense for a ₹2,000-₹3,000/day disciplined trader:\n"
        f"- Instrument: {sig.contract.underlying} {sig.direction} ({sig.confirmation_label})\n"
        f"- 15m/1H Trend: {sig.trend_15m}/{sig.trend_1h} | VWAP aligned | RSI {sig.rsi_15m:.0f} | Level: {sig.key_level_tag}\n"
        f"- OI: {sig.oi_quadrant} {sig.pcr_note} | News: {sig.news.bias} — {sig.news.top_headline}"
    )
    text, _ = _call_gemini(prompt, fallback, api_key)
    return text


def send_telegram_alert(message: str, bot_token: Optional[str] = None, chat_id: Optional[str] = None) -> dict:
    """Send an HTML-formatted message to Telegram with transient connection retries."""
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


def format_exact_call_message(sig: SignalSnapshot, why_text: str, is_test: bool = False) -> str:
    """Ultra-clean Telegram message: exact Call/Put, Expiry, Entry/SL/T1/T2 with 1-Lot INR P&L."""
    opt = sig.option_health
    tp = sig.trade_plan
    badge = "🧪 [TEST] " if is_test else ""
    emoji = "🟢" if sig.direction == "CE" else "🔴"
    action = "BUY CALL (CE)" if sig.direction == "CE" else "BUY PUT (PE)"
    expiry_str = opt.contract.expiry_date.strftime("%d %b %Y")
    strike_label = "1-Step ITM" if opt.is_itm1 else "ATM"

    if not sig.is_confirmed and not is_test:
        status_line = f"⏸️ <b>{sig.contract.underlying} — NO CONFIRMED TRADE RIGHT NOW</b>"
        extra = f"<i>Reason: {html.escape(sig.blocked_reason or 'Waiting for full chart + news alignment')}</i>\n"
    else:
        status_line = f"{badge}{emoji} <b>{sig.contract.underlying} — {action}</b> [{sig.confirmation_label}]"
        extra = ""

    entry_opt = f"~₹{tp.opt_entry:,.1f} <i>(1 Lot = {tp.lot_qty})</i>" if tp.opt_entry is not None else "Check Market"
    sl_pnl = f"-₹{abs(tp.sl_inr):,.0f}" if tp.sl_inr is not None else ""
    t1_pnl = f"+₹{tp.t1_inr:,.0f}" if tp.t1_inr is not None else ""
    t2_pnl = f"+₹{tp.t2_inr:,.0f}" if tp.t2_inr is not None else ""

    sl_opt = f"₹{tp.opt_sl:,.1f} ({sl_pnl} | Fut {tp.sl_fut:g})" if tp.opt_sl is not None else f"Fut {tp.sl_fut:g}"
    t1_opt = f"₹{tp.opt_t1:,.1f} ({t1_pnl} | Fut {tp.t1_fut:g})" if tp.opt_t1 is not None else f"Fut {tp.t1_fut:g}"
    t2_opt = f"₹{tp.opt_t2:,.1f} ({t2_pnl} | Fut {tp.t2_fut:g})" if tp.opt_t2 is not None else f"Fut {tp.t2_fut:g}"

    news_line = (
        f"\n📰 <b>News ({sig.news.bias}):</b> <i>{html.escape(sig.news.top_headline[:110])}</i>"
        if sig.news.top_headline and "No fresh" not in sig.news.top_headline
        else ""
    )

    return (
        f"{status_line}\n"
        f"{extra}"
        f"📌 <b>Contract:</b> <code>{opt.contract.symbol}</code>\n"
        f"📅 <b>Expiry:</b> <b>{expiry_str}</b> | Strike: <b>{opt.contract.strike:g} {sig.direction}</b> ({strike_label})\n\n"
        f"💰 <b>Entry:</b> {entry_opt}\n"
        f"🛑 <b>Stop-Loss:</b> {sl_opt}\n"
        f"🎯 <b>Target 1:</b> {t1_opt} <i>(Book 50% / Lock Goal)</i>\n"
        f"🎯 <b>Target 2:</b> {t2_opt}\n\n"
        f"💡 <b>Why:</b> {html.escape(why_text)}"
        f"{news_line}"
    )


class VolatilityEngine:
    """Backend multi-technique analyzer for NIFTY, GOLDM & SILVERM with ₹2,000-₹3,000/day risk guard."""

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
        self._seen_urgent_news: Set[str] = set()
        self._sent_daily_slots: Set[str] = set()
        self._nifty_chain = NiftyChainContext()
        self._daily_realized_inr: float = 0.0
        self._daily_sl_count: int = 0
        self._daily_goal_paused: bool = False
        self._daily_guard_date: str = datetime.now(IST).strftime("%Y-%m-%d")

    def _reset_daily_guard_if_new_day(self) -> None:
        today = datetime.now(IST).strftime("%Y-%m-%d")
        if today != self._daily_guard_date:
            self._daily_guard_date = today
            self._daily_realized_inr = 0.0
            self._daily_sl_count = 0
            self._daily_goal_paused = False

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

    def _refresh_nifty_chain(self, force: bool = False) -> NiftyChainContext:
        now = time.monotonic()
        if not force and (now - self._nifty_chain.fetched_at) < 120.0 and self._nifty_chain.spot_ltp > 0:
            return self._nifty_chain
        try:
            resp = self.fyers.optionchain({"symbol": NIFTY_SPOT_SYMBOL, "strikecount": 6, "timestamp": ""})
            data = resp.get("data") or {}
            call_oi = float(data.get("callOi", 0) or 0)
            put_oi = float(data.get("putOi", 0) or 0)
            pcr = (put_oi / call_oi) if call_oi > 0 else 1.0
            vix_d = data.get("indiavixData") or {}
            vix = float(vix_d.get("ltp", 0) or 0)
            vix_chg_pct = float(vix_d.get("ltpchp", 0) or 0)

            spot_ltp = self._nifty_chain.spot_ltp
            max_call_oi = -1.0
            max_put_oi = -1.0
            call_wall = 0.0
            put_wall = 0.0
            for item in data.get("optionsChain") or []:
                otype = item.get("option_type")
                if item.get("symbol") == NIFTY_SPOT_SYMBOL:
                    spot_ltp = float(item.get("ltp", 0) or spot_ltp or 0)
                elif otype == "CE":
                    oi_val = float(item.get("oi", 0) or 0)
                    if oi_val > max_call_oi:
                        max_call_oi = oi_val
                        call_wall = float(item.get("strike_price", 0) or 0)
                elif otype == "PE":
                    oi_val = float(item.get("oi", 0) or 0)
                    if oi_val > max_put_oi:
                        max_put_oi = oi_val
                        put_wall = float(item.get("strike_price", 0) or 0)

            self._nifty_chain = NiftyChainContext(
                spot_ltp=spot_ltp,
                pcr=pcr,
                vix=vix,
                vix_chg_pct=vix_chg_pct,
                call_wall_strike=call_wall,
                put_wall_strike=put_wall,
                fetched_at=now,
            )
            nifty_fut = self.futures_map.get("NIFTY")
            if nifty_fut and nifty_fut.symbol in self.states and spot_ltp > 0:
                self.states[nifty_fut.symbol].spot_ltp = spot_ltp
        except Exception as exc:
            logger.warning("NIFTY optionchain fetch failed: %s", exc)
        return self._nifty_chain

    def seed_baselines(self) -> None:
        """Seed 3m, 15m, 1h, and Daily candles + depth/OI for NIFTY, GOLDM, and SILVERM."""
        self._refresh_nifty_chain(force=True)
        for symbol, state in self.states.items():
            for res, days, target_dq, max_bars in (
                ("3", 4, state.bars_3m, 45),
                ("15", 7, state.bars_15m, 35),
                ("60", 14, state.bars_1h, 30),
            ):
                candles = self._fetch_history_paced(symbol, res, days_back=days)
                for c in candles[-max_bars:]:
                    target_dq.append(Bar(int(c[0]), float(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5])))
                time.sleep(0.35)

            if state.bars_3m:
                state.last_ltp = state.bars_3m[-1].close

            cd = self._fetch_history_paced(symbol, "D", days_back=10)
            if len(cd) >= 2:
                prev_day = cd[-2]
                state.prev_day_high = float(prev_day[2])
                state.prev_day_low = float(prev_day[3])
                state.prev_day_close = float(prev_day[4])
            elif len(cd) == 1:
                state.prev_day_close = float(cd[0][4])
            time.sleep(0.35)

            depth_resp = self._fetch_depth(symbol)
            if depth_resp:
                state.current_oi = float(depth_resp.get("oi", 0) or 0)
                state.baseline_oi = float(depth_resp.get("pdoi", 0) or state.current_oi or 0)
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
                "Seeded %s: 3m=%d (ATR14=%.1f), 15m=%s, 1H=%s, PDH=%.1f PDL=%.1f",
                symbol,
                len(state.bars_3m),
                _compute_atr_14(list(state.bars_3m)),
                _compute_trend(list(state.bars_15m), state.last_ltp or 0),
                _compute_trend(list(state.bars_1h), state.last_ltp or 0),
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

    def _select_best_option(self, underlying: str, ref_price: float, direction: str) -> OptionHealth:
        """Select ATM normally, switching to 1-Step ITM when <= 5 trading days remain or spread is wide."""
        atm, itm1 = self.resolver.resolve_option_candidates(underlying, ref_price, direction)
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
            return OptionHealth(
                contract=contract,
                is_itm1=is_itm,
                ltp=opt_ltp,
                bid=bid,
                ask=ask,
                spread_pct=spread_pct,
                volume=vol,
                liquidity_ok=(spread_pct <= 2.5 and vol >= 10),
                delta_est=0.60 if is_itm else 0.50,
            )

        atm_h = build_health(atm, is_itm=False)
        itm_h = build_health(itm1, is_itm=True) if itm1.symbol != atm.symbol else atm_h
        days_left = trading_days_remaining(atm.expiry_date)

        if itm1.symbol != atm.symbol:
            if days_left <= 5 and itm_h.liquidity_ok:
                return itm_h
            if not atm_h.liquidity_ok and itm_h.spread_pct < atm_h.spread_pct and itm_h.volume > 0:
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
        """Size SL/T1/T2 cleanly around 1-lot ₹2,000-₹3,000 daily profit target & controlled risk."""
        lot_qty = max(1, opt.contract.lot_multiplier)
        atr_safe = atr_14 if atr_14 > 0 else max(tick_size * 5.0, ltp * 0.002)

        # Ensure risk unit is realistic for both NIFTY (spot/fut pts) and MCX
        if direction == "CE":
            sl_fut = _round_tick(min(bar.low, ltp - atr_safe * 1.15), tick_size)
            risk_fut = max(ltp - sl_fut, atr_safe * 0.9)
        else:
            sl_fut = _round_tick(max(bar.high, ltp + atr_safe * 1.15), tick_size)
            risk_fut = max(sl_fut - ltp, atr_safe * 0.9)

        # Calibrate T1 (~₹2,000/lot where achievable within 2.5R) & T2 (~₹3,000/lot)
        opt_tick = opt.contract.tick_size or 0.05
        opt_risk_raw = risk_fut * opt.delta_est
        goal_t1_pts = 2100.0 / lot_qty
        goal_t2_pts = 3000.0 / lot_qty

        t1_opt_pts = min(max(opt_risk_raw * 1.5, goal_t1_pts), opt_risk_raw * 2.5)
        t2_opt_pts = min(max(opt_risk_raw * 2.3, goal_t2_pts), opt_risk_raw * 3.5)

        t1_fut_move = t1_opt_pts / opt.delta_est
        t2_fut_move = t2_opt_pts / opt.delta_est
        if direction == "CE":
            t1_fut = _round_tick(ltp + t1_fut_move, tick_size)
            t2_fut = _round_tick(ltp + t2_fut_move, tick_size)
        else:
            t1_fut = _round_tick(ltp - t1_fut_move, tick_size)
            t2_fut = _round_tick(ltp - t2_fut_move, tick_size)

        if opt.ltp is not None and opt.ltp > 0:
            opt_entry = opt.ltp
            opt_sl = max(opt_tick, _round_tick(opt.ltp - opt_risk_raw, opt_tick))
            opt_t1 = _round_tick(opt.ltp + t1_opt_pts, opt_tick)
            opt_t2 = _round_tick(opt.ltp + t2_opt_pts, opt_tick)
            sl_inr = (opt_sl - opt_entry) * lot_qty
            t1_inr = (opt_t1 - opt_entry) * lot_qty
            t2_inr = (opt_t2 - opt_entry) * lot_qty
        else:
            opt_entry = opt_sl = opt_t1 = opt_t2 = None
            sl_inr = -risk_fut * opt.delta_est * lot_qty
            t1_inr = t1_opt_pts * lot_qty
            t2_inr = t2_opt_pts * lot_qty

        return TradePlan(
            entry_fut=_round_tick(ltp, tick_size),
            sl_fut=sl_fut,
            t1_fut=t1_fut,
            t2_fut=t2_fut,
            opt_entry=opt_entry,
            opt_sl=opt_sl,
            opt_t1=opt_t1,
            opt_t2=opt_t2,
            lot_qty=lot_qty,
            sl_inr=sl_inr,
            t1_inr=t1_inr,
            t2_inr=t2_inr,
        )

    def _evaluate_confluence(
        self,
        underlying: str,
        direction: str,
        ref_price: float,
        atr_ratio: float,
        vol_delta_pct: float,
        obi_5_pct: float,
        vwap_aligned: bool,
        trend_15m: str,
        trend_1h: str,
        rsi_15m: float,
        bb_breakout: bool,
        key_level_tag: str,
        oi_quadrant: str,
        news: NewsSentiment,
        opt: OptionHealth,
        nifty_ctx: Optional[NiftyChainContext] = None,
    ) -> Tuple[float, bool, str, Optional[str], str]:
        """Run full backend scoring & strict confirmation gating for NIFTY, GOLDM & SILVERM."""
        mkt_ok, mkt_reason = _is_market_window(underlying, for_trade=True)
        score = 0.0
        pcr_note = ""

        # 1. Volatility + Order Flow (up to 2.5)
        if atr_ratio >= ATR_EXPANSION_THRESHOLD and abs(vol_delta_pct) >= VOLUME_DELTA_THRESHOLD_PCT:
            score += 2.5
        elif atr_ratio >= 1.3 and abs(vol_delta_pct) >= 15.0:
            score += 1.5

        # 2. 5-Level OBI (up to 1.0)
        if (direction == "CE" and obi_5_pct >= 10.0) or (direction == "PE" and obi_5_pct <= -10.0):
            score += 1.0
        elif (direction == "CE" and obi_5_pct > 0) or (direction == "PE" and obi_5_pct < 0):
            score += 0.5

        # 3. Multi-Timeframe Trend + VWAP + Bollinger + RSI exhaustion guard (up to 3.5)
        if vwap_aligned:
            score += 1.0
        if (direction == "CE" and trend_15m == "UP") or (direction == "PE" and trend_15m == "DOWN"):
            score += 1.0
        if (direction == "CE" and trend_1h == "UP") or (direction == "PE" and trend_1h == "DOWN"):
            score += 1.0
        if bb_breakout:
            score += 0.5
        if (direction == "CE" and rsi_15m > 76.0) or (direction == "PE" and rsi_15m < 24.0):
            score -= 1.0

        # 4. OI Quadrant + Key Level (up to 2.0)
        if (direction == "CE" and oi_quadrant == "Long Buildup") or (
            direction == "PE" and oi_quadrant == "Short Buildup"
        ):
            score += 1.0
        elif (direction == "CE" and oi_quadrant == "Short Covering") or (
            direction == "PE" and oi_quadrant == "Long Unwinding"
        ):
            score += 0.5

        if (direction == "CE" and ("High" in key_level_tag or "PDH" in key_level_tag)) or (
            direction == "PE" and ("Low" in key_level_tag or "PDL" in key_level_tag)
        ):
            score += 1.0

        # 5. NIFTY-specific Option Chain PCR, OI Wall & India VIX check
        wall_blocked = False
        if underlying == "NIFTY" and nifty_ctx is not None and nifty_ctx.spot_ltp > 0:
            pcr_note = f"PCR {nifty_ctx.pcr:.2f}, VIX {nifty_ctx.vix:.1f}"
            if (direction == "PE" and nifty_ctx.pcr <= 0.85) or (direction == "CE" and nifty_ctx.pcr >= 1.15):
                score += 1.0
            elif (direction == "PE" and nifty_ctx.pcr >= 1.30) or (direction == "CE" and nifty_ctx.pcr <= 0.65):
                score -= 1.0

            if nifty_ctx.vix_chg_pct >= 1.5:
                score += 0.5
            elif nifty_ctx.vix > 0 and nifty_ctx.vix < 11.5 and nifty_ctx.vix_chg_pct < -2.0:
                score -= 0.5

            # Avoid buying right into strong option-writer OI wall
            if direction == "CE" and nifty_ctx.call_wall_strike > ref_price:
                if (nifty_ctx.call_wall_strike - ref_price) / ref_price <= 0.0020:
                    score -= 1.5
                    wall_blocked = True
            elif direction == "PE" and nifty_ctx.put_wall_strike > 0 and nifty_ctx.put_wall_strike < ref_price:
                if (ref_price - nifty_ctx.put_wall_strike) / ref_price <= 0.0020:
                    score -= 1.5
                    wall_blocked = True

        # 6. News Sentiment
        news_aligned = (direction == "CE" and news.bias == "BULLISH") or (
            direction == "PE" and news.bias == "BEARISH"
        )
        news_opposed = (direction == "CE" and news.bias == "BEARISH") or (
            direction == "PE" and news.bias == "BULLISH"
        )
        if news_aligned:
            score += 1.0
        elif news_opposed:
            score -= 1.5

        # 7. Prime session bonus
        now_ist = datetime.now(IST)
        hhmm = now_ist.hour * 60 + now_ist.minute
        if underlying == "NIFTY" and (9 * 60 + 25 <= hhmm <= 11 * 60 + 30 or 13 * 60 + 30 <= hhmm <= 15 * 60 + 5):
            score += 0.5
        elif underlying in ("GOLDM", "SILVERM") and 18 * 60 <= hhmm <= 22 * 60 + 30:
            score += 0.5

        score = max(0.0, min(10.0, round(score, 1)))

        blocked_reason: Optional[str] = None
        if not mkt_ok:
            blocked_reason = mkt_reason
        elif news_opposed:
            blocked_reason = f"News ({news.bias}) opposes {direction} setup"
        elif wall_blocked:
            blocked_reason = f"Too close to NIFTY OI {'Call' if direction == 'CE' else 'Put'} resistance wall"
        elif not opt.liquidity_ok:
            blocked_reason = f"Option spread too wide ({opt.spread_pct:.2f}%)"
        elif score < CONFIRMED_MIN_SCORE:
            blocked_reason = f"Confluence score {score:.1f}/10 below {CONFIRMED_MIN_SCORE:.1f} threshold"

        is_confirmed = blocked_reason is None
        if is_confirmed and news_aligned and news.is_confirmed_news:
            label = "CONFIRMED NEWS + CHART"
        elif is_confirmed:
            label = "CONFIRMED SETUP"
        else:
            label = "WAIT"

        return score, is_confirmed, label, blocked_reason, pcr_note

    def _build_snapshot(self, state: SymbolState, direction_override: Optional[str] = None) -> SignalSnapshot:
        with self._lock:
            b3 = list(state.bars_3m)
            b15 = list(state.bars_15m)
            b1h = list(state.bars_1h)
            cur_3m = state.current_bar_3m
            last_ltp = state.last_ltp
            spot_cached = state.spot_ltp
            avg_tp = state.avg_trade_price
            oi_cached = state.current_oi
            base_oi_cached = state.baseline_oi
            tot_buy = state.tot_buy_qty
            tot_sell = state.tot_sell_qty
            pdh = state.prev_day_high
            pdl = state.prev_day_low
            pdc = state.prev_day_close
            sess_high = state.session_high
            sess_low = state.session_low

        bar = cur_3m or (b3[-1] if b3 else Bar(0, last_ltp or 0, last_ltp or 0, last_ltp or 0, last_ltp or 0))
        atr_14 = _compute_atr_14(b3)
        prev_c3 = b3[-1].close if b3 else bar.open
        current_tr = max(bar.high - bar.low, abs(bar.high - prev_c3), abs(bar.low - prev_c3))
        atr_ratio = (current_tr / atr_14) if atr_14 > 0 else 1.0

        tot_dv = bar.buy_volume + bar.sell_volume
        vol_delta_pct = ((bar.buy_volume - bar.sell_volume) / tot_dv * 100.0) if tot_dv > 0 else 0.0

        depth_data = self._fetch_depth(state.contract.symbol)
        obi_5 = _compute_5level_obi(depth_data, fallback_buy=tot_buy, fallback_sell=tot_sell)
        ltp = float(depth_data.get("ltp", 0) or last_ltp or bar.close)
        vwap = float(depth_data.get("atp", 0) or avg_tp or ltp)

        oi = float(depth_data.get("oi", 0) or oi_cached or 0)
        base_oi = float(depth_data.get("pdoi", 0) or base_oi_cached or oi or 0)
        oi_change_pct = ((oi - base_oi) / base_oi * 100.0) if base_oi > 0 else 0.0

        sess_high = max(sess_high, float(depth_data.get("h", 0) or 0), ltp)
        sl_raw = float(depth_data.get("l", 0) or 0)
        if sl_raw > 0:
            sess_low = sl_raw if sess_low <= 0 else min(sess_low, sl_raw)

        nifty_ctx: Optional[NiftyChainContext] = None
        strike_ref = ltp
        if state.contract.underlying == "NIFTY":
            nifty_ctx = self._refresh_nifty_chain()
            strike_ref = float(spot_cached or nifty_ctx.spot_ltp or ltp)

        trend_15m = _compute_trend(b15, ltp)
        trend_1h = _compute_trend(b1h, ltp)
        rsi_15m = _compute_rsi_14(b15, ltp)
        oi_quadrant = _classify_oi_quadrant(ltp - (pdc if pdc > 0 else bar.open), oi_change_pct)
        news = self.news_fetcher.get_sentiment(state.contract.underlying)

        direction = direction_override
        if direction is None:
            ce_bias = (
                (2.0 if vol_delta_pct >= 15.0 else (1.0 if vol_delta_pct >= 5.0 else 0.0))
                + (1.5 if ltp >= vwap else 0.0)
                + (1.5 if trend_15m == "UP" else 0.0)
                + (1.0 if trend_1h == "UP" else 0.0)
                + (1.0 if obi_5 >= 8.0 else 0.0)
                + (1.0 if news.bias == "BULLISH" else 0.0)
                + (1.0 if oi_quadrant in ("Long Buildup", "Short Covering") else 0.0)
            )
            pe_bias = (
                (2.0 if vol_delta_pct <= -15.0 else (1.0 if vol_delta_pct <= -5.0 else 0.0))
                + (1.5 if ltp < vwap else 0.0)
                + (1.5 if trend_15m == "DOWN" else 0.0)
                + (1.0 if trend_1h == "DOWN" else 0.0)
                + (1.0 if obi_5 <= -8.0 else 0.0)
                + (1.0 if news.bias == "BEARISH" else 0.0)
                + (1.0 if oi_quadrant in ("Short Buildup", "Long Unwinding") else 0.0)
            )
            direction = "CE" if ce_bias >= pe_bias else "PE"

        vwap_aligned = (direction == "CE" and ltp >= vwap) or (direction == "PE" and ltp <= vwap)
        bb_breakout = _check_bollinger_breakout(b15, ltp, direction)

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

        opt_health = self._select_best_option(state.contract.underlying, strike_ref, direction)
        trade_plan = self._compute_trade_plan(ltp, direction, bar, atr_14, state.contract.tick_size, opt_health)
        score, is_confirmed, conf_label, blocked_reason, pcr_note = self._evaluate_confluence(
            underlying=state.contract.underlying,
            direction=direction,
            ref_price=strike_ref,
            atr_ratio=atr_ratio,
            vol_delta_pct=vol_delta_pct,
            obi_5_pct=obi_5,
            vwap_aligned=vwap_aligned,
            trend_15m=trend_15m,
            trend_1h=trend_1h,
            rsi_15m=rsi_15m,
            bb_breakout=bb_breakout,
            key_level_tag=key_level_tag,
            oi_quadrant=oi_quadrant,
            news=news,
            opt=opt_health,
            nifty_ctx=nifty_ctx,
        )

        return SignalSnapshot(
            contract=state.contract,
            ltp=ltp,
            strike_ref_price=strike_ref,
            direction=direction,
            atr_14=atr_14,
            current_tr=current_tr,
            atr_ratio=atr_ratio,
            volume_delta_pct=vol_delta_pct,
            obi_5_pct=obi_5,
            vwap=vwap,
            trend_15m=trend_15m,
            trend_1h=trend_1h,
            rsi_15m=rsi_15m,
            bb_breakout=bb_breakout,
            key_level_tag=key_level_tag,
            oi_quadrant=oi_quadrant,
            oi_change_pct=oi_change_pct,
            news=news,
            option_health=opt_health,
            trade_plan=trade_plan,
            score=score,
            is_confirmed=is_confirmed,
            confirmation_label=conf_label,
            blocked_reason=blocked_reason,
            pcr_note=pcr_note,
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

    def _update_bar_deque(
        self,
        deque_bars: Deque[Bar],
        cur_bar: Optional[Bar],
        bucket_ts: int,
        ltp: float,
        vol_dv: float,
        buy_dv: float,
        sell_dv: float,
    ) -> Bar:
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
        if not sig.is_confirmed:
            return
        tp = sig.trade_plan
        with self._lock:
            self.tracked_signals.append(
                TrackedSignal(
                    signal_id=self._next_signal_id,
                    created_ist=datetime.now(IST).strftime("%H:%M"),
                    symbol=sig.contract.symbol,
                    underlying=sig.contract.underlying,
                    direction=sig.direction,
                    option_symbol=sig.option_health.contract.symbol,
                    expiry_str=sig.option_health.contract.expiry_date.strftime("%d %b %Y"),
                    entry_fut=tp.entry_fut,
                    sl_fut=tp.sl_fut,
                    t1_fut=tp.t1_fut,
                    t2_fut=tp.t2_fut,
                    sl_inr_est=tp.sl_inr or -1400.0,
                    t1_inr_est=tp.t1_inr or 2100.0,
                    t2_inr_est=tp.t2_inr or 3000.0,
                )
            )
            self._next_signal_id += 1

    def _emit_confirmed_trade(self, sig: SignalSnapshot) -> None:
        self._reset_daily_guard_if_new_day()
        if self._daily_goal_paused:
            logger.info("Daily profit/loss guard active; skipped auto alert for %s", sig.contract.symbol)
            return
        why_text = summarize_trade_why(sig, self.gemini_api_key)
        send_telegram_alert(format_exact_call_message(sig, why_text, is_test=False))
        self._record_signal(sig)
        logger.info(
            "Sent CONFIRMED %s for %s (%s, exp %s, score %.1f)",
            sig.direction,
            sig.option_health.contract.symbol,
            sig.confirmation_label,
            sig.option_health.contract.expiry_date,
            sig.score,
        )

    def _check_tracked_outcomes(self) -> None:
        self._reset_daily_guard_if_new_day()
        updates: List[str] = []
        guard_notice: Optional[str] = None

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
                    add_inr = (ts.t2_inr_est - ts.realized_inr)
                    ts.realized_inr = ts.t2_inr_est
                    self._daily_realized_inr += add_inr
                    updates.append(
                        f"🏆 <b>TARGET 2 HIT — {ts.underlying} {ts.direction}</b>\n"
                        f"<code>{ts.option_symbol}</code> (Exp {ts.expiry_str})\n"
                        f"Est. Profit: <b>+₹{ts.t2_inr_est:,.0f} / lot</b> — Book full profit! ✅"
                    )
                elif hit_t1 and not ts.t1_announced:
                    ts.status = "T1_HIT"
                    ts.t1_announced = True
                    ts.realized_inr = ts.t1_inr_est * 0.5  # 50% booked; remaining 50% SL moved to cost
                    self._daily_realized_inr += ts.realized_inr
                    updates.append(
                        f"🎯 <b>TARGET 1 HIT — {ts.underlying} {ts.direction}</b>\n"
                        f"<code>{ts.option_symbol}</code> (Exp {ts.expiry_str})\n"
                        f"Book 50% (~+₹{ts.t1_inr_est:,.0f}/lot pace) &amp; move Stop-Loss to Entry (Fut <b>{ts.entry_fut:g}</b>)!"
                    )
                elif hit_sl and not ts.t1_announced:
                    ts.status = "SL_HIT"
                    ts.realized_inr = ts.sl_inr_est
                    self._daily_realized_inr += ts.sl_inr_est
                    self._daily_sl_count += 1
                    updates.append(
                        f"🛑 <b>STOP-LOSS HIT — {ts.underlying} {ts.direction}</b>\n"
                        f"<code>{ts.option_symbol}</code> — Exit cleanly (-₹{abs(ts.sl_inr_est):,.0f}/lot)."
                    )

            if not self._daily_goal_paused:
                if self._daily_realized_inr >= DAILY_PROFIT_GOAL_INR:
                    self._daily_goal_paused = True
                    guard_notice = (
                        f"🏆 <b>DAILY TARGET REACHED (~+₹{self._daily_realized_inr:,.0f} / lot)!</b>\n"
                        f"Your ₹2,000–₹3,000 daily profit goal is done. Auto-alerts paused for today — protect your profits!"
                    )
                elif self._daily_sl_count >= DAILY_MAX_SL_COUNT or self._daily_realized_inr <= DAILY_MAX_LOSS_INR:
                    self._daily_goal_paused = True
                    guard_notice = (
                        f"🛑 <b>DAILY RISK LIMIT REACHED ({self._daily_sl_count} SLs / ₹{self._daily_realized_inr:,.0f}/lot)</b>\n"
                        f"Auto-alerts paused today to protect capital. Tomorrow is another day!"
                    )

        for msg in updates:
            try:
                send_telegram_alert(msg)
            except Exception as exc:
                logger.warning("Failed sending outcome update: %s", exc)
        if guard_notice:
            try:
                send_telegram_alert(guard_notice)
            except Exception as exc:
                logger.warning("Failed sending daily guard notice: %s", exc)

    def _check_serious_alerts_and_news_trades(self) -> None:
        """Send proactive warnings on breaking macro news / shocks and confirmed-news trades."""
        self._reset_daily_guard_if_new_day()
        now_mono = time.monotonic()

        for symbol, state in self.states.items():
            mkt_open, _ = _is_market_window(state.contract.underlying, for_trade=False)
            if not mkt_open:
                continue

            ns = self.news_fetcher.get_sentiment(state.contract.underlying)
            if ns.urgent_headline and ns.urgent_headline not in self._seen_urgent_news:
                self._seen_urgent_news.add(ns.urgent_headline)
                impact_prompt = (
                    "Write ONE short, clear sentence (under 25 words) telling a Nifty/Gold/Silver options trader "
                    "what this breaking news means right now:\n"
                    f"Instrument: {state.contract.underlying} | Bias: {ns.bias} | Headline: {ns.urgent_headline}"
                )
                fallback = f"{ns.bias.title()} catalyst detected for {state.contract.underlying}; expect sharp volatility."
                impact_txt, _ = _call_gemini(impact_prompt, fallback, self.gemini_api_key)
                try:
                    send_telegram_alert(
                        f"⚠️ <b>SERIOUS MARKET ALERT — {state.contract.underlying}</b>\n"
                        f"📰 <i>{html.escape(ns.urgent_headline)}</i>\n"
                        f"💡 <b>Impact:</b> {html.escape(impact_txt)}"
                    )
                except Exception as exc:
                    logger.warning("Failed sending urgent news alert: %s", exc)

            with self._lock:
                ltp = state.last_ltp
                b15 = list(state.bars_15m)
            shock_pct_thresh = 0.60 if state.contract.underlying == "NIFTY" else 0.90
            if ltp and b15 and (now_mono - state.last_shock_ts) >= 900:
                ref_open = b15[-1].open
                pct_15m = ((ltp - ref_open) / ref_open * 100.0) if ref_open > 0 else 0.0
                if abs(pct_15m) >= shock_pct_thresh:
                    state.last_shock_ts = now_mono
                    move_word = "spiked" if pct_15m > 0 else "dropped"
                    try:
                        send_telegram_alert(
                            f"⚠️ <b>SUDDEN MOVE WARNING — {state.contract.underlying}</b>\n"
                            f"Price {move_word} <b>{pct_15m:+.2f}%</b> suddenly (now {ltp:g}). "
                            f"Wait for confirmed signal or protect open positions."
                        )
                    except Exception as exc:
                        logger.warning("Failed sending sudden move warning: %s", exc)

            if not self._daily_goal_paused and ns.is_confirmed_news and (now_mono - state.last_news_trade_ts) >= 1800:
                expected_dir = "CE" if ns.bias == "BULLISH" else "PE"
                snap = self._build_snapshot(state, direction_override=expected_dir)
                if snap.is_confirmed and (now_mono - state.last_alert_ts) >= self.cooldown_seconds:
                    state.last_news_trade_ts = now_mono
                    state.last_alert_ts = now_mono
                    try:
                        self._emit_confirmed_trade(snap)
                    except Exception as exc:
                        logger.warning("Failed sending confirmed news trade: %s", exc)

    def _build_daily_update_message(self, label: str) -> str:
        now_ist = datetime.now(IST).strftime("%d %b %Y %H:%M IST")
        lines = [f"📅 <b>{html.escape(label)} — NIFTY, Gold &amp; Silver</b> ({now_ist})\n"]
        llm_notes: List[str] = []

        for und, contract in self.futures_map.items():
            state = self.states[contract.symbol]
            snap = self._build_snapshot(state)
            opt = snap.option_health
            pcr_txt = f" | {snap.pcr_note}" if snap.pcr_note else ""
            lines.append(
                f"• <b>{und}</b> ({snap.strike_ref_price:,.0f} | 15m {snap.trend_15m} | 1H {snap.trend_1h} | {snap.oi_quadrant}{pcr_txt})\n"
                f"  Levels: High <b>{state.prev_day_high:,.0f}</b> / Low <b>{state.prev_day_low:,.0f}</b> | News: <b>{snap.news.bias}</b>\n"
                f"  Watch Option: <code>{opt.contract.symbol}</code> (Exp {opt.contract.expiry_date.strftime('%d %b %Y')})"
            )
            llm_notes.append(
                f"{und}: Price={snap.strike_ref_price:g}, 15m={snap.trend_15m}, 1H={snap.trend_1h}, "
                f"OI={snap.oi_quadrant} {snap.pcr_note}, PDH={state.prev_day_high:g}, PDL={state.prev_day_low:g}, "
                f"News={snap.news.bias} ({snap.news.top_headline})"
            )

        with self._lock:
            total = len(self.tracked_signals)
            wins = sum(1 for x in self.tracked_signals if x.status in ("T1_HIT", "T2_HIT"))
            sl = sum(1 for x in self.tracked_signals if x.status == "SL_HIT")
            pnl = self._daily_realized_inr
        if total > 0:
            lines.append(f"\n📊 <b>Today's Trades:</b> {total} | Wins: {wins} | SL: {sl} | Est. P&amp;L/Lot: <b>₹{pnl:+,.0f}</b>")

        prompt = (
            "Write 2 short plain-English sentences (max 45 words) giving a disciplined ₹2,000-₹3,000/day "
            "outlook for NIFTY, Gold Mini & Silver Mini based on these levels & news:\n" + "\n".join(llm_notes)
        )
        summary, _ = _call_gemini(prompt, "Trade strictly with trend & news confirmation; stop once daily goal is hit.", self.gemini_api_key)
        lines.append(f"\n💡 <b>Pro Outlook:</b> {html.escape(summary)}")
        return "\n".join(lines)

    def _check_daily_schedules(self) -> None:
        now_ist = datetime.now(IST)
        today_str = now_ist.strftime("%Y-%m-%d")
        hhmm = now_ist.hour * 60 + now_ist.minute

        slots = (
            ("morning", 9 * 60 + 3, 9 * 60 + 45, "Morning Outlook"),
            ("us_open", 18 * 60 + 28, 19 * 60 + 0, "Evening / US Session Update"),
            ("close", 23 * 60 + 52, 23 * 60 + 56, "Market Close Recap"),
        )
        for key, start_m, end_m, title in slots:
            slot_id = f"{today_str}:{key}"
            if start_m <= hhmm <= end_m and slot_id not in self._sent_daily_slots:
                self._sent_daily_slots.add(slot_id)
                try:
                    send_telegram_alert(self._build_daily_update_message(title))
                    logger.info("Sent daily update: %s", slot_id)
                except Exception as exc:
                    logger.warning("Failed sending daily update (%s): %s", slot_id, exc)

    def process_tick(self, msg: dict) -> None:
        if not isinstance(msg, dict):
            return
        symbol = msg.get("symbol")
        ltp_raw = msg.get("ltp")
        if not symbol or ltp_raw is None:
            return

        if symbol == NIFTY_SPOT_SYMBOL:
            nifty_fut = self.futures_map.get("NIFTY")
            if nifty_fut and nifty_fut.symbol in self.states:
                with self._lock:
                    self.states[nifty_fut.symbol].spot_ltp = float(ltp_raw)
            return

        if symbol not in self.states:
            return

        self.tick_count += 1
        ltp = float(ltp_raw)
        tick_ts = int(msg.get("exch_feed_time") or msg.get("last_traded_time") or time.time())
        b3 = (tick_ts // CANDLE_3M_SECONDS) * CANDLE_3M_SECONDS
        b15 = (tick_ts // CANDLE_15M_SECONDS) * CANDLE_15M_SECONDS
        b1h = (tick_ts // CANDLE_1H_SECONDS) * CANDLE_1H_SECONDS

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
            state.current_bar_1h = self._update_bar_deque(state.bars_1h, state.current_bar_1h, b1h, ltp, vol_delta, buy_dv, sell_dv)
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
            if atr_ratio >= SHOCK_ATR_THRESHOLD and (now_mono - state.last_shock_ts) >= 900:
                state.last_shock_ts = now_mono
                shock_dir = "SPIKE UP" if vol_delta_pct > 0 else "DROP"
                threading.Thread(
                    target=lambda s=state, d=shock_dir, p=ltp: send_telegram_alert(
                        f"⚠️ <b>VOLATILITY SHOCK — {s.contract.underlying}</b>\n"
                        f"Sudden {d} detected at <b>{p:g}</b>. Stay cautious / wait for confirmed entry."
                    ),
                    daemon=True,
                ).start()

            if now_mono - state.last_alert_ts < self.cooldown_seconds:
                return
            direction = "CE" if vol_delta_pct > 0 else "PE"

        try:
            snap = self._build_snapshot(state, direction_override=direction)
            if not snap.is_confirmed:
                logger.info("Filtered unconfirmed %s on %s: %s", direction, symbol, snap.blocked_reason)
                return
            with self._lock:
                state.last_alert_ts = time.monotonic()
            self._emit_confirmed_trade(snap)
        except Exception as exc:
            logger.exception("Failed evaluating breakout for %s: %s", symbol, exc)

    def _on_message(self, message) -> None:
        if isinstance(message, list):
            for item in message:
                self.process_tick(item)
        elif isinstance(message, dict):
            self.process_tick(message)

    def _on_connect(self) -> None:
        symbols = list(self.states.keys()) + [NIFTY_SPOT_SYMBOL]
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
            lines = [
                f"• <b>{u}:</b> <code>{c.symbol}</code> (Exp {c.expiry_date.strftime('%d %b %Y')})"
                for u, c in self.futures_map.items()
            ]
            msg = (
                f"🟢 <b>NIFTY, Gold &amp; Silver Scanner Online</b>\n"
                + "\n".join(lines)
                + "\n\n🎯 <b>Daily Plan:</b> ₹2,000–₹3,000/day goal (auto-pauses after goal or 2 SLs).\n"
                "💬 Commands: /scan, /nifty, /gold, /silver, /news, /daily, /stats"
            )
            send_telegram_alert(msg)
        except Exception as exc:
            logger.warning("Failed to send startup notification: %s", exc)

    def build_on_demand_report(self, underlyings: List[str], user_query: str = "") -> str:
        snapshots = [self._build_snapshot(self.states[self.futures_map[u].symbol]) for u in underlyings if u in self.futures_map]
        if not snapshots:
            return "⚠️ Please ask about NIFTY, GOLDM, or SILVERM."

        if len(snapshots) == 1:
            sig = snapshots[0]
            why_text = summarize_trade_why(sig, self.gemini_api_key)
            return format_exact_call_message(sig, why_text, is_test=False)

        snapshots.sort(key=lambda x: x.score, reverse=True)
        cards = []
        for sig in snapshots:
            why_text = summarize_trade_why(sig, self.gemini_api_key)
            cards.append(format_exact_call_message(sig, why_text, is_test=False))
        return "\n\n──────────────\n\n".join(cards)

    def _format_stats_report(self) -> str:
        with self._lock:
            items = list(self.tracked_signals)
            pnl = self._daily_realized_inr
            paused = self._daily_goal_paused
        if not items:
            return f"📊 <b>Today's Trades:</b> None triggered yet. (Goal: ₹2,000–₹3,000/day)"
        wins = sum(1 for x in items if x.status in ("T1_HIT", "T2_HIT"))
        sl = sum(1 for x in items if x.status == "SL_HIT")
        rows = [
            f"• #{x.signal_id} {x.created_ist} <code>{x.option_symbol}</code> (Exp {x.expiry_str}) → <b>{x.status}</b>"
            for x in items[-10:]
        ]
        guard_txt = " [PAUSED - GOAL/RISK HIT]" if paused else ""
        return (
            f"📊 <b>Today's Scorecard{guard_txt}:</b> {len(items)} Trades | Wins: {wins} | SL: {sl} | "
            f"Est. P&amp;L/Lot: <b>₹{pnl:+,.0f}</b>\n\n" + "\n".join(rows)
        )

    def _handle_telegram_command(self, text: str) -> None:
        q = text.strip().lower()
        if q in ("/start", "/help", "help"):
            send_telegram_alert(
                "🤖 <b>Pro Trading Bot Commands</b>\n"
                "• /scan — Check NIFTY, GOLDM &amp; SILVERM calls\n"
                "• /nifty — NIFTY exact Call/Put + expiry + PCR\n"
                "• /gold — Gold Mini exact Call/Put + expiry\n"
                "• /silver — Silver Mini exact Call/Put + expiry\n"
                "• /news — Fresh NIFTY, Gold &amp; Silver news bias\n"
                "• /daily — Daily outlook &amp; levels\n"
                "• /stats — Today's ₹ P&amp;L scorecard"
            )
            return
        if q == "/stats":
            send_telegram_alert(self._format_stats_report())
            return
        if q == "/daily":
            send_telegram_alert(self._build_daily_update_message("On-Demand Daily Update"))
            return
        if q == "/news":
            lines = ["📰 <b>NIFTY, Gold &amp; Silver News Bias</b>\n"]
            for u in ("NIFTY", "GOLDM", "SILVERM"):
                ns = self.news_fetcher.get_sentiment(u, force_refresh=True)
                lines.append(f"• <b>{u}:</b> <b>{ns.bias}</b> — <i>{html.escape(ns.top_headline[:115])}</i>")
            send_telegram_alert("\n".join(lines))
            return

        targets: List[str] = []
        if "/nifty" in q or "nifty" in q:
            targets.append("NIFTY")
        if "/gold" in q or "gold" in q:
            targets.append("GOLDM")
        if "/silver" in q or "silver" in q:
            targets.append("SILVERM")
        if not targets or "/scan" in q or "/status" in q:
            targets = [u for u in ("NIFTY", "GOLDM", "SILVERM") if u in self.futures_map]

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
                    self._handle_telegram_command(text)
            except requests.RequestException:
                time.sleep(3)
            except Exception as exc:
                logger.warning("Telegram command loop error: %s", exc)
                time.sleep(3)

    def start(self, duration_seconds: int = 0) -> None:
        """Stream NIFTY, GOLDM & SILVERM ticks with profit target & serious-news monitoring."""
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
        last_serious_check = 0.0
        last_daily_check = 0.0

        try:
            while not self._stop_event.is_set():
                now_mono = time.monotonic()
                if duration_seconds > 0 and (now_mono - start_mono) >= duration_seconds:
                    logger.info("Reached configured duration (%ds); stopping scanner.", duration_seconds)
                    break
                now_ist = datetime.now(IST)
                if now_ist.hour == 23 and now_ist.minute >= 56:
                    self._check_daily_schedules()
                    logger.info("MCX market closed (23:56 IST); stopping scanner.")
                    break

                if now_mono - last_outcome_check >= 30.0:
                    last_outcome_check = now_mono
                    self._check_tracked_outcomes()

                if now_mono - last_daily_check >= 30.0:
                    last_daily_check = now_mono
                    self._check_daily_schedules()

                if now_mono - last_serious_check >= 120.0:
                    last_serious_check = now_mono
                    self._check_serious_alerts_and_news_trades()

                time.sleep(1.0)
        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt received; shutting down.")
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop_event.set()
        if self._socket is not None:
            try:
                self._socket.close_connection()
            except Exception as exc:
                logger.warning("Error closing FyersDataSocket: %s", exc)

    def build_test_snapshot(self) -> Tuple[SignalSnapshot, int]:
        """Run V4 diagnostic across NIFTY, GOLDM & SILVERM + live WebSocket verification."""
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
        while time.monotonic() < deadline and self.tick_count < 3:
            time.sleep(0.25)
        ticks_received = self.tick_count
        self.stop()

        best_snapshot: Optional[SignalSnapshot] = None
        best_score = -1.0
        for state in self.states.values():
            snap = self._build_snapshot(state)
            if snap.score > best_score:
                best_score = snap.score
                best_snapshot = snap

        assert best_snapshot is not None
        return best_snapshot, ticks_received
