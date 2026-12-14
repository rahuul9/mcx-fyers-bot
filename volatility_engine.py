"""Real-time MCX Mini Volatility, Volume Delta, OBI, OI & Gemini/Telegram Signal Engine."""

from __future__ import annotations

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

from mcx_symbol_resolver import MCXContract, MCXSymbolResolver

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
CANDLE_SECONDS = 180  # 3-minute candles
ATR_PERIOD = 14
ATR_EXPANSION_THRESHOLD = 1.8
VOLUME_DELTA_THRESHOLD_PCT = 25.0
DEFAULT_COOLDOWN_SECONDS = 300
GEMINI_MODEL = "gemini-3.5-flash-lite"

logger = logging.getLogger(__name__)


@dataclass
class Bar3M:
    """Represents a 3-minute OHLCV + buy/sell delta candle."""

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
    """Tracks live order-flow, 3-minute ATR baseline, OI, and cooldown per futures symbol."""

    contract: MCXContract
    bars: Deque[Bar3M] = field(default_factory=lambda: deque(maxlen=60))
    current_bar: Optional[Bar3M] = None
    last_ltp: Optional[float] = None
    last_vol_today: Optional[float] = None
    last_bid: float = 0.0
    last_ask: float = 0.0
    tot_buy_qty: float = 0.0
    tot_sell_qty: float = 0.0
    current_oi: float = 0.0
    baseline_oi: float = 0.0  # Previous day OI (pdoi) or first observed OI
    avg_trade_price: float = 0.0
    last_alert_ts: float = 0.0


@dataclass
class SignalSnapshot:
    """Computed volatility & order-flow metrics for a symbol."""

    contract: MCXContract
    ltp: float
    direction: str  # "CE" (bullish) or "PE" (bearish)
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
    option_contract: MCXContract
    option_ltp: Optional[float] = None


def _compute_atr_14(bars: List[Bar3M]) -> float:
    """Compute 14-period average True Range across completed 3-minute bars."""
    if len(bars) < 2:
        return 0.0
    trs: List[float] = []
    for idx in range(1, len(bars)):
        cur = bars[idx]
        prev_close = bars[idx - 1].close
        tr = max(
            cur.high - cur.low,
            abs(cur.high - prev_close),
            abs(cur.low - prev_close),
        )
        trs.append(tr)
    recent = trs[-ATR_PERIOD:]
    return sum(recent) / len(recent) if recent else 0.0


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
    if denom <= 0:
        return 0.0
    return ((bid_5 - ask_5) / denom) * 100.0


def _raw_summary(sig: SignalSnapshot) -> str:
    """Deterministic fallback summary when Gemini is unavailable."""
    side_label = "Buy-side aggression (Bullish)" if sig.direction == "CE" else "Sell-side pressure (Bearish)"
    obi_bias = "Bid-heavy book" if sig.obi_5_pct >= 0 else "Ask-heavy book"
    return (
        f"{sig.contract.underlying} triggered a {sig.atr_ratio:.2f}x 3-min ATR range expansion "
        f"with {sig.volume_delta_pct:+.1f}% volume delta ({side_label}) and {obi_bias} "
        f"(5L OBI {sig.obi_5_pct:+.1f}%). Watch ATM {sig.option_contract.symbol} for momentum continuation."
    )


def summarize_with_gemini(sig: SignalSnapshot, api_key: Optional[str]) -> Tuple[str, str]:
    """Summarize signal with gemini-3.5-flash-lite, returning (summary_text, source_tag)."""
    if not api_key:
        return _raw_summary(sig), "raw-fallback"

    prompt = (
        "You are an MCX commodities options analyst. Summarize this live breakout in 2 concise, "
        "factual sentences (under 55 words), noting direction, order-book alignment, and risk:\n"
        f"- Underlying Future: {sig.contract.symbol} @ {sig.ltp:.2f}\n"
        f"- Signal: {sig.direction} ({sig.option_contract.symbol})\n"
        f"- 3m ATR Expansion: {sig.atr_ratio:.2f}x (TR {sig.current_tr:.2f} vs ATR14 {sig.atr_14:.2f})\n"
        f"- Volume Delta: {sig.volume_delta_pct:+.1f}% (Buy {sig.buy_vol:.0f} vs Sell {sig.sell_vol:.0f})\n"
        f"- 5-Level OBI: {sig.obi_5_pct:+.1f}%\n"
        f"- Turnover: INR {sig.turnover_cr:.2f} Cr | OI: {sig.oi:.0f} ({sig.oi_change_pct:+.2f}%)"
    )
    for attempt in range(2):
        try:
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
            text = (response.text or "").strip()
            if text:
                return text, GEMINI_MODEL
        except Exception as exc:
            logger.warning("Gemini summarization attempt %d failed (%s)", attempt + 1, exc)
            if attempt == 0:
                time.sleep(1.5)

    logger.warning("Falling back to deterministic raw summary.")
    return _raw_summary(sig), "raw-fallback"


def send_telegram_alert(message: str, bot_token: Optional[str] = None, chat_id: Optional[str] = None) -> dict:
    """Send an HTML-formatted alert message to Telegram with transient connection retries."""
    token = (bot_token or os.environ["TELEGRAM_BOT_TOKEN"]).strip()
    target_chat = (chat_id or os.environ["TELEGRAM_CHAT_ID"]).strip()
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    last_exc: Optional[Exception] = None
    for attempt in range(3):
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
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Telegram alert delivery failed after retries: {last_exc}")


def format_alert_message(
    sig: SignalSnapshot,
    summary: str,
    summary_source: str,
    is_test: bool = False,
) -> str:
    """Format a clean HTML Telegram signal card."""
    badge = "🧪 [TEST] " if is_test else "🚨 "
    action = "CALL (CE) BREAKOUT" if sig.direction == "CE" else "PUT (PE) BREAKOUT"
    opt_ltp_line = f" | Option LTP: <b>{sig.option_ltp:.2f}</b>" if sig.option_ltp is not None else ""
    now_str = datetime.now(IST).strftime("%d %b %Y %H:%M:%S IST")

    return (
        f"{badge}<b>MCX {sig.contract.underlying} — {action}</b>\n"
        f"🕒 {now_str}\n\n"
        f"📈 <b>Future:</b> <code>{sig.contract.symbol}</code> @ <b>{sig.ltp:.2f}</b>\n"
        f"🎯 <b>ATM Option:</b> <code>{sig.option_contract.symbol}</code> "
        f"(Strike {sig.option_contract.strike:g}, Exp {sig.option_contract.expiry_date}{opt_ltp_line})\n\n"
        f"📊 <b>3m ATR Expansion:</b> <b>{sig.atr_ratio:.2f}x</b> "
        f"(TR {sig.current_tr:.2f} / ATR14 {sig.atr_14:.2f})\n"
        f"⚡ <b>Volume Delta:</b> <b>{sig.volume_delta_pct:+.1f}%</b> "
        f"(Buy {sig.buy_vol:.0f} | Sell {sig.sell_vol:.0f})\n"
        f"📚 <b>5-Level OBI:</b> <b>{sig.obi_5_pct:+.1f}%</b>\n"
        f"💰 <b>Turnover:</b> <b>₹{sig.turnover_cr:.2f} Cr</b>\n"
        f"📌 <b>Open Interest:</b> {sig.oi:,.0f} (<b>{sig.oi_change:+,.0f}</b> / <b>{sig.oi_change_pct:+.2f}%</b>)\n\n"
        f"🤖 <b>Summary ({summary_source}):</b>\n{summary}"
    )


class VolatilityEngine:
    """Streams live MCX futures ticks via FyersDataSocket and emits Call/Put alerts."""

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

        self.futures_map = self.resolver.resolve_all_active_futures()
        self.states: Dict[str, SymbolState] = {
            contract.symbol: SymbolState(contract=contract)
            for contract in self.futures_map.values()
        }
        self._lock = threading.Lock()
        self._socket: Optional[data_ws.FyersDataSocket] = None
        self._stop_event = threading.Event()
        self.tick_count = 0

    def seed_baselines(self) -> None:
        """Seed 3-minute ATR candles and baseline OI/depth from FYERS REST APIs."""
        now_ist = datetime.now(IST)
        range_to = now_ist.strftime("%Y-%m-%d")
        range_from = (now_ist - timedelta(days=4)).strftime("%Y-%m-%d")

        for symbol, state in self.states.items():
            # 1. Seed 3-minute historical candles (pace requests to avoid FYERS rate limit)
            try:
                candles: List[list] = []
                for attempt, cont_flag in enumerate(("1", "0")):
                    hist = self.fyers.history(
                        {
                            "symbol": symbol,
                            "resolution": "3",
                            "date_format": "1",
                            "range_from": range_from,
                            "range_to": range_to,
                            "cont_flag": cont_flag,
                        }
                    )
                    candles = hist.get("candles") or []
                    if candles:
                        break
                    if attempt == 0:
                        time.sleep(0.6)
                for c in candles[-40:]:
                    state.bars.append(
                        Bar3M(
                            bucket_ts=int(c[0]),
                            open=float(c[1]),
                            high=float(c[2]),
                            low=float(c[3]),
                            close=float(c[4]),
                            volume=float(c[5]),
                        )
                    )
                if state.bars:
                    state.last_ltp = state.bars[-1].close
                logger.info("Seeded %d 3m candles for %s (ATR14=%.2f)", len(state.bars), symbol, _compute_atr_14(list(state.bars)))
            except Exception as exc:
                logger.warning("Failed to seed history for %s: %s", symbol, exc)

            # 2. Seed baseline OI, ATP, and volume from depth()
            try:
                depth_resp = self.fyers.depth({"symbol": symbol, "ohlcv_flag": "1"})
                d = (depth_resp.get("d") or {}).get(symbol) or {}
                if d:
                    state.current_oi = float(d.get("oi", 0) or 0)
                    state.baseline_oi = float(d.get("pdoi", 0) or state.current_oi or 0)
                    state.avg_trade_price = float(d.get("atp", 0) or d.get("ltp", 0) or 0)
                    state.last_vol_today = float(d.get("v", 0) or 0)
                    state.last_ltp = float(d.get("ltp", 0) or state.last_ltp or 0)
                    state.tot_buy_qty = float(d.get("totalbuyqty", 0) or 0)
                    state.tot_sell_qty = float(d.get("totalsellqty", 0) or 0)
            except Exception as exc:
                logger.warning("Failed to seed depth baseline for %s: %s", symbol, exc)

            time.sleep(0.35)

    def _fetch_depth(self, symbol: str) -> dict:
        try:
            resp = self.fyers.depth({"symbol": symbol, "ohlcv_flag": "1"})
            return (resp.get("d") or {}).get(symbol) or {}
        except Exception as exc:
            logger.warning("Depth fetch failed for %s: %s", symbol, exc)
            return {}

    def _fetch_option_ltp(self, option_symbol: str) -> Optional[float]:
        try:
            resp = self.fyers.quotes({"symbols": option_symbol})
            items = resp.get("d") or []
            if items:
                val = items[0].get("v", {}).get("lp")
                return float(val) if val is not None else None
        except Exception as exc:
            logger.warning("Option quote fetch failed for %s: %s", option_symbol, exc)
        return None

    def _classify_volume(self, state: SymbolState, ltp: float, vol_delta: float, bid: float, ask: float) -> Tuple[float, float]:
        """Classify incremental volume into buy-side vs sell-side using quote + tick rules."""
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

    def _build_snapshot(self, state: SymbolState, direction: str, force_depth: bool = True) -> SignalSnapshot:
        """Build a full SignalSnapshot including 5-level OBI, Turnover (INR Cr), OI change, and ATM option."""
        bar = state.current_bar or (state.bars[-1] if state.bars else Bar3M(0, state.last_ltp or 0, state.last_ltp or 0, state.last_ltp or 0, state.last_ltp or 0))
        completed_bars = list(state.bars)
        atr_14 = _compute_atr_14(completed_bars)
        prev_close = completed_bars[-1].close if completed_bars else bar.open
        current_tr = max(bar.high - bar.low, abs(bar.high - prev_close), abs(bar.low - prev_close))
        atr_ratio = (current_tr / atr_14) if atr_14 > 0 else 1.0

        buy_vol = bar.buy_volume
        sell_vol = bar.sell_volume
        total_delta_vol = buy_vol + sell_vol
        vol_delta_pct = ((buy_vol - sell_vol) / total_delta_vol * 100.0) if total_delta_vol > 0 else 0.0

        depth_data = self._fetch_depth(state.contract.symbol) if force_depth else {}
        obi_5 = _compute_5level_obi(depth_data, fallback_buy=state.tot_buy_qty, fallback_sell=state.tot_sell_qty)

        ltp = state.last_ltp or bar.close
        atp = float(depth_data.get("atp", 0) or state.avg_trade_price or ltp)
        vol_today = float(depth_data.get("v", 0) or state.last_vol_today or 0)
        turnover_cr = (vol_today * atp * state.contract.lot_multiplier) / 1e7

        oi = float(depth_data.get("oi", 0) or state.current_oi or 0)
        base_oi = float(depth_data.get("pdoi", 0) or state.baseline_oi or oi or 0)
        oi_change = oi - base_oi
        oi_change_pct = (oi_change / base_oi * 100.0) if base_oi > 0 else 0.0

        option_contract = self.resolver.resolve_atm_option(
            underlying=state.contract.underlying,
            spot_price=ltp,
            option_type=direction,
        )
        option_ltp = self._fetch_option_ltp(option_contract.symbol)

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
            option_contract=option_contract,
            option_ltp=option_ltp,
        )

    def process_tick(self, msg: dict) -> None:
        """Process a single SymbolUpdate WebSocket tick."""
        if not isinstance(msg, dict):
            return
        symbol = msg.get("symbol")
        ltp_raw = msg.get("ltp")
        if not symbol or ltp_raw is None or symbol not in self.states:
            return

        self.tick_count += 1
        ltp = float(ltp_raw)
        tick_ts = int(msg.get("exch_feed_time") or msg.get("last_traded_time") or time.time())
        bucket_ts = (tick_ts // CANDLE_SECONDS) * CANDLE_SECONDS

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

            vol_delta = 0.0
            if vol_today is not None:
                vol_today_f = float(vol_today)
                if state.last_vol_today is not None and vol_today_f >= state.last_vol_today:
                    vol_delta = vol_today_f - state.last_vol_today
                else:
                    vol_delta = ltq
                state.last_vol_today = vol_today_f
            else:
                vol_delta = ltq

            buy_dv, sell_dv = self._classify_volume(state, ltp, vol_delta, state.last_bid, state.last_ask)

            if state.current_bar is None or state.current_bar.bucket_ts != bucket_ts:
                if state.current_bar is not None:
                    state.bars.append(state.current_bar)
                state.current_bar = Bar3M(
                    bucket_ts=bucket_ts,
                    open=ltp,
                    high=ltp,
                    low=ltp,
                    close=ltp,
                    volume=vol_delta,
                    buy_volume=buy_dv,
                    sell_volume=sell_dv,
                )
            else:
                bar = state.current_bar
                bar.high = max(bar.high, ltp)
                bar.low = min(bar.low, ltp)
                bar.close = ltp
                bar.volume += vol_delta
                bar.buy_volume += buy_dv
                bar.sell_volume += sell_dv

            state.last_ltp = ltp

            # Check breakout criteria: 3m ATR >= 1.8x AND |Volume Delta| >= 25%
            completed_bars = list(state.bars)
            atr_14 = _compute_atr_14(completed_bars)
            if atr_14 <= 0 or state.current_bar is None:
                return

            prev_close = completed_bars[-1].close if completed_bars else state.current_bar.open
            current_tr = max(
                state.current_bar.high - state.current_bar.low,
                abs(state.current_bar.high - prev_close),
                abs(state.current_bar.low - prev_close),
            )
            atr_ratio = current_tr / atr_14
            total_dv = state.current_bar.buy_volume + state.current_bar.sell_volume
            if total_dv <= 0 or atr_ratio < ATR_EXPANSION_THRESHOLD:
                return

            vol_delta_pct = ((state.current_bar.buy_volume - state.current_bar.sell_volume) / total_dv) * 100.0
            if abs(vol_delta_pct) < VOLUME_DELTA_THRESHOLD_PCT:
                return

            now_mono = time.monotonic()
            if now_mono - state.last_alert_ts < self.cooldown_seconds:
                return
            state.last_alert_ts = now_mono
            direction = "CE" if vol_delta_pct > 0 else "PE"

        # Outside lock: fetch 5-level depth + option LTP, summarize via Gemini, push to Telegram
        try:
            snapshot = self._build_snapshot(state, direction=direction, force_depth=True)
            summary, source = summarize_with_gemini(snapshot, self.gemini_api_key)
            alert_text = format_alert_message(snapshot, summary, source, is_test=False)
            send_telegram_alert(alert_text)
            logger.info("Sent %s alert for %s (ATR %.2fx, Delta %+.1f%%)", direction, symbol, snapshot.atr_ratio, snapshot.volume_delta_pct)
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

    def start(self, duration_seconds: int = 0) -> None:
        """Start streaming live ticks until duration_seconds elapses or 23:56 IST."""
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
        ws_thread = threading.Thread(target=self._socket.connect, daemon=True)
        ws_thread.start()

        start_mono = time.monotonic()
        try:
            while not self._stop_event.is_set():
                if duration_seconds > 0 and (time.monotonic() - start_mono) >= duration_seconds:
                    logger.info("Reached configured duration (%ds); stopping scanner.", duration_seconds)
                    break
                now_ist = datetime.now(IST)
                if now_ist.hour == 23 and now_ist.minute >= 56:
                    logger.info("MCX market closed (23:56 IST); stopping scanner.")
                    break
                time.sleep(1.0)
        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt received; shutting down.")
        finally:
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
        """Run a live diagnostic snapshot across all 4 futures + a brief WebSocket tick check."""
        self.seed_baselines()

        # Verify live FyersDataSocket ticks arrive
        self._socket = data_ws.FyersDataSocket(
            access_token=self.ws_access_token,
            litemode=False,
            reconnect=True,
            on_connect=self._on_connect,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )
        ws_thread = threading.Thread(target=self._socket.connect, daemon=True)
        ws_thread.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and self.tick_count < 4:
            time.sleep(0.25)
        ticks_received = self.tick_count
        self.stop()

        # Score all 4 active futures and pick the strongest live setup for the test Telegram card
        best_snapshot: Optional[SignalSnapshot] = None
        best_score = -1.0
        for symbol, state in self.states.items():
            if state.bars:
                last_bar = state.bars[-1]
                # Use latest completed 3m bar + depth OBI to pick representative CE/PE bias
                depth_data = self._fetch_depth(symbol)
                obi = _compute_5level_obi(depth_data, fallback_buy=state.tot_buy_qty, fallback_sell=state.tot_sell_qty)
                direction = "CE" if (last_bar.close >= last_bar.open and obi >= 0) or obi > 5 else "PE"
                if state.current_bar is None:
                    state.current_bar = Bar3M(
                        bucket_ts=last_bar.bucket_ts,
                        open=last_bar.open,
                        high=last_bar.high,
                        low=last_bar.low,
                        close=last_bar.close,
                        volume=last_bar.volume,
                        buy_volume=last_bar.volume * (0.65 if direction == "CE" else 0.35),
                        sell_volume=last_bar.volume * (0.35 if direction == "CE" else 0.65),
                    )
            else:
                direction = "CE"

            snap = self._build_snapshot(state, direction=direction, force_depth=True)
            score = snap.atr_ratio + (snap.turnover_cr / 1000.0)
            if score > best_score:
                best_score = score
                best_snapshot = snap

        assert best_snapshot is not None
        return best_snapshot, ticks_received
