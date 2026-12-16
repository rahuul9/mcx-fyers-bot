"""Main entry point for the NIFTY, Gold Mini & Silver Mini Options Signal Bot."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import logging
import sys

from fyers_auto_auth import get_fyers_client, get_ws_access_token, load_env

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
from mcx_symbol_resolver import MCXSymbolResolver, trading_days_remaining
from volatility_engine import (
    VolatilityEngine,
    format_exact_call_message,
    send_telegram_alert,
    summarize_trade_why,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("mcx_bot")


def run_test() -> int:
    """Verify FYERS login, live MCX symbol resolution, WebSocket ticks, Gemini summary, and Telegram alert."""
    load_env()
    logger.info("=== [1/4] Verifying FYERS v3 headless authentication ===")
    fyers_client = get_fyers_client()
    profile = fyers_client.get_profile()
    if profile.get("s") != "ok":
        raise RuntimeError(f"FYERS profile check failed: {profile}")
    ws_token = get_ws_access_token()
    logger.info("FYERS authenticated OK (user: %s)", profile.get("data", {}).get("fy_id", "verified"))

    logger.info("=== [2/4] Resolving active FUT contracts (GOLDM, SILVERM, NIFTY) ===")
    resolver = MCXSymbolResolver()
    futures = resolver.resolve_all_active_futures()
    for underlying, contract in futures.items():
        days_left = trading_days_remaining(contract.expiry_date)
        logger.info("  %-10s -> %-24s (exp %s, lot %d, %d trading days left)", underlying, contract.symbol, contract.expiry_date, contract.lot_multiplier, days_left)

    logger.info("=== [3/4] Checking live WebSocket ticks, Multi-TF, Option Chain, News & Exact Call ===")
    engine = VolatilityEngine(
        fyers_client=fyers_client,
        ws_access_token=ws_token,
        resolver=resolver,
    )
    snapshot, ticks_received = engine.build_test_snapshot()
    logger.info(
        "WebSocket ticks received: %d | Selected %s | LTP=%.2f | Score=%.1f/10 (%s) | Spread=%.2f%% | News=%s | Option=%s",
        ticks_received,
        snapshot.contract.symbol,
        snapshot.ltp,
        snapshot.score,
        snapshot.confirmation_label,
        snapshot.option_health.spread_pct,
        snapshot.news.bias,
        snapshot.option_health.contract.symbol,
    )

    logger.info("=== [4/4] Generating Gemini summary and sending Telegram test alert ===")
    why_text = summarize_trade_why(snapshot, engine.gemini_api_key)
    message = format_exact_call_message(snapshot, why_text, is_test=True)
    tg_resp = send_telegram_alert(message)
    logger.info("Telegram test alert delivered! message_id=%s", tg_resp.get("result", {}).get("message_id"))
    return 0


def run_live(duration_seconds: int = 0) -> int:
    """Run the live MCX mini volatility WebSocket scanner."""
    load_env()
    now_ist = datetime.now(IST)
    if (now_ist.hour < 8 or (now_ist.hour == 8 and now_ist.minute < 30)) or (
        now_ist.hour == 23 and now_ist.minute >= 56
    ):
        logger.info("MCX market is closed (%s IST); skipping live scan.", now_ist.strftime("%H:%M"))
        return 0
    fyers_client = get_fyers_client()
    ws_token = get_ws_access_token()
    resolver = MCXSymbolResolver()
    engine = VolatilityEngine(
        fyers_client=fyers_client,
        ws_access_token=ws_token,
        resolver=resolver,
    )
    logger.info("Starting live NIFTY, Gold & Silver Options Engine (duration=%ds)...", duration_seconds)
    engine.start(duration_seconds=duration_seconds)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="NIFTY, Gold Mini & Silver Mini Options Signal Bot")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Verify FYERS login, live MCX symbol resolution, WebSocket/REST snapshot, and Telegram delivery.",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=0,
        help="Run duration in seconds (0 = until 23:56 IST or Ctrl+C).",
    )
    args = parser.parse_args()

    if args.test:
        return run_test()
    return run_live(duration_seconds=args.duration)


if __name__ == "__main__":
    sys.exit(main())
