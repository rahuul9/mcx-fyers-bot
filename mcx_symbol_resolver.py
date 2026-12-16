"""MCX Mini & NSE NIFTY Futures/Options contract resolver using FYERS CSV masters."""

from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import requests

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
MCX_CSV_URL = "https://public.fyers.in/sym_details/MCX_COM.csv"
NSE_CSV_URL = "https://public.fyers.in/sym_details/NSE_FO.csv"
MCX_UNDERLYINGS = ("GOLDM", "SILVERM")
NSE_UNDERLYINGS = ("NIFTY",)
TARGET_UNDERLYINGS = ("GOLDM", "SILVERM", "NIFTY")

# Actual contract unit multipliers per 1 lot (for INR P&L and turnover)
MCX_LOT_MULTIPLIERS: Dict[str, int] = {
    "GOLDM": 10,   # 100g contract quoted per 10g
    "SILVERM": 5,  # 5kg contract quoted per 1kg
}

FUTURES_ROLL_DAYS = 3
OPTIONS_ROLL_DAYS = 2

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MCXContract:
    """Represents a single MCX or NSE F&O futures/option contract from FYERS symbol master."""

    symbol: str
    underlying: str
    description: str
    expiry_date: date
    strike: float
    option_type: str  # "XX" for FUT, "CE" or "PE" for options
    tick_size: float
    lot_multiplier: int


def trading_days_remaining(expiry_date: date, today: Optional[date] = None) -> int:
    """Count weekday trading sessions strictly after `today` up to and including `expiry_date`."""
    ref = today or datetime.now(IST).date()
    if expiry_date <= ref:
        return 0
    days = 0
    cursor = ref + timedelta(days=1)
    while cursor <= expiry_date:
        if cursor.weekday() < 5:
            days += 1
        cursor += timedelta(days=1)
    return days


class MCXSymbolResolver:
    """Downloads and resolves near-month futures and ATM/ITM options for GOLDM, SILVERM, and NIFTY."""

    def __init__(self, csv_url: str = MCX_CSV_URL, nse_csv_url: str = NSE_CSV_URL) -> None:
        self.csv_url = csv_url
        self.nse_csv_url = nse_csv_url
        self._contracts: List[MCXContract] = []
        self._loaded_date: Optional[date] = None

    def _parse_csv(self, url: str, allowed_underlyings: Tuple[str, ...], is_nse: bool = False) -> List[MCXContract]:
        logger.info("Downloading symbol master from %s", url)
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()

        contracts: List[MCXContract] = []
        reader = csv.reader(io.StringIO(resp.text))
        for row in reader:
            if len(row) < 17:
                continue
            underlying = row[13].strip()
            if underlying not in allowed_underlyings:
                continue

            symbol = row[9].strip()
            opt_type = row[16].strip()
            if opt_type not in ("XX", "CE", "PE"):
                continue
            if opt_type == "XX" and not symbol.endswith("FUT"):
                continue

            try:
                expiry_epoch = int(row[8].strip())
                expiry_date = datetime.fromtimestamp(expiry_epoch, IST).date()
                strike = float(row[15].strip())
                tick_size = float(row[4].strip() or 0.05)
                lot_size = int(float(row[3].strip() or 1)) if is_nse else MCX_LOT_MULTIPLIERS[underlying]
            except (ValueError, OSError):
                continue

            contracts.append(
                MCXContract(
                    symbol=symbol,
                    underlying=underlying,
                    description=row[1].strip(),
                    expiry_date=expiry_date,
                    strike=strike,
                    option_type=opt_type,
                    tick_size=tick_size,
                    lot_multiplier=lot_size,
                )
            )
        return contracts

    def refresh(self) -> None:
        """Download and parse MCX_COM.csv (GOLDM/SILVERM) and NSE_FO.csv (NIFTY)."""
        mcx_contracts = self._parse_csv(self.csv_url, MCX_UNDERLYINGS, is_nse=False)
        nse_contracts = self._parse_csv(self.nse_csv_url, NSE_UNDERLYINGS, is_nse=True)
        self._contracts = mcx_contracts + nse_contracts
        self._loaded_date = datetime.now(IST).date()
        logger.info(
            "Loaded %d contracts (%d MCX Gold/Silver, %d NSE NIFTY)",
            len(self._contracts),
            len(mcx_contracts),
            len(nse_contracts),
        )

    def _ensure_loaded(self) -> None:
        today = datetime.now(IST).date()
        if not self._contracts or self._loaded_date != today:
            self.refresh()

    def resolve_active_future(self, underlying: str, today: Optional[date] = None) -> MCXContract:
        """Resolve active near-month mini future, auto-rolling if <= 3 trading days remain."""
        self._ensure_loaded()
        ref_date = today or datetime.now(IST).date()
        candidates = sorted(
            [
                c
                for c in self._contracts
                if c.underlying == underlying and c.option_type == "XX" and c.expiry_date >= ref_date
            ],
            key=lambda c: c.expiry_date,
        )
        if not candidates:
            raise LookupError(f"No active futures found for {underlying}")

        for contract in candidates:
            if trading_days_remaining(contract.expiry_date, ref_date) > FUTURES_ROLL_DAYS:
                return contract
        return candidates[-1]

    def resolve_all_active_futures(self, today: Optional[date] = None) -> Dict[str, MCXContract]:
        """Resolve active near-month mini futures for all 4 MCX mini commodities."""
        return {u: self.resolve_active_future(u, today=today) for u in TARGET_UNDERLYINGS}

    def resolve_option_candidates(
        self,
        underlying: str,
        spot_price: float,
        option_type: str,
        today: Optional[date] = None,
    ) -> Tuple[MCXContract, MCXContract]:
        """Resolve (ATM, 1-step ITM) option contracts, auto-rolling if <= 2 trading days remain."""
        self._ensure_loaded()
        opt_kind = option_type.upper().strip()
        if opt_kind not in ("CE", "PE"):
            raise ValueError(f"option_type must be 'CE' or 'PE', got {option_type!r}")

        ref_date = today or datetime.now(IST).date()
        matching = [
            c
            for c in self._contracts
            if c.underlying == underlying and c.option_type == opt_kind and c.expiry_date >= ref_date
        ]
        if not matching:
            raise LookupError(f"No active {opt_kind} options found for {underlying}")

        expiries = sorted({c.expiry_date for c in matching})
        chosen_expiry = expiries[-1]
        for exp in expiries:
            if trading_days_remaining(exp, ref_date) > OPTIONS_ROLL_DAYS:
                chosen_expiry = exp
                break

        chain = sorted(
            [c for c in matching if c.expiry_date == chosen_expiry],
            key=lambda c: c.strike,
        )
        atm_idx = min(range(len(chain)), key=lambda i: (abs(chain[i].strike - spot_price), chain[i].strike))
        atm = chain[atm_idx]

        # For CE, 1-step ITM is lower strike (index - 1); for PE, 1-step ITM is higher strike (index + 1)
        if opt_kind == "CE":
            itm_idx = max(0, atm_idx - 1)
        else:
            itm_idx = min(len(chain) - 1, atm_idx + 1)
        itm1 = chain[itm_idx]
        return atm, itm1

    def resolve_atm_option(
        self,
        underlying: str,
        spot_price: float,
        option_type: str,
        today: Optional[date] = None,
    ) -> MCXContract:
        """Resolve nearest ATM CE or PE option, auto-rolling to next month if <= 2 trading days remain."""
        atm, _ = self.resolve_option_candidates(
            underlying=underlying,
            spot_price=spot_price,
            option_type=option_type,
            today=today,
        )
        return atm


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    resolver = MCXSymbolResolver()
    futs = resolver.resolve_all_active_futures()
    for und, fut in futs.items():
        rem = trading_days_remaining(fut.expiry_date)
        print(f"FUT {und:10s} -> {fut.symbol:25s} (exp {fut.expiry_date}, {rem} trading days left)")
