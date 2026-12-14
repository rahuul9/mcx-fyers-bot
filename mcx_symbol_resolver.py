"""MCX Mini Futures & Options contract resolver using FYERS MCX_COM.csv master."""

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
TARGET_UNDERLYINGS = ("GOLDM", "SILVERM", "CRUDEOILM", "NATGASMINI")

# Actual contract unit multipliers per 1 MCX mini lot (price quote unit -> INR value)
MCX_LOT_MULTIPLIERS: Dict[str, int] = {
    "GOLDM": 10,       # 100g contract quoted per 10g
    "SILVERM": 5,      # 5kg contract quoted per 1kg
    "CRUDEOILM": 10,   # 10 bbl contract quoted per 1 bbl
    "NATGASMINI": 250, # 250 mmBtu contract quoted per 1 mmBtu
}

FUTURES_ROLL_DAYS = 3
OPTIONS_ROLL_DAYS = 2

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MCXContract:
    """Represents a single MCX futures or option contract from FYERS symbol master."""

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
    """Downloads and resolves near-month MCX mini futures and ATM CE/PE option contracts."""

    def __init__(self, csv_url: str = MCX_CSV_URL) -> None:
        self.csv_url = csv_url
        self._contracts: List[MCXContract] = []
        self._loaded_date: Optional[date] = None

    def refresh(self) -> None:
        """Download and parse MCX_COM.csv for target MCX mini underlyings."""
        logger.info("Downloading MCX symbol master from %s", self.csv_url)
        resp = requests.get(self.csv_url, timeout=30)
        resp.raise_for_status()

        contracts: List[MCXContract] = []
        reader = csv.reader(io.StringIO(resp.text))
        for row in reader:
            if len(row) < 17:
                continue
            underlying = row[13].strip()
            if underlying not in TARGET_UNDERLYINGS:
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
                    lot_multiplier=MCX_LOT_MULTIPLIERS[underlying],
                )
            )

        self._contracts = contracts
        self._loaded_date = datetime.now(IST).date()
        logger.info("Loaded %d MCX mini contracts across %s", len(contracts), ", ".join(TARGET_UNDERLYINGS))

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
