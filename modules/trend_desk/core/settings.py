"""Operator settings (config_settings, config_type 'trend_desk').

Lookbacks are deliberately not here: the evidence in research/RESULTS.md holds
only for the values in strategy.Params.
"""
import logging
import math
from dataclasses import dataclass
from typing import Dict, Tuple

from modules.trend_desk.core.book import Costs
from modules.trend_desk.core.strategy import SLEEVES, Params

logger = logging.getLogger("TrendDeskModule.Settings")

UNIVERSE = ("BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT,DOGEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,LTCUSDT,"
            "DOTUSDT,BCHUSDT,TRXUSDT,ATOMUSDT,UNIUSDT,NEARUSDT,FILUSDT,ETCUSDT,AAVEUSDT,XLMUSDT")
# key -> (default, lowest, highest)
NUMBERS = {
    "paper_capital_usd": (10_000.0, 100.0, 1e8),
    "target_vol": (0.15, 0.01, 0.40),
    "max_gross": (2.0, 0.1, 3.0),
    "max_symbol_weight": (0.25, 0.01, 1.0),
    "rebalance_band": (0.25, 0.0, 1.0),
    "taker_fee_bps": (5.0, 0.0, 100.0),
    "slippage_bps": (2.0, 0.0, 200.0),
    "poll_interval_s": (300.0, 30.0, 3600.0),
}


@dataclass(frozen=True)
class Settings:
    symbols: Tuple[str, ...]
    params: Params
    costs: Costs
    band: float
    capital: float
    poll_interval_s: float


def parse(rows: Dict[str, str]) -> Settings:
    """Invalid values are logged and replaced by their default."""
    n = {}
    for key, (default, low, high) in NUMBERS.items():
        try:
            value = float(rows.get(key, default))
        except (TypeError, ValueError):
            value = math.nan
        if not low <= value <= high:
            logger.error("trend_desk.%s=%r is not in [%g, %g], using %g", key, rows.get(key), low, high, default)
            value = default
        n[key] = value
    symbols = tuple(dict.fromkeys(s.strip().upper().replace("/", "")
                                  for s in (rows.get("universe") or UNIVERSE).split(",") if s.strip()))
    sleeves = tuple(s.strip().lower() for s in (rows.get("sleeves") or ",".join(SLEEVES)).split(",") if s.strip())
    if not sleeves or not set(sleeves) <= set(SLEEVES):
        logger.error("trend_desk.sleeves=%r: choose from %s; using all", rows.get("sleeves"), ", ".join(SLEEVES))
        sleeves = SLEEVES
    return Settings(symbols=symbols, costs=Costs(n["taker_fee_bps"], n["slippage_bps"]), band=n["rebalance_band"],
                    capital=n["paper_capital_usd"], poll_interval_s=n["poll_interval_s"],
                    params=Params(sleeves=tuple(dict.fromkeys(sleeves)), target_vol=n["target_vol"],
                                  max_gross=n["max_gross"], max_symbol_weight=n["max_symbol_weight"]))
