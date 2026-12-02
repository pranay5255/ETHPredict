"""Shared wording and layout helpers for the Telegram brief and the Markdown report.

Everything here turns numbers that are already in report.json into words, icons and
aligned rows. Nothing computes new market quantities, and nothing phrases a trade
instruction: wording is descriptive ("stretched", "quieter than usual").
"""

from __future__ import annotations

import math
from zoneinfo import ZoneInfo

import pandas as pd

LEVEL_ORDER = ("prior_week_high", "prior_day_high", "london_high", "asia_high", "midnight_open",
               "asia_low", "london_low", "prior_day_low", "prior_week_low")
LEVEL_LABELS = {
    "prior_week_high": "Prior week high", "prior_week_low": "Prior week low",
    "prior_day_high": "Prior day high", "prior_day_low": "Prior day low",
    "midnight_open": "Midnight open",
    "asia_high": "Asia high", "asia_low": "Asia low",
    "london_high": "London high", "london_low": "London low",
}
LEVEL_SHORT = {
    "prior_week_high": "Week high", "prior_week_low": "Week low",
    "prior_day_high": "Day high", "prior_day_low": "Day low",
    "midnight_open": "Midnight",
    "asia_high": "Asia high", "asia_low": "Asia low",
    "london_high": "London high", "london_low": "London low",
}
SYMBOL_ICONS = {"BTC": "₿", "ETH": "Ξ"}
TREND_ICONS = {"up": "📈", "down": "📉", "mixed": "↔️"}
MINUS = "−"


def missing(value) -> bool:
    return value is None or (isinstance(value, float) and not math.isfinite(value))


def level_label(name: str, short: bool = False) -> str:
    """Human name for a level key; ``prev_`` keys are yesterday's levels."""
    if name.startswith("prev_"):
        base = level_label(name[5:], short)
        return f"Yday {base.lower()}" if short else f"Yesterday's {base.lower()}"
    table = LEVEL_SHORT if short else LEVEL_LABELS
    return table.get(name, name.replace("_", " "))


def price(value, decimals: int | None = None) -> str:
    """Prices: whole dollars from 10,000 up (BTC), cents below (ETH and smaller)."""
    if missing(value):
        return "n/a"
    if decimals is None:
        decimals = 0 if abs(value) >= 10_000 else 2
    return f"{value:,.{decimals}f}"


def signed(value, decimals: int = 2, suffix: str = "") -> str:
    if missing(value):
        return "n/a"
    text = f"{abs(value):,.{decimals}f}{suffix}"
    return f"+{text}" if value > 0 else (f"{MINUS}{text}" if value < 0 else text)


def pct(value, decimals: int = 2) -> str:
    return "n/a" if missing(value) else f"{value:,.{decimals}f}%"


def pct_from(price_now, level) -> float | None:
    if missing(price_now) or missing(level) or not price_now:
        return None
    return (level / price_now - 1.0) * 100.0


def trend_text(trend: str | None) -> str:
    if not trend:
        return "n/a"
    return f"{TREND_ICONS.get(trend, '')} {trend}".strip()


def stretch_text(z) -> str:
    """Plain words for z = (close - 20-day average) / daily ATR."""
    if missing(z):
        return "unavailable"
    side = "above" if z > 0 else "below"
    size = abs(z)
    if size < 1.0:
        return f"near its 20-day average ({signed(z)} ATR)"
    if size < 1.5:
        return f"extended {side} its 20-day average ({signed(z)} ATR)"
    return f"stretched {side} its 20-day average ({signed(z)} ATR)"


def vol_sigma_pct(rv) -> float | None:
    return None if missing(rv) or rv < 0 else math.sqrt(rv) * 100.0


def vol_compare(forecast_rv, usual_rv) -> str:
    """Compare forecast and climatology volatility (as sigma, not variance)."""
    f, c = vol_sigma_pct(forecast_rv), vol_sigma_pct(usual_rv)
    if f is None or c is None or c == 0:
        return "n/a"
    ratio = f / c
    if ratio < 0.85:
        return "quieter than usual"
    if ratio > 1.15:
        return "busier than usual"
    return "about usual"


def funding_text(funding: dict | None) -> str:
    if not funding:
        return "unavailable"
    mean = funding.get("mean_7d_pct")
    if missing(mean):
        return "unavailable"
    payer = "longs pay shorts" if mean > 0 else "shorts pay longs"
    trend = funding.get("trend_7d") or "n/a"
    return f"{payer} {abs(mean):.4f}%/h (7-day avg, {trend})"


def local(iso: str | None, tz_name: str, fmt: str = "%H:%M") -> str:
    if not iso:
        return "n/a"
    return pd.Timestamp(iso).tz_convert(ZoneInfo(tz_name)).strftime(fmt)


def nice_date(iso_date: str) -> str:
    """2026-12-03 -> Thu 3 Dec 2026."""
    ts = pd.Timestamp(iso_date)
    return f"{ts:%a} {ts.day} {ts:%b %Y}"


def swept_today(levels_section: dict | None) -> set[str]:
    return {s["name"] for s in (levels_section or {}).get("sweeps") or [] if not s["name"].startswith("prev_")}


def ladder_rows(section: dict) -> list[dict]:
    """Today's levels plus the current price, sorted high to low.

    Each row: {"kind": "level"|"price", "name", "label", "short", "price", "pct", "atr", "swept"}.
    """
    levels = (section.get("levels") or {}).get("session") or {}
    last = section.get("last_price")
    atr = (section.get("regime") or {}).get("atr14_usd")
    swept = swept_today(section.get("levels"))
    rows = []
    for name in LEVEL_ORDER:
        item = levels.get(name) or {}
        value = item.get("price")
        if missing(value):
            continue
        rows.append({"kind": "level", "name": name, "label": level_label(name), "short": level_label(name, True),
                     "price": value, "pct": pct_from(last, value),
                     "atr": None if missing(atr) or not atr or missing(last) else (value - last) / atr,
                     "swept": name in swept})
    if not missing(last):
        rows.append({"kind": "price", "name": "price", "label": "PRICE NOW", "short": "PRICE NOW", "price": last,
                     "pct": 0.0, "atr": 0.0, "swept": False})
    # Stable: price sorts above an equal level so ties read "at the level".
    rows.sort(key=lambda r: (-r["price"], 0 if r["kind"] == "price" else 1))
    return rows


def ladder_text(section: dict, width_label: int = 12) -> list[str]:
    """Monospace price ladder: price, level, % away; the current price is marked with ▶."""
    out = []
    rows = ladder_rows(section)
    width_price = max((len(price(r["price"])) for r in rows), default=6)
    for r in rows:
        if r["kind"] == "price":
            out.append(f"▶{price(r['price']):>{width_price}}  {'PRICE NOW':<{width_label}}")
            continue
        flag = " ⚡" if r["swept"] else ""
        out.append(f" {price(r['price']):>{width_price}}  {r['short']:<{width_label}} {signed(r['pct'], 1, '%'):>6}{flag}")
    return out
