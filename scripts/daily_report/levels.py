"""ICT session levels, fair-value gaps, liquidity sweeps and the fade-v0 watch-list.

Bars are DataFrames with float columns ``open, high, low, close, volume`` indexed by
tz-aware UTC open time. A bar of length ``interval`` is complete at ``T`` when
``open + interval <= T``; only complete bars are ever used, so every result is causal.
All functions are pure and deterministic and never perform I/O.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from scripts.daily_report.common import window_utc

FIVE_MINUTES = pd.Timedelta(minutes=5)
# "Opposite level" for fade-v0: the other end of the same range (PDH<->PDL, Asia H<->L, ...).
OPPOSITE = {"prior_day_high": "prior_day_low", "prior_week_high": "prior_week_low",
            "asia_high": "asia_low", "london_high": "london_low"}
OPPOSITE.update({low: high for high, low in list(OPPOSITE.items())})

LevelMap = dict[str, dict]


def _utc(value) -> pd.Timestamp:
    """A tz-aware UTC timestamp from any timestamp-like value."""
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _local_midnight(day: date, tz_name: str) -> pd.Timestamp:
    """UTC timestamp of local ``day`` 00:00 (DST-aware)."""
    tz = ZoneInfo(tz_name)
    return pd.Timestamp(datetime.combine(day, time(0), tzinfo=tz)).tz_convert("UTC")


def _completed(bars: pd.DataFrame, delta: pd.Timedelta, as_of: pd.Timestamp) -> pd.DataFrame:
    """Rows whose bar has closed by ``as_of`` (open + delta <= as_of)."""
    if bars is None or not len(bars):
        return bars
    return bars[bars.index + delta <= as_of]


def _range_extremes(
    bars: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    as_of: pd.Timestamp,
    delta: pd.Timedelta,
) -> tuple[float | None, float | None]:
    """High and low of complete bars opening in [start, end), or (None, None)."""
    if end > as_of:
        return None, None
    complete = _completed(bars, delta, as_of)
    if complete is None or not len(complete):
        return None, None
    window = complete[(complete.index >= start) & (complete.index < end)]
    if not len(window):
        return None, None
    return float(window["high"].max()), float(window["low"].min())


def _level(price: float | None, established_at: pd.Timestamp, side: str) -> dict:
    """One level entry; a missing price also has no establishment time."""
    if price is None:
        return {"price": None, "established_at": None, "side": side}
    return {"price": float(price), "established_at": established_at.isoformat(), "side": side}


def session_levels(bars_5m: pd.DataFrame, report_date: date, tz_name: str, as_of) -> LevelMap:
    """Prior session/week extremes plus midnight, Asia and London levels."""
    as_of = _utc(as_of)
    if bars_5m is None:
        bars_5m = pd.DataFrame(
            columns=["open", "high", "low", "close", "volume"],
            index=pd.DatetimeIndex([], tz="UTC"),
        )

    midnight = _local_midnight(report_date, tz_name)
    prior_day_start = _local_midnight(report_date - timedelta(days=1), tz_name)

    monday = report_date - timedelta(days=report_date.weekday())
    week_start = _local_midnight(monday - timedelta(days=7), tz_name)
    week_end = _local_midnight(monday, tz_name)

    asia_start, asia_end = window_utc(report_date, "20:00", "00:00", tz_name)
    london_start, london_end = window_utc(report_date, "02:00", "05:00", tz_name)

    prior_day_high, prior_day_low = _range_extremes(
        bars_5m, prior_day_start, midnight, as_of, FIVE_MINUTES
    )
    prior_week_high, prior_week_low = _range_extremes(
        bars_5m, week_start, week_end, as_of, FIVE_MINUTES
    )
    asia_high, asia_low = _range_extremes(
        bars_5m, asia_start, asia_end, as_of, FIVE_MINUTES
    )
    london_high, london_low = _range_extremes(
        bars_5m, london_start, london_end, as_of, FIVE_MINUTES
    )

    complete = _completed(bars_5m, FIVE_MINUTES, as_of)
    midnight_bar = complete[complete.index == midnight] if complete is not None and len(complete) else None
    midnight_open = float(midnight_bar["open"].iloc[0]) if midnight_bar is not None and len(midnight_bar) else None

    return {
        "prior_day_high": _level(prior_day_high, midnight, "high"),
        "prior_day_low": _level(prior_day_low, midnight, "low"),
        "prior_week_high": _level(prior_week_high, week_end, "high"),
        "prior_week_low": _level(prior_week_low, week_end, "low"),
        "midnight_open": _level(midnight_open, midnight, "open"),
        "asia_high": _level(asia_high, asia_end, "high"),
        "asia_low": _level(asia_low, asia_end, "low"),
        "london_high": _level(london_high, london_end, "high"),
        "london_low": _level(london_low, london_end, "low"),
    }


def level_list(levels: LevelMap) -> list[dict]:
    """Flatten priced high/low levels into a list sorted by dict order."""
    out: list[dict] = []
    for name, item in (levels or {}).items():
        price = item.get("price")
        side = item.get("side")
        if price is None or side not in ("high", "low"):
            continue
        out.append(
            {
                "name": name,
                "price": float(price),
                "side": side,
                "established_at": _utc(item["established_at"]),
            }
        )
    return out


def detect_sweeps(
    bars_5m: pd.DataFrame, levels: list[dict], as_of, lookback_hours: float = 24
) -> list[dict]:
    """Latest wick-through-and-close-back sweep of each level inside the lookback."""
    as_of = _utc(as_of)
    if bars_5m is None or not len(bars_5m) or not levels:
        return []
    complete = _completed(bars_5m, FIVE_MINUTES, as_of)
    if complete is None or not len(complete):
        return []

    earliest = as_of - pd.Timedelta(hours=lookback_hours)
    out: list[dict] = []
    for level in levels:
        price = level.get("price")
        side = level.get("side")
        if price is None or side not in ("high", "low"):
            continue
        price = float(price)
        start = max(earliest, _utc(level["established_at"]))
        window = complete[complete.index >= start]

        latest: tuple[pd.Timestamp, float, float] | None = None
        for ts, row in window.iterrows():
            high, low, close = float(row["high"]), float(row["low"]), float(row["close"])
            if side == "high" and high > price and close < price:
                latest = (ts, high, close)
            elif side == "low" and low < price and close > price:
                latest = (ts, low, close)

        if latest is not None:
            ts, extreme, close = latest
            out.append(
                {
                    "name": level["name"],
                    "price": price,
                    "side": side,
                    "time": ts.isoformat(),
                    "extreme": float(extreme),
                    "close": float(close),
                }
            )

    out.sort(key=lambda item: (pd.Timestamp(item["time"]), item["name"]))
    return out


def detect_fvgs(bars: pd.DataFrame, interval: str, as_of) -> list[dict]:
    """Bullish/bearish fair-value gaps among bars complete at ``as_of``."""
    as_of = _utc(as_of)
    delta = pd.Timedelta(interval)
    if bars is None or not len(bars):
        return []
    frame = _completed(bars, delta, as_of)
    if frame is None or len(frame) < 3:
        return []
    frame = frame.sort_index()

    highs = [float(value) for value in frame["high"]]
    lows = [float(value) for value in frame["low"]]
    out: list[dict] = []

    for i in range(2, len(frame)):
        kind: str | None = None
        low: float | None = None
        high: float | None = None
        if lows[i] > highs[i - 2]:
            kind, low, high = "bullish", highs[i - 2], lows[i]
        elif highs[i] < lows[i - 2]:
            kind, low, high = "bearish", highs[i], lows[i - 2]
        if kind is None:
            continue

        if kind == "bullish":
            filled = any(lows[j] <= low for j in range(i + 1, len(frame)))
        else:
            filled = any(highs[j] >= high for j in range(i + 1, len(frame)))

        created_at = (frame.index[i] + delta).isoformat()
        out.append(
            {
                "timeframe": interval,
                "kind": kind,
                "low": float(low),
                "high": float(high),
                "created_at": created_at,
                "filled": bool(filled),
            }
        )
    return out


def unfilled_fvgs(fvgs: list[dict], price: float | None, max_listed: int = 4) -> list[dict]:
    """Unfilled gaps annotated with distance to ``price``, nearest first."""
    out: list[dict] = []
    for fvg in fvgs or []:
        if fvg.get("filled"):
            continue
        low, high = float(fvg["low"]), float(fvg["high"])
        if price is None:
            distance = float("inf")
        elif low <= price <= high:
            distance = 0.0
        else:
            distance = min(abs(price - low), abs(price - high))
        item = dict(fvg)
        item["distance"] = float(distance)
        out.append(item)

    out.sort(key=lambda item: (item["distance"], pd.Timestamp(item["created_at"])))
    return out[:max_listed]


def _opposite(entry_name: str, priced: list[tuple[str, float]],
              targets: list[tuple[str, float]]) -> tuple[str, float] | None:
    """The entry's paired range level if it lies on the target side of price, else None."""
    pair = OPPOSITE.get(entry_name)
    return next(((name, value) for name, value in targets if name == pair), None)


def fade_candidates(
    price: float | None,
    z: float | None,
    atr: float | None,
    levels: list[dict],
    swept: set[str],
    z_threshold: float,
    stop_atr_mult: float,
    risk_usd: float,
    rule_version: str,
    timeout_hours: float,
    generated_at,
) -> list[dict]:
    """fade-v0 hypothesis candidates for a stretched price (never a trade instruction)."""
    if price is None or z is None or atr is None:
        return []
    price, z, atr = float(price), float(z), float(atr)
    if atr <= 0 or abs(z) < z_threshold:
        return []

    swept = swept or set()
    priced = [
        (level["name"], float(level["price"]))
        for level in (levels or [])
        if level.get("price") is not None
    ]
    # Entries sit on liquidity of the fade side: highs for a short-side fade, lows for a long-side one.
    # Levels given without a "side" (e.g. plain name/price lists) may serve as entries on either side.
    sides = {level["name"]: level.get("side") for level in (levels or [])}

    def entry_ok(name: str, wanted: str) -> bool:
        return sides.get(name) in (None, wanted)

    if z >= z_threshold:
        side = "short"
        entries = [(name, value) for name, value in priced if value > price and entry_ok(name, "high")]
        if not entries:
            return []
        swept_entries = [(name, value) for name, value in entries if name in swept]
        entry_name, entry = min(swept_entries or entries, key=lambda item: item[1])
        targets = [(name, value) for name, value in priced if value < price]
        if not targets:
            return []
        target_name, target = _opposite(entry_name, priced, targets) or max(targets, key=lambda item: item[1])
        stop = entry + stop_atr_mult * atr
    else:
        side = "long"
        entries = [(name, value) for name, value in priced if value < price and entry_ok(name, "low")]
        if not entries:
            return []
        swept_entries = [(name, value) for name, value in entries if name in swept]
        entry_name, entry = max(swept_entries or entries, key=lambda item: item[1])
        targets = [(name, value) for name, value in priced if value > price]
        if not targets:
            return []
        target_name, target = _opposite(entry_name, priced, targets) or min(targets, key=lambda item: item[1])
        stop = entry - stop_atr_mult * atr

    risk_per_unit = abs(entry - stop)
    if risk_per_unit <= 0:
        return []
    size_units = risk_usd / risk_per_unit
    notional_usd = size_units * entry
    valid_until = _utc(generated_at) + pd.Timedelta(hours=timeout_hours)

    return [
        {
            "rule_version": rule_version,
            "side": side,
            "entry": float(entry),
            "stop": float(stop),
            "target": float(target),
            "r_multiple": float(abs(target - entry) / risk_per_unit),
            "size_units": float(size_units),
            "notional_usd": float(notional_usd),
            "risk_usd": float(risk_usd),
            "entry_level": entry_name,
            "target_level": target_name,
            "entry_swept": bool(entry_name in swept),
            "valid_until_utc": valid_until.isoformat(),
        }
    ]
