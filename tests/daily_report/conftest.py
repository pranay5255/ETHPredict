"""Deterministic synthetic lake for daily-report tests (no network, no real data)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BASE = {"BTC": 90_000.0, "ETH": 3_000.0}


def synthetic_5m(symbol: str, start: str, end: str, seed: int) -> pd.DataFrame:
    index = pd.date_range(start, end, freq="5min", tz="UTC", inclusive="left")
    steps_rng, spread_rng, volume_rng = (np.random.default_rng([seed, k]) for k in range(3))
    n = len(index)
    t = np.arange(n)
    # Slow trend + daily cycle + volatility clustering; deterministic for a seed.
    vol = 0.0012 * (1 + 0.5 * np.sin(2 * np.pi * t / (288 * 9)))
    steps = steps_rng.standard_normal(n) * vol + 0.00002 + 0.0004 * np.sin(2 * np.pi * t / 288) / 288
    close = BASE[symbol] * np.exp(np.cumsum(steps))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(spread_rng.standard_normal(n)) * vol * close * 0.6
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    frame = pd.DataFrame({"timestamp_ms": index.as_unit("ms").asi8, "open": open_, "high": high, "low": low,
                          "close": close, "volume": 1.0 + volume_rng.random(n)})
    return frame.round({"open": 4, "high": 4, "low": 4, "close": 4, "volume": 6})


def aggregate(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    index = pd.to_datetime(frame.timestamp_ms, unit="ms", utc=True)
    g = frame.set_axis(index).resample(rule)
    out = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(), "close": g.close.last(),
                        "volume": g.volume.sum()}).dropna()
    out.insert(0, "timestamp_ms", out.index.as_unit("ms").asi8)
    return out.reset_index(drop=True)


def write_partitions(frame: pd.DataFrame, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    months = pd.to_datetime(frame.timestamp_ms, unit="ms", utc=True).dt.strftime("%Y-%m")
    for month, part in frame.groupby(months):
        part.reset_index(drop=True).to_parquet(directory / f"{month}.parquet", index=False)


def build_synthetic_lake(root: Path, start="2026-08-01T00:00Z", end="2026-12-03T10:40Z", symbols=("BTC", "ETH")):
    for seed, symbol in enumerate(symbols, start=7):
        five = synthetic_5m(symbol, start, end, seed)
        write_partitions(five, root / symbol / "candles_5m")
        write_partitions(five, root / symbol / "mark_price_5m")
        write_partitions(aggregate(five, "1h"), root / symbol / "candles_1h")
        hours = aggregate(five, "1h")[["timestamp_ms"]].copy()
        phase = np.arange(len(hours))
        hours["rate"] = np.round(0.0012 + 0.0008 * np.sin(phase / 50.0), 6)
        hours["direction"] = np.where(np.sin(phase / 50.0) > -0.6, "long", "short")
        hours["value"] = 0.0
        write_partitions(hours, root / symbol / "fundings_1h")
    calendar = {"status": "ok", "source": "https://calendar.invalid/week.json",
                "fetched_at_utc": "2026-12-03T09:00:00+00:00",
                "events": [
                    {"title": "Unemployment Claims", "country": "USD", "date": "2026-12-03T08:30:00-05:00",
                     "impact": "High", "forecast": "225K", "previous": "221K"},
                    {"title": "ISM Services PMI", "country": "USD", "date": "2026-12-03T10:00:00-05:00",
                     "impact": "Medium", "forecast": "", "previous": ""},
                    {"title": "Low impact item", "country": "USD", "date": "2026-12-03T11:00:00-05:00",
                     "impact": "Low", "forecast": "", "previous": ""},
                    {"title": "German Factory Orders", "country": "EUR", "date": "2026-12-03T02:00:00-05:00",
                     "impact": "High", "forecast": "", "previous": ""},
                    {"title": "Nonfarm Payrolls", "country": "USD", "date": "2026-12-04T08:30:00-05:00",
                     "impact": "High", "forecast": "", "previous": ""},
                ]}
    (root / "_calendar").mkdir(parents=True, exist_ok=True)
    (root / "_calendar" / "latest.json").write_text(json.dumps(calendar), encoding="utf-8")
    return root


@pytest.fixture
def report_cfg(tmp_path):
    lake = build_synthetic_lake(tmp_path / "lake")
    return {
        "timezone": "America/New_York", "ny_session_open": "07:00", "deliver_minutes_before": 60,
        "generate_minutes_before_delivery": 20, "session_hours": 3, "symbols": ["BTC", "ETH"],
        "home": str(tmp_path), "lake_root": str(lake), "reports_root": str(tmp_path / "reports"),
        "logs_root": str(tmp_path / "logs"), "history_days": 120, "request_pause_seconds": 0.6,
        "max_5m_staleness_minutes": 10,
        "calendar": {"enabled": True, "url": "https://calendar.invalid/week.json", "currencies": ["USD"],
                     "impacts": ["High", "Medium"]},
        "risk_per_trade_usd": 50, "fvg_max_listed": 4,
        "fade": {"rule_version": "fade-v0", "z_threshold": 1.5, "stop_atr_mult": 1.5, "timeout_hours": 72},
        "har": {"fit_days": 90, "qlike_days": 30},
        "telegram_target": "telegram",
        "narrative": {"enabled": False, "model": "x", "timeout_seconds": 60},
    }
