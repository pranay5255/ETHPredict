"""Shared config, clock and lake helpers for the daily NY-session report.

All times are handled as aware datetimes. Wall-clock times come from
``cfg["timezone"]`` (America/New_York by default), never from the server's local zone.
Bars are keyed by their *open* time in UTC milliseconds (``timestamp_ms``), the way
Lighter returns them. A bar is complete once ``open + interval <= as_of``.

Run ``python -m scripts.daily_report.common --print-schedule`` to see today's times
and the cron expression the scheduler should use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "daily_report.yaml"
INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "1h": 3_600_000, "4h": 14_400_000}
DATASETS = {
    "candles_1m": "1m",
    "candles_5m": "5m",
    "candles_1h": "1h",
    "mark_price_5m": "5m",
    "fundings_1h": "1h",
}
EVIDENCE_LABELS = ("descriptive", "hypothesis", "baseline-under-test", "validated")
UTC = timezone.utc


def load_config(path: str | Path | None = None) -> dict:
    """Load the YAML config and resolve storage paths against DAILY_REPORT_HOME."""
    path = Path(path or os.environ.get("DAILY_REPORT_CONFIG") or DEFAULT_CONFIG)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    home = Path(os.environ.get("DAILY_REPORT_HOME") or REPO_ROOT)
    cfg["home"] = str(home)
    for key, default in (("lake_root", "data/lake/live_report"), ("reports_root", "reports"),
                         ("logs_root", "logs/daily_report")):
        cfg[key] = str(home / cfg.get(key, default))
    cfg["symbols"] = [str(symbol).upper() for symbol in cfg["symbols"]]
    return cfg


def parse_hhmm(value: str) -> time:
    hours, minutes = str(value).split(":")
    return time(int(hours), int(minutes))


@dataclass(frozen=True)
class Schedule:
    report_date: date
    session_open: datetime
    delivery: datetime
    generation: datetime
    session_end: datetime

    def as_dict(self) -> dict:
        out = {"report_date": self.report_date.isoformat()}
        for name in ("session_open", "delivery", "generation", "session_end"):
            value = getattr(self, name)
            out[f"{name}_local"] = value.isoformat()
            out[f"{name}_utc"] = value.astimezone(UTC).isoformat()
        return out


def schedule_for(report_date: date, cfg: dict) -> Schedule:
    """Session open, delivery and generation times for one ET calendar day.

    Offsets are applied on the local wall clock, so delivery is 06:00 ET on both
    sides of a DST change (11:00 UTC in winter, 10:00 UTC in summer).
    """
    tz = ZoneInfo(cfg["timezone"])
    session_open = datetime.combine(report_date, parse_hhmm(cfg["ny_session_open"]), tzinfo=tz)
    delivery = (session_open.replace(tzinfo=None) - timedelta(minutes=int(cfg["deliver_minutes_before"]))).replace(tzinfo=tz)
    generation = (delivery.replace(tzinfo=None)
                  - timedelta(minutes=int(cfg.get("generate_minutes_before_delivery", 20)))).replace(tzinfo=tz)
    session_end = (session_open.replace(tzinfo=None) + timedelta(hours=float(cfg.get("session_hours", 3)))).replace(tzinfo=tz)
    return Schedule(report_date, session_open, delivery, generation, session_end)


def cron_expression(cfg: dict) -> str:
    """Daily cron expression (minute hour) of the generation time, in cfg timezone."""
    generation = schedule_for(date(2027, 1, 4), cfg).generation
    return f"{generation.minute} {generation.hour} * * *"


def report_date_for(now: datetime, cfg: dict) -> date:
    """The local calendar date of ``now`` in the configured timezone."""
    return now.astimezone(ZoneInfo(cfg["timezone"])).date()


def window_utc(report_date: date, start_hhmm: str, end_hhmm: str, tz_name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """A local-time window that ends on ``report_date`` at ``end_hhmm``.

    If ``start_hhmm >= end_hhmm`` the window crosses midnight and starts on the
    previous day, e.g. Asia 20:00-00:00 for report day D is D-1 20:00 to D 00:00.
    Returned as UTC timestamps [start, end).
    """
    tz = ZoneInfo(tz_name)
    start_t, end_t = parse_hhmm(start_hhmm), parse_hhmm(end_hhmm)
    end = datetime.combine(report_date, end_t, tzinfo=tz)
    start_day = report_date - timedelta(days=1) if start_t >= end_t else report_date
    start = datetime.combine(start_day, start_t, tzinfo=tz)
    return pd.Timestamp(start).tz_convert("UTC"), pd.Timestamp(end).tz_convert("UTC")


def to_ms(value) -> int:
    ts = pd.Timestamp(value)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return int(ts.as_unit("ns").value // 1_000_000)


def load_dataset(lake_root: str | Path, symbol: str, dataset: str) -> pd.DataFrame:
    """All partitions of one dataset, sorted by timestamp_ms, duplicates dropped."""
    directory = Path(lake_root) / symbol / dataset
    parts = sorted(directory.glob("*.parquet"))
    frames = [pd.read_parquet(part) for part in parts]
    frames = [frame for frame in frames if len(frame)]
    if not frames:
        return pd.DataFrame(columns=["timestamp_ms"])
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates("timestamp_ms", keep="last").sort_values("timestamp_ms").reset_index(drop=True)
    return out


def completed(frame: pd.DataFrame, interval: str, as_of) -> pd.DataFrame:
    """Rows whose bar has closed by ``as_of`` (open + interval <= as_of)."""
    if frame is None or not len(frame):
        return pd.DataFrame(columns=list(frame.columns) if frame is not None else ["timestamp_ms"])
    limit = to_ms(as_of) - INTERVAL_MS[interval]
    return frame[frame["timestamp_ms"] <= limit].reset_index(drop=True)


def to_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """OHLCV frame indexed by UTC open time (tz-aware), float columns."""
    columns = ["open", "high", "low", "close", "volume"]
    if frame is None or not len(frame):
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], tz="UTC", name="open_time"))
    out = frame.copy()
    for column in columns:
        out[column] = pd.to_numeric(out.get(column, 0.0), errors="coerce").astype("float64")
    index = pd.to_datetime(out["timestamp_ms"].astype("int64"), unit="ms", utc=True)
    out = out[columns].set_axis(pd.DatetimeIndex(index, name="open_time"))
    return out.sort_index()


def _aggregate(bars: pd.DataFrame, keys) -> pd.DataFrame:
    grouped = bars.groupby(keys)
    out = pd.DataFrame({
        "open": grouped["open"].first(),
        "high": grouped["high"].max(),
        "low": grouped["low"].min(),
        "close": grouped["close"].last(),
        "volume": grouped["volume"].sum(),
        "n": grouped["close"].size(),
    })
    return out


def bars_4h(bars_1h: pd.DataFrame, as_of) -> pd.DataFrame:
    """UTC-aligned 4h bars from 1h bars; only 4h bars fully closed by ``as_of``."""
    if not len(bars_1h):
        return bars_1h.assign(n=pd.Series(dtype="int64"))
    keys = bars_1h.index.floor("4h")
    out = _aggregate(bars_1h, keys)
    out.index.name = "open_time"
    as_of = pd.Timestamp(as_of).tz_convert("UTC")
    return out[(out.index + pd.Timedelta(hours=4) <= as_of) & (out["n"] >= 3)]


def daily_bars(bars_1h: pd.DataFrame, tz_name: str, as_of) -> pd.DataFrame:
    """Daily bars on local (ET) midnight boundaries, only days closed by ``as_of``.

    Index is the local calendar date (``datetime.date``). DST days hold 23 or 25 hourly
    bars; a day needs at least 20 bars to count.
    """
    if not len(bars_1h):
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "n"])
    tz = ZoneInfo(tz_name)
    local_dates = bars_1h.index.tz_convert(tz).date
    out = _aggregate(bars_1h, local_dates)
    as_of = pd.Timestamp(as_of).tz_convert(tz)
    closed = [datetime.combine(day + timedelta(days=1), time(0), tzinfo=tz) <= as_of for day in out.index]
    out = out[closed]
    out.index.name = "date"
    return out[out["n"] >= 20]


def frame_hash(*frames: pd.DataFrame) -> str:
    """Stable sha256 of the given frames' contents (row order and values)."""
    digest = hashlib.sha256()
    for frame in frames:
        if frame is None or not len(frame):
            digest.update(b"<empty>")
            continue
        digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def write_text_atomic(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the configured report schedule")
    parser.add_argument("--config", default=None)
    parser.add_argument("--date", default=None, help="Local report date, YYYY-MM-DD (default: today in cfg timezone)")
    parser.add_argument("--print-schedule", action="store_true")
    parser.add_argument("--print-cron", action="store_true")
    parser.add_argument("--field", default=None, help="Print one schedule field, e.g. delivery_utc")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.print_cron:
        print(cron_expression(cfg))
        return
    day = date.fromisoformat(args.date) if args.date else report_date_for(datetime.now(UTC), cfg)
    sched = schedule_for(day, cfg).as_dict()
    if args.field:
        print(sched[args.field])
        return
    print(json.dumps({**sched, "timezone": cfg["timezone"], "cron": cron_expression(cfg)}, indent=2))


if __name__ == "__main__":
    main()
