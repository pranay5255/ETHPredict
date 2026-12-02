"""Incrementally refresh the daily-report lake from public Lighter endpoints.

This module reuses the backfill machinery in ``scripts.lighter_backfill_lake``:
only completed bars are fetched, new rows are merged into UTC monthly
partitions, and a per-market manifest records the last stored timestamp plus
per-dataset request/row counts.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.daily_report.common import (INTERVAL_MS, load_config, load_dataset, to_ms,
                                         write_text_atomic)
from scripts.lighter_backfill_lake import (DATASETS, PoliteLighterClient, conform, fetch,
                                          retrying_session, summarize, write_atomic)
from src.data.lighter_client import DEFAULT_BASE_URL

DATASET_ORDER = ("candles_1m", "candles_5m", "candles_1h", "mark_price_5m", "fundings_1h")
UTC = timezone.utc
CALENDAR_MAX_AGE = timedelta(hours=6)
CALENDAR_HEADERS = {"User-Agent": "ethpredict-daily-report/0.1"}


class RefreshLocked(RuntimeError):
    """Raised when another refresh already holds the lake lock."""


def lock_path(cfg: dict) -> Path:
    """Path of the exclusive lake refresh lock."""
    return Path(cfg["lake_root"]) / ".refresh.lock"


def manifest_path(cfg: dict, symbol: str) -> Path:
    """Path of one market's manifest."""
    return Path(cfg["lake_root"]) / symbol / "_manifest.json"


def calendar_path(cfg: dict) -> Path:
    """Path of the cached economic calendar."""
    return Path(cfg["lake_root"]) / "_calendar" / "latest.json"


def _read_json(path: Path) -> dict | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _merge_partitions(directory: Path, frame: pd.DataFrame) -> None:
    """Merge new rows into UTC monthly partitions, keeping existing rows on a clash."""
    if not len(frame):
        return
    frame = frame.reset_index(drop=True)
    months = pd.to_datetime(frame["timestamp_ms"].astype("int64"), unit="ms", utc=True).dt.strftime("%Y-%m")
    for month, additions in frame.groupby(months, sort=True):
        path = directory / f"{month}.parquet"
        if path.exists():
            existing = pd.read_parquet(path)
            merged = pd.concat([existing, additions], ignore_index=True)
        else:
            merged = additions
        merged = (merged.drop_duplicates("timestamp_ms", keep="first")
                        .sort_values("timestamp_ms").reset_index(drop=True))
        write_atomic(merged, path)


def _market_id(cfg: dict, client, symbol: str) -> int:
    """Reuse the manifest market id when present, otherwise resolve it once."""
    manifest = _read_json(manifest_path(cfg, symbol))
    if manifest and "market_id" in manifest:
        return int(manifest["market_id"])
    return client.resolve_market_id(symbol, "perp")


def _refresh_symbol(cfg: dict, client, symbol: str, now: datetime) -> tuple[dict, dict]:
    """Refresh all datasets of one symbol; return (summary, manifest)."""
    root = Path(cfg["lake_root"])
    market_id = _market_id(cfg, client, symbol)
    now_ms = to_ms(now)
    history_ms = int(cfg["history_days"]) * 86_400_000
    results: dict[str, dict] = {}
    last_stamps: dict[str, int | None] = {}

    for name in DATASET_ORDER:
        kind, resolution = DATASETS[name]
        interval = INTERVAL_MS[resolution]
        directory = root / symbol / name
        existing = load_dataset(root, symbol, name)

        end_ms = (now_ms // interval) * interval
        if len(existing):
            start_ms = int(existing["timestamp_ms"].max()) + interval
        else:
            start_ms = ((now_ms - history_ms) // interval) * interval

        before = getattr(client, "request_count", 0)
        rows_added = 0
        last_stamp = int(existing["timestamp_ms"].max()) if len(existing) else None

        if end_ms > start_ms:
            frame = fetch(client, kind, market_id, resolution, start_ms, end_ms)
            if frame is not None and len(frame):
                frame = frame[(frame["timestamp_ms"] >= start_ms) & (frame["timestamp_ms"] < end_ms)]
            if frame is not None and len(frame):
                frame = conform(frame, kind, market_id, symbol)
                frame = frame.drop_duplicates("timestamp_ms", keep="first")
                known = set(existing["timestamp_ms"]) if len(existing) else set()
                additions = frame[~frame["timestamp_ms"].isin(known)]
                rows_added = int(len(additions))
                if rows_added:
                    _merge_partitions(directory, additions)
                    last_stamp = int(additions["timestamp_ms"].max())

        results[name] = {
            "requests": getattr(client, "request_count", 0) - before,
            "rows_added": rows_added,
            "last_timestamp_ms": last_stamp,
        }
        last_stamps[name] = last_stamp

    manifest = {
        "symbol": symbol,
        "market_id": market_id,
        "market_type": "perp",
        "source": client.base_url,
        "refreshed_at_utc": now.isoformat(),
        "history_days": cfg["history_days"],
        "datasets": {
            name: {**summarize(root / symbol / name, DATASETS[name][1]),
                   "last_timestamp_ms": last_stamps[name]}
            for name in DATASET_ORDER
        },
        "last_run": {
            name: {"requests": results[name]["requests"], "rows_added": results[name]["rows_added"]}
            for name in DATASET_ORDER
        },
    }
    write_text_atomic(manifest_path(cfg, symbol), json.dumps(manifest, indent=2) + "\n")
    return results, manifest


def refresh(cfg: dict, client, now: datetime, symbols: list[str] | None = None) -> dict:
    """Incrementally refresh completed bars for the requested symbols."""
    lock = lock_path(cfg)
    lock.parent.mkdir(parents=True, exist_ok=True)
    handle = open(lock, "a+")
    start_count = getattr(client, "request_count", 0)
    acquired = False
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except BlockingIOError as exc:
            raise RefreshLocked(f"another refresh holds {lock}") from exc

        summary: dict[str, dict] = {}
        for raw_symbol in (symbols or cfg["symbols"]):
            symbol = str(raw_symbol).upper()
            results, _ = _refresh_symbol(cfg, client, symbol, now)
            summary[symbol] = {
                "market_id": _read_json(manifest_path(cfg, symbol))["market_id"],
                "datasets": {
                    name: {
                        "requests": results[name]["requests"],
                        "rows_added": results[name]["rows_added"],
                        "last_timestamp_ms": results[name]["last_timestamp_ms"],
                    }
                    for name in DATASET_ORDER
                },
            }
        return {
            "now_utc": now.isoformat(),
            "requests_total": getattr(client, "request_count", 0) - start_count,
            "symbols": summary,
        }
    finally:
        try:
            if acquired:
                fcntl.flock(handle, fcntl.LOCK_UN)
        finally:
            handle.close()


def _fetch_calendar(url: str) -> list:
    """Fetch one calendar payload; the endpoint must return a JSON list."""
    response = requests.get(url, timeout=20, headers=CALENDAR_HEADERS)
    response.raise_for_status()
    events = response.json()
    if not isinstance(events, list):
        raise ValueError("calendar payload is not a list")
    return events


def _calendar_is_fresh(saved: dict | None, now: datetime) -> bool:
    if not saved or saved.get("status") != "ok":
        return False
    try:
        fetched = datetime.fromisoformat(saved["fetched_at_utc"])
    except (KeyError, TypeError, ValueError):
        return False
    if fetched.tzinfo is None:
        fetched = fetched.replace(tzinfo=UTC)
    return timedelta(0) <= now - fetched <= CALENDAR_MAX_AGE


def refresh_calendar(cfg: dict, now: datetime, fetcher: Callable[[str], list] | None = None) -> dict:
    """Refresh the economic calendar, reusing a cache younger than six hours."""
    path = calendar_path(cfg)
    cal = cfg.get("calendar", {})
    if not cal.get("enabled"):
        saved = {"status": "unavailable", "reason": "calendar disabled",
                 "source": cal.get("url"), "fetched_at_utc": now.isoformat(), "events": []}
        write_text_atomic(path, json.dumps(saved, indent=2) + "\n")
        return saved

    cached = _read_json(path)
    if _calendar_is_fresh(cached, now):
        return cached

    url = cal["url"]
    try:
        events = (fetcher or _fetch_calendar)(url)
        if not isinstance(events, list):
            raise ValueError("calendar payload is not a list")
        saved = {"status": "ok", "source": url, "fetched_at_utc": now.isoformat(), "events": events}
    except Exception as exc:  # noqa: BLE001 - record any failure instead of inventing events
        saved = {"status": "unavailable", "source": url, "fetched_at_utc": now.isoformat(),
                 "reason": str(exc), "events": []}
    write_text_atomic(path, json.dumps(saved, indent=2) + "\n")
    return saved


class CountingClient(PoliteLighterClient):
    """Polite client that counts every HTTP request it makes."""

    request_count = 0
    challenge_waits = (60, 180)

    def _get(self, path, params=None):
        self.request_count += 1
        return super()._get(path, params)


def _backfill_running() -> bool:
    """True when a lighter backfill other than this process is running."""
    try:
        # Match only Python processes running the backfill, not shells or agents whose
        # command line merely mentions the script name.
        result = subprocess.run(["pgrep", "-f", r"^[^ ]*python[0-9.]* .*lighter_backfill_lake"],
                                capture_output=True, text=True, check=False)
    except OSError:
        return False
    pids = {int(token) for token in result.stdout.split() if token.isdigit()}
    pids.discard(os.getpid())
    return bool(pids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally refresh the daily-report lake")
    parser.add_argument("--config", default=None)
    parser.add_argument("--symbols", nargs="+", default=None)
    parser.add_argument("--no-calendar", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pause = max(0.6, float(cfg["request_pause_seconds"]))
    if _backfill_running():
        pause = max(pause, 1.5)
    client = CountingClient(base_url=DEFAULT_BASE_URL, request_pause_seconds=pause,
                            session=retrying_session())
    now = datetime.now(UTC)

    try:
        summary = refresh(cfg, client, now, symbols=args.symbols)
    except RefreshLocked as exc:
        print(json.dumps({"error": "refresh locked", "detail": str(exc)}, indent=2))
        raise SystemExit(3)

    if args.no_calendar:
        calendar = {"status": "unavailable", "reason": "calendar disabled by --no-calendar"}
    else:
        saved = refresh_calendar(cfg, now)
        calendar = {"status": saved.get("status"), "reason": saved.get("reason")}

    print(json.dumps({**summary, "calendar": calendar}, indent=2))


if __name__ == "__main__":
    main()
