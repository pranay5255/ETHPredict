"""Acceptance tests for scripts/daily_report/refresh_data.py (offline; fake client)."""

import fcntl
import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from scripts.daily_report import refresh_data as rd
from scripts.daily_report.common import load_dataset

STEP = {"1m": 60_000, "5m": 300_000, "1h": 3_600_000}
NOW = datetime(2026, 12, 3, 10, 2, 30, tzinfo=timezone.utc)


def ms(dt):
    return int(dt.timestamp() * 1000)


class FakeClient:
    base_url = "https://fake.lighter"

    def __init__(self, fail_on=None):
        self.request_count = 0
        self.calls = []
        self.fail_on = fail_on

    def resolve_market_id(self, symbol, market_type="perp"):
        self.request_count += 1
        return {"BTC": 1, "ETH": 0}[symbol]

    def _bars(self, kind, resolution, start, end):
        if self.fail_on == kind:
            raise RuntimeError(f"simulated failure in {kind}")
        step = STEP[resolution]
        self.calls.append((kind, resolution, start, end))
        self.request_count += max(1, math.ceil((end - start) / (500 * step)))
        first = start + (-start) % step
        stamps = np.arange(first, end, step, dtype="int64")
        price = 100.0 + (stamps // step % 50)
        return pd.DataFrame({"timestamp_ms": stamps, "timestamp": pd.to_datetime(stamps, unit="ms"),
                             "open": price, "high": price + 1, "low": price - 1, "close": price + 0.5,
                             "volume": 1.0})

    def fetch_candles_range(self, market_id, resolution, start_timestamp, end_timestamp, **_):
        return self._bars("candles", resolution, start_timestamp, end_timestamp)

    def fetch_mark_price_candles_range(self, market_id, resolution, start_timestamp, end_timestamp, **_):
        return self._bars("mark_price", resolution, start_timestamp, end_timestamp)

    def fetch_fundings_range(self, market_id, resolution, start_timestamp, end_timestamp, **_):
        frame = self._bars("fundings", resolution, start_timestamp, end_timestamp)
        return pd.DataFrame({"timestamp_ms": frame.timestamp_ms, "timestamp": frame.timestamp,
                             "value": 0.0, "rate": 0.0012, "direction": "long"})


@pytest.fixture
def cfg(tmp_path):
    return {"symbols": ["BTC", "ETH"], "lake_root": str(tmp_path / "lake"), "history_days": 2,
            "request_pause_seconds": 0.0, "timezone": "America/New_York",
            "calendar": {"enabled": True, "url": "https://calendar.invalid/week.json",
                         "currencies": ["USD"], "impacts": ["High"]}}


def test_first_run_loads_trailing_history_completed_bars_only(cfg):
    client = FakeClient()
    summary = rd.refresh(cfg, client, NOW)
    for symbol in ("BTC", "ETH"):
        for dataset, interval in (("candles_1m", "1m"), ("candles_5m", "5m"), ("candles_1h", "1h"),
                                  ("mark_price_5m", "5m")):
            frame = load_dataset(cfg["lake_root"], symbol, dataset)
            assert len(frame) > 0, dataset
            assert not frame.timestamp_ms.duplicated().any()
            # Never store an unfinished bar.
            assert frame.timestamp_ms.max() + STEP[interval] <= ms(NOW)
            # Trailing history_days only.
            assert frame.timestamp_ms.min() >= ms(NOW - timedelta(days=2)) - STEP[interval]
        manifest = json.loads((rd.manifest_path(cfg, symbol)).read_text())
        assert manifest["market_id"] == {"BTC": 1, "ETH": 0}[symbol]
        assert manifest["datasets"]["candles_5m"]["duplicates"] == 0
        assert manifest["datasets"]["candles_5m"]["last_timestamp_ms"] == ms(datetime(2026, 12, 3, 9, 55, tzinfo=timezone.utc))
        assert manifest["datasets"]["candles_5m"]["partitions"]  # partition -> sha256
    funding = load_dataset(cfg["lake_root"], "BTC", "fundings_1h")
    assert len(funding) and {"rate", "direction"} <= set(funding.columns)
    assert summary["requests_total"] == client.request_count


def test_second_run_is_incremental(cfg):
    rd.refresh(cfg, FakeClient(), NOW)
    before = {s: load_dataset(cfg["lake_root"], s, "candles_5m") for s in ("BTC", "ETH")}
    client = FakeClient()
    summary = rd.refresh(cfg, client, NOW + timedelta(minutes=30))
    # Market ids come from the manifest; one small request per dataset per symbol at most.
    assert summary["requests_total"] <= 10
    assert summary["symbols"]["BTC"]["datasets"]["candles_5m"]["rows_added"] == 6
    assert summary["symbols"]["BTC"]["datasets"]["candles_1m"]["rows_added"] == 30
    # Requests start after the last stored bar.
    for kind, resolution, start, _ in client.calls:
        assert start >= ms(NOW) - STEP[resolution]
    for symbol in ("BTC", "ETH"):
        after = load_dataset(cfg["lake_root"], symbol, "candles_5m")
        assert not after.timestamp_ms.duplicated().any()
        pd.testing.assert_frame_equal(after.iloc[: len(before[symbol])].reset_index(drop=True),
                                      before[symbol].reset_index(drop=True), check_dtype=False)


def test_rerun_without_new_bars_makes_no_requests(cfg):
    rd.refresh(cfg, FakeClient(), NOW)
    client = FakeClient()
    summary = rd.refresh(cfg, client, NOW + timedelta(seconds=10))
    assert summary["requests_total"] == 0
    assert all(d["rows_added"] == 0 for s in summary["symbols"].values() for d in s["datasets"].values())


def test_interrupted_run_resumes_without_duplicates(cfg):
    with pytest.raises(RuntimeError):
        rd.refresh(cfg, FakeClient(fail_on="mark_price"), NOW)
    rd.refresh(cfg, FakeClient(), NOW)
    for dataset in ("candles_5m", "mark_price_5m", "fundings_1h"):
        frame = load_dataset(cfg["lake_root"], "BTC", dataset)
        assert len(frame) and not frame.timestamp_ms.duplicated().any()


def test_month_boundary_writes_utc_month_partitions(cfg):
    now = datetime(2026, 12, 1, 0, 30, tzinfo=timezone.utc)
    rd.refresh(cfg, FakeClient(), now)
    from pathlib import Path
    names = sorted(p.name for p in (Path(cfg["lake_root"]) / "BTC" / "candles_5m").glob("*.parquet"))
    assert names == ["2026-11.parquet", "2026-12.parquet"]


def test_lock_prevents_concurrent_refresh(cfg):
    path = rd.lock_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(rd.RefreshLocked):
            rd.refresh(cfg, FakeClient(), NOW)


def test_calendar_unavailable_is_recorded_not_invented(cfg):
    def broken(url):
        raise OSError("network down")

    result = rd.refresh_calendar(cfg, NOW, fetcher=broken)
    assert result["status"] == "unavailable"
    assert result["events"] == []
    assert "network down" in result["reason"]
    saved = json.loads(rd.calendar_path(cfg).read_text())
    assert saved["status"] == "unavailable"


def test_calendar_ok_saves_source_events(cfg):
    events = [{"title": "Nonfarm Payrolls", "country": "USD", "date": "2026-12-04T08:30:00-05:00",
               "impact": "High", "forecast": "", "previous": ""}]
    result = rd.refresh_calendar(cfg, NOW, fetcher=lambda url: events)
    assert result["status"] == "ok"
    assert result["events"] == events
    assert result["source"] == cfg["calendar"]["url"]
    # A fresh file (< 6 h old) is reused without another fetch.
    again = rd.refresh_calendar(cfg, NOW + timedelta(hours=1), fetcher=lambda url: pytest.fail("refetched"))
    assert again["status"] == "ok"


def test_calendar_disabled(cfg):
    cfg["calendar"]["enabled"] = False
    result = rd.refresh_calendar(cfg, NOW, fetcher=lambda url: pytest.fail("fetched while disabled"))
    assert result["status"] == "unavailable"
