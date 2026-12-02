from datetime import date, datetime, timezone

import pandas as pd
import pytest

from scripts.daily_report.common import (bars_4h, completed, cron_expression, daily_bars, load_config,
                                         report_date_for, schedule_for, to_bars, window_utc)

CFG = {"timezone": "America/New_York", "ny_session_open": "07:00", "deliver_minutes_before": 60,
       "generate_minutes_before_delivery": 20, "session_hours": 3}


def utc(text):
    return datetime.fromisoformat(text).astimezone(timezone.utc)


@pytest.mark.parametrize("day, delivery_utc, generation_utc", [
    (date(2026, 10, 31), "2026-10-31T10:00:00+00:00", "2026-10-31T09:40:00+00:00"),  # EDT
    (date(2026, 11, 1), "2026-11-01T11:00:00+00:00", "2026-11-01T10:40:00+00:00"),   # fall back day: EST
    (date(2026, 11, 2), "2026-11-02T11:00:00+00:00", "2026-11-02T10:40:00+00:00"),
    (date(2027, 3, 13), "2027-03-13T11:00:00+00:00", "2027-03-13T10:40:00+00:00"),   # EST
    (date(2027, 3, 14), "2027-03-14T10:00:00+00:00", "2027-03-14T09:40:00+00:00"),   # spring forward day: EDT
    (date(2027, 3, 15), "2027-03-15T10:00:00+00:00", "2027-03-15T09:40:00+00:00"),
])
def test_delivery_is_0600_new_york_across_dst(day, delivery_utc, generation_utc):
    sched = schedule_for(day, CFG)
    assert sched.delivery.strftime("%H:%M") == "06:00"
    assert sched.generation.strftime("%H:%M") == "05:40"
    assert sched.delivery.astimezone(timezone.utc) == utc(delivery_utc)
    assert sched.generation.astimezone(timezone.utc) == utc(generation_utc)


def test_session_open_change_moves_delivery_and_cron():
    cfg = {**CFG, "ny_session_open": "09:30"}
    sched = schedule_for(date(2027, 1, 5), cfg)
    assert sched.delivery.strftime("%H:%M") == "08:30"
    assert cron_expression(cfg) == "10 8 * * *"
    assert cron_expression(CFG) == "40 5 * * *"


def test_report_date_uses_new_york_not_server_zone():
    # 03:30 UTC on Dec 3 is still Dec 2 in New York.
    assert report_date_for(utc("2026-12-03T03:30:00+00:00"), CFG) == date(2026, 12, 2)
    assert report_date_for(utc("2026-12-03T10:40:00+00:00"), CFG) == date(2026, 12, 3)


def test_asia_window_crosses_midnight():
    start, end = window_utc(date(2026, 12, 3), "20:00", "00:00", "America/New_York")
    assert start == pd.Timestamp("2026-12-03T01:00:00Z")  # Dec 2 20:00 EST
    assert end == pd.Timestamp("2026-12-03T05:00:00Z")    # Dec 3 00:00 EST
    start, end = window_utc(date(2026, 12, 3), "02:00", "05:00", "America/New_York")
    assert (start, end) == (pd.Timestamp("2026-12-03T07:00:00Z"), pd.Timestamp("2026-12-03T10:00:00Z"))


def test_asia_window_on_dst_change_night():
    # Night of Mar 13 -> Mar 14 2027: 20:00 EST (UTC-5) to 00:00 EST; the jump is at 02:00.
    start, end = window_utc(date(2027, 3, 14), "20:00", "00:00", "America/New_York")
    assert (start, end) == (pd.Timestamp("2027-03-14T01:00:00Z"), pd.Timestamp("2027-03-14T05:00:00Z"))
    # London on the spring-forward day is already EDT (UTC-4).
    start, end = window_utc(date(2027, 3, 14), "02:00", "05:00", "America/New_York")
    assert end == pd.Timestamp("2027-03-14T09:00:00Z")


def _hourly(start, hours):
    stamps = pd.date_range(start, periods=hours, freq="1h", tz="UTC")
    return pd.DataFrame({"timestamp_ms": stamps.as_unit("ms").asi8, "open": 1.0, "high": 2.0, "low": 0.5,
                         "close": 1.5, "volume": 1.0})


def test_completed_drops_open_bar():
    frame = _hourly("2026-12-03T00:00Z", 5)
    out = completed(frame, "1h", pd.Timestamp("2026-12-03T04:30Z"))
    assert len(out) == 4  # 04:00 bar still open


def test_daily_bars_on_et_midnight_and_dst_day():
    bars = to_bars(_hourly("2026-10-30T04:00Z", 24 * 4))  # Oct 30 00:00 EDT onwards
    days = daily_bars(bars, "America/New_York", pd.Timestamp("2026-11-03T00:00Z"))
    assert list(days.index) == [date(2026, 10, 30), date(2026, 10, 31), date(2026, 11, 1)]
    assert days.loc[date(2026, 11, 1), "n"] == 25  # fall-back day has 25 hours


def test_bars_4h_only_complete():
    bars = to_bars(_hourly("2026-12-03T00:00Z", 10))
    out = bars_4h(bars, pd.Timestamp("2026-12-03T10:00Z"))
    assert list(out.index) == [pd.Timestamp("2026-12-03T00:00Z"), pd.Timestamp("2026-12-03T04:00Z")]


def test_load_config_resolves_home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAILY_REPORT_HOME", str(tmp_path))
    cfg = load_config()
    assert cfg["lake_root"] == str(tmp_path / "data/lake/live_report")
    assert cfg["symbols"] == ["BTC", "ETH"]
    assert cron_expression(cfg) == "40 5 * * *"
