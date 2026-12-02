"""Acceptance tests for scripts/daily_report/levels.py (ICT levels, FVGs, sweeps, fade-v0)."""

from datetime import date

import pandas as pd
import pytest

from scripts.daily_report import levels as lv

TZ = "America/New_York"
D = date(2026, 12, 3)  # Thursday, EST (UTC-5)
AS_OF = pd.Timestamp("2026-12-03T10:40Z")  # 05:40 ET


def flat_5m(start="2026-11-20T00:00Z", end="2026-12-03T12:00Z"):
    index = pd.date_range(start, end, freq="5min", tz="UTC", inclusive="left")
    return pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1.0}, index=index)


def setbar(frame, ts, **values):
    for key, value in values.items():
        frame.loc[pd.Timestamp(ts), key] = value


@pytest.fixture
def b5():
    b = flat_5m()
    setbar(b, "2026-11-25T12:00Z", high=130.0)   # prior week (Nov 23-30 ET)
    setbar(b, "2026-11-27T12:00Z", low=80.0)
    setbar(b, "2026-12-02T15:00Z", high=110.0)   # prior day (Dec 2 ET)
    setbar(b, "2026-12-02T18:00Z", low=95.0)
    setbar(b, "2026-12-03T02:00Z", high=104.0)   # Asia: Dec 2 20:00 - Dec 3 00:00 ET
    setbar(b, "2026-12-03T03:00Z", low=98.0)
    setbar(b, "2026-12-03T05:00Z", open=101.0)   # midnight ET open
    setbar(b, "2026-12-03T06:00Z", high=111.0, close=109.0)  # sweep of prior day high (close back inside)
    setbar(b, "2026-12-03T06:30Z", high=112.0, close=111.0)  # breaks and holds: not a sweep
    setbar(b, "2026-12-03T06:35Z", close=100.0)
    setbar(b, "2026-12-03T08:00Z", high=106.0)   # London: 02:00-05:00 ET
    setbar(b, "2026-12-03T09:00Z", low=97.0)     # also sweeps Asia low 98
    return b


def test_session_levels(b5):
    levels = lv.session_levels(b5, D, TZ, AS_OF)
    price = {name: item["price"] for name, item in levels.items()}
    assert price["prior_day_high"] == 110.0 and price["prior_day_low"] == 95.0
    assert price["prior_week_high"] == 130.0 and price["prior_week_low"] == 80.0
    assert price["asia_high"] == 104.0 and price["asia_low"] == 98.0
    assert price["london_high"] == 106.0 and price["london_low"] == 97.0
    assert price["midnight_open"] == 101.0
    assert levels["prior_day_high"]["side"] == "high" and levels["asia_low"]["side"] == "low"
    assert levels["midnight_open"]["side"] == "open"
    assert pd.Timestamp(levels["london_high"]["established_at"]) == pd.Timestamp("2026-12-03T10:00Z")
    assert pd.Timestamp(levels["prior_day_high"]["established_at"]) == pd.Timestamp("2026-12-03T05:00Z")


def test_session_levels_unfinished_window_is_none(b5):
    levels = lv.session_levels(b5, D, TZ, pd.Timestamp("2026-12-03T08:30Z"))  # 03:30 ET: London running
    assert levels["london_high"]["price"] is None and levels["london_low"]["price"] is None
    assert levels["asia_high"]["price"] == 104.0


def test_session_levels_missing_data_is_none():
    levels = lv.session_levels(flat_5m("2026-12-03T06:00Z"), D, TZ, AS_OF)
    assert levels["prior_day_high"]["price"] is None
    assert levels["asia_high"]["price"] is None
    empty = lv.session_levels(flat_5m().iloc[:0], D, TZ, AS_OF)
    assert all(item["price"] is None for item in empty.values())


def test_sweeps(b5):
    levels = lv.level_list(lv.session_levels(b5, D, TZ, AS_OF))
    sweeps = lv.detect_sweeps(b5, levels, AS_OF, lookback_hours=24)
    by_name = {s["name"]: s for s in sweeps}
    # 08:00Z (London) wicks above the Asia high 104 and closes back at 100: also a sweep.
    assert set(by_name) == {"prior_day_high", "asia_high", "asia_low"}
    assert pd.Timestamp(by_name["prior_day_high"]["time"]) == pd.Timestamp("2026-12-03T06:00Z")
    assert by_name["prior_day_high"]["side"] == "high" and by_name["prior_day_high"]["extreme"] == 111.0
    assert pd.Timestamp(by_name["asia_low"]["time"]) == pd.Timestamp("2026-12-03T09:00Z")


def test_sweeps_are_causal(b5):
    levels = lv.level_list(lv.session_levels(b5, D, TZ, AS_OF))
    before = lv.detect_sweeps(b5, levels, AS_OF)
    future = b5.copy()
    setbar(future, "2026-12-03T11:00Z", low=90.0, close=99.0)  # after as_of: sweeps prior-day low
    setbar(future, "2026-12-03T10:40Z", high=150.0, close=100.0)  # bar still open at as_of
    assert lv.detect_sweeps(future, levels, AS_OF) == before


def fvg_bars():
    rows = [  # high, low
        (100, 95), (108, 99), (112, 104),   # bar2 closes a bullish FVG [100, 104]
        (113, 106), (110, 102), (109, 99.5),  # bar5 low 99.5 <= 100 fills it
        (105, 98), (99.6, 90), (95, 88),    # bar8 closes a bearish FVG [95, 98]
    ]
    index = pd.date_range("2026-12-02T00:00Z", periods=len(rows), freq="1h", tz="UTC")
    frame = pd.DataFrame(rows, columns=["high", "low"], index=index, dtype=float)
    frame["open"] = (frame.high + frame.low) / 2
    frame["close"] = frame["open"]
    frame["volume"] = 1.0
    return frame


def test_fvg_detection_and_fill():
    bars = fvg_bars()
    fvgs = lv.detect_fvgs(bars, "1h", pd.Timestamp("2026-12-02T09:00Z"))
    assert [(f["kind"], f["low"], f["high"], f["filled"]) for f in fvgs] == [
        ("bullish", 100.0, 104.0, True), ("bearish", 95.0, 98.0, False)]
    assert pd.Timestamp(fvgs[0]["created_at"]) == pd.Timestamp("2026-12-02T03:00Z")  # close of third candle
    assert fvgs[0]["timeframe"] == "1h"
    unfilled = lv.unfilled_fvgs(fvgs, price=91.0, max_listed=4)
    assert [(f["kind"], f["low"]) for f in unfilled] == [("bearish", 95.0)]


def test_fvg_needs_third_candle_closed():
    bars = fvg_bars()
    assert lv.detect_fvgs(bars, "1h", pd.Timestamp("2026-12-02T02:59Z")) == []
    assert len(lv.detect_fvgs(bars, "1h", pd.Timestamp("2026-12-02T03:00Z"))) == 1


def test_fvg_is_causal():
    bars = fvg_bars()
    as_of = pd.Timestamp("2026-12-02T05:00Z")  # after bar4 closes, before the fill
    prefix = lv.detect_fvgs(bars.iloc[:5], "1h", as_of)
    full = lv.detect_fvgs(bars, "1h", as_of)
    assert prefix == full
    assert full[0]["filled"] is False


LEVELS = [{"name": "prior_day_high", "price": 110.0}, {"name": "asia_high", "price": 104.0},
          {"name": "london_low", "price": 97.0}, {"name": "prior_day_low", "price": 95.0}]
GEN = pd.Timestamp("2026-12-03T10:40Z")


def fade(z, swept, price=101.0):
    return lv.fade_candidates(price=price, z=z, atr=4.0, levels=LEVELS, swept=swept, z_threshold=1.5,
                              stop_atr_mult=1.5, risk_usd=50.0, rule_version="fade-v0", timeout_hours=72,
                              generated_at=GEN)


def test_fade_short_prefers_swept_level():
    (c,) = fade(2.0, {"prior_day_high"})
    # Target = the opposite end of the entry's own range (prior day low), not the nearest level.
    assert c["side"] == "short" and c["entry"] == 110.0 and c["stop"] == 116.0 and c["target"] == 95.0
    assert c["entry_level"] == "prior_day_high" and c["entry_swept"] is True and c["target_level"] == "prior_day_low"
    assert c["r_multiple"] == pytest.approx(15 / 6)
    assert c["size_units"] == pytest.approx(50 / 6) and c["notional_usd"] == pytest.approx(50 / 6 * 110)
    assert c["risk_usd"] == 50.0 and c["rule_version"] == "fade-v0"
    assert pd.Timestamp(c["valid_until_utc"]) == GEN + pd.Timedelta(hours=72)


def test_fade_short_nearest_level_without_sweep():
    # asia_high has no asia_low in LEVELS: fall back to the nearest level below price.
    (c,) = fade(2.0, set())
    assert (c["entry"], c["stop"], c["target"]) == (104.0, 110.0, 97.0)
    assert c["r_multiple"] == pytest.approx(7 / 6)


def test_fade_long_mirror():
    (c,) = fade(-1.6, set())
    assert c["side"] == "long" and (c["entry"], c["stop"], c["target"]) == (97.0, 91.0, 104.0)


def test_fade_requires_stretch_and_data():
    assert fade(1.49, {"prior_day_high"}) == []
    assert fade(None, set()) == []
    assert lv.fade_candidates(price=101.0, z=2.0, atr=None, levels=LEVELS, swept=set(), z_threshold=1.5,
                              stop_atr_mult=1.5, risk_usd=50.0, rule_version="fade-v0", timeout_hours=72,
                              generated_at=GEN) == []
    assert fade(2.0, set(), price=90.0) == []
    # No level on the target side -> no candidate.
    assert fade(2.0, set(), price=94.0) == []


def test_fade_entries_respect_level_side():
    sided = [{"name": "asia_high", "price": 102.0, "side": "high"},
             {"name": "asia_low", "price": 99.0, "side": "low"},
             {"name": "london_low", "price": 100.5, "side": "low"},
             {"name": "midnight_open", "price": 100.0, "side": "open"},
             {"name": "london_high", "price": 103.0, "side": "high"}]
    kw = dict(atr=4.0, levels=sided, swept=set(), z_threshold=1.5, stop_atr_mult=1.5, risk_usd=50.0,
              rule_version="fade-v0", timeout_hours=72, generated_at=GEN)
    (c,) = lv.fade_candidates(price=101.0, z=-2.0, **kw)
    # london_low (100.5) is the nearest low-side level below price; its pair london_high is the target.
    assert (c["entry_level"], c["target_level"]) == ("london_low", "london_high")
    (c,) = lv.fade_candidates(price=101.0, z=2.0, **kw)
    assert (c["entry_level"], c["target_level"]) == ("asia_high", "asia_low")


def test_fade_long_uses_paired_range_level():
    lv_levels = LEVELS + [{"name": "london_high", "price": 106.0}]
    (c,) = lv.fade_candidates(price=101.0, z=-2.0, atr=4.0, levels=lv_levels, swept=set(), z_threshold=1.5,
                              stop_atr_mult=1.5, risk_usd=50.0, rule_version="fade-v0", timeout_hours=72,
                              generated_at=GEN)
    assert (c["entry_level"], c["target_level"], c["target"]) == ("london_low", "london_high", 106.0)
