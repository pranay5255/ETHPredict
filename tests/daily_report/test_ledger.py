"""Acceptance tests for scripts/daily_report/ledger.py (forward signal ledger)."""

import math

import numpy as np
import pandas as pd
import pytest

from scripts.daily_report import ledger as lg

GEN = pd.Timestamp("2026-12-03T10:40Z")
VALID = GEN + pd.Timedelta(hours=72)


def short(**kw):
    base = {"rule_version": "fade-v0", "side": "short", "entry": 110.0, "stop": 116.0, "target": 97.0,
            "r_multiple": 13 / 6, "entry_level": "prior_day_high", "target_level": "london_low",
            "valid_until_utc": VALID.isoformat()}
    return {**base, **kw}


def long_(**kw):
    base = {"rule_version": "fade-v0", "side": "long", "entry": 97.0, "stop": 91.0, "target": 104.0,
            "r_multiple": 7 / 6, "entry_level": "london_low", "target_level": "asia_high",
            "valid_until_utc": VALID.isoformat()}
    return {**base, **kw}


def path(points, start=GEN, hours=80, base=105.0):
    """5m bars at a constant price with overrides {minutes_after_start: (high, low, close)}."""
    index = pd.date_range(start, periods=hours * 12, freq="5min", tz="UTC")
    frame = pd.DataFrame({"open": base, "high": base, "low": base, "close": base, "volume": 1.0}, index=index)
    for minutes, (high, low, close) in points.items():
        ts = start + pd.Timedelta(minutes=minutes)
        frame.loc[ts, ["high", "low", "close"]] = [high, low, close]
        frame.loc[frame.index > ts, ["open", "high", "low", "close"]] = close
    return frame


def row(candidate, generated=GEN):
    return {**candidate, "candidate_id": "x", "symbol": "ETH", "report_date": "2026-12-03",
            "generated_at_utc": generated.isoformat(), "data_hash": "h"}


AFTER = VALID + pd.Timedelta(hours=1)


def test_target_hit():
    bars = path({60: (110.5, 104.0, 108.0), 300: (108.0, 96.5, 98.0)})
    out = lg.score_candidate(row(short()), bars, AFTER)
    assert out["status"] == "target" and out["resolved"] and out["filled"]
    assert out["r"] == pytest.approx(13 / 6)
    assert pd.Timestamp(out["fill_time"]) == GEN + pd.Timedelta(minutes=60)


def test_stop_hit():
    bars = path({60: (110.5, 104.0, 108.0), 120: (116.5, 108.0, 115.0)})
    out = lg.score_candidate(row(short()), bars, AFTER)
    assert out["status"] == "stop" and out["r"] == pytest.approx(-1.0)


def test_stop_in_fill_bar_is_conservative():
    bars = path({60: (117.0, 104.0, 106.0), 120: (106.0, 90.0, 95.0)})
    out = lg.score_candidate(row(short()), bars, AFTER)
    assert out["status"] == "stop" and out["r"] == pytest.approx(-1.0)


def test_stop_and_target_same_bar_counts_stop():
    bars = path({60: (110.5, 104.0, 108.0), 120: (117.0, 96.0, 100.0)})
    assert lg.score_candidate(row(short()), bars, AFTER)["status"] == "stop"


def test_unfilled_pending_then_resolved():
    bars = path({})  # stays at 105, never reaches 110
    pending = lg.score_candidate(row(short()), bars, GEN + pd.Timedelta(hours=10))
    assert pending["status"] == "pending" and pending["resolved"] is False and pending["r"] is None
    done = lg.score_candidate(row(short()), bars, AFTER)
    assert done["status"] == "unfilled" and done["resolved"] is True and done["filled"] is False


def test_timeout_exit_at_last_close():
    bars = path({60: (110.5, 104.0, 108.0), 600: (108.0, 106.0, 107.0)})
    open_ = lg.score_candidate(row(short()), bars, GEN + pd.Timedelta(hours=20))
    assert open_["status"] == "open" and open_["resolved"] is False
    out = lg.score_candidate(row(short()), bars, AFTER)
    assert out["status"] == "timeout" and out["exit_price"] == 107.0
    assert out["r"] == pytest.approx((110 - 107) / 6)


def test_long_mirror():
    bars = path({30: (101.0, 96.5, 99.0), 90: (104.5, 99.0, 103.0)}, base=100.0)
    out = lg.score_candidate(row(long_()), bars, AFTER)
    assert out["status"] == "target" and out["r"] == pytest.approx(7 / 6)


def test_scoring_ignores_bars_before_generation_and_after_as_of():
    bars = path({60: (110.5, 104.0, 108.0)}, start=GEN - pd.Timedelta(hours=2))
    # The 110.5 bar is 1 h BEFORE generation: it must not fill the order.
    out = lg.score_candidate(row(short()), bars, AFTER)
    assert out["status"] == "unfilled"
    bars = path({60: (110.5, 104.0, 108.0), 300: (108.0, 96.5, 98.0)})
    early = lg.score_candidate(row(short()), bars, GEN + pd.Timedelta(minutes=200))
    assert early["status"] == "open"  # the target bar at +300 min is in the future


def test_append_is_idempotent_and_append_only(tmp_path):
    ledger = tmp_path / "signals_ledger.csv"
    n = lg.append_candidates(ledger, "2026-12-03", GEN, "ETH", [short()], data_hash="abc")
    assert n == 1
    first_bytes = ledger.read_bytes()
    assert lg.append_candidates(ledger, "2026-12-03", GEN, "ETH", [short(entry=111.0)], data_hash="def") == 0
    assert ledger.read_bytes() == first_bytes  # rerun of the same day: no change at all
    assert lg.append_candidates(ledger, "2026-12-04", GEN + pd.Timedelta(days=1), "ETH", [short()], "ghi") == 1
    assert ledger.read_bytes().startswith(first_bytes)  # only appended
    frame = lg.read_ledger(ledger)
    assert list(frame.columns) == lg.LEDGER_COLUMNS
    assert len(frame) == 2 and frame.candidate_id.is_unique
    assert frame.iloc[0]["data_hash"] == "abc" and frame.iloc[0]["entry"] == 110.0
    assert lg.read_ledger(tmp_path / "missing.csv").empty


def test_candidate_id_is_deterministic():
    a = lg.candidate_id("2026-12-03", "fade-v0", "ETH", "short")
    assert a == lg.candidate_id("2026-12-03", "fade-v0", "ETH", "short")
    assert a != lg.candidate_id("2026-12-03", "fade-v0", "BTC", "short")


def test_tally():
    scored = [
        {"rule_version": "fade-v0", "resolved": True, "filled": True, "status": "target", "r": 13 / 6},
        {"rule_version": "fade-v0", "resolved": True, "filled": True, "status": "stop", "r": -1.0},
        {"rule_version": "fade-v0", "resolved": True, "filled": True, "status": "timeout", "r": 0.5},
        {"rule_version": "fade-v0", "resolved": True, "filled": False, "status": "unfilled", "r": None},
        {"rule_version": "fade-v0", "resolved": False, "filled": False, "status": "pending", "r": None},
    ]
    t = lg.tally(scored)["fade-v0"]
    assert t["resolved"] == 4 and t["filled"] == 3 and t["open"] == 1
    assert t["fill_rate"] == pytest.approx(0.75)
    assert t["win_rate"] == pytest.approx(2 / 3)
    rs = np.array([13 / 6, -1.0, 0.5])
    assert t["avg_r"] == pytest.approx(rs.mean())
    half = 4.302652729911275 * rs.std(ddof=1) / math.sqrt(3)  # t(0.975, df=2)
    assert t["avg_r_ci95"] == pytest.approx([rs.mean() - half, rs.mean() + half])
    lo, hi = t["win_rate_ci95"]  # Wilson score interval
    assert 0 < lo < 2 / 3 < hi < 1


def test_tally_small_samples_have_no_interval():
    t = lg.tally([{"rule_version": "fade-v0", "resolved": True, "filled": True, "status": "stop", "r": -1.0}])["fade-v0"]
    assert t["avg_r_ci95"] is None and t["avg_r"] == -1.0
    assert lg.tally([]) == {}


def test_score_ledger_end_to_end(tmp_path):
    ledger = tmp_path / "signals_ledger.csv"
    lg.append_candidates(ledger, "2026-12-03", GEN, "ETH", [short()], data_hash="abc")
    bars = {"ETH": path({60: (110.5, 104.0, 108.0), 300: (108.0, 96.5, 98.0)})}
    result = lg.score_ledger(ledger, bars, AFTER)
    assert result["scored"][0]["status"] == "target"
    assert result["scored"][0]["symbol"] == "ETH"
    assert result["tally"]["fade-v0"]["filled"] == 1
    # A symbol without price data stays unresolved instead of crashing.
    lg.append_candidates(ledger, "2026-12-03", GEN, "BTC", [short()], data_hash="abc")
    result = lg.score_ledger(ledger, bars, AFTER)
    btc = [s for s in result["scored"] if s["symbol"] == "BTC"][0]
    assert btc["status"] == "no-data" and btc["resolved"] is False
