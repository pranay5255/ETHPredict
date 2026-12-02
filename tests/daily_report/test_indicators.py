"""Acceptance tests for scripts/daily_report/indicators.py (hand-computed fixtures)."""

import math

import numpy as np
import pandas as pd
import pytest

from scripts.daily_report import indicators as ind

H = [10, 11, 12, 15, 14, 20]
L = [8, 9, 9, 11, 10, 18]
C = [9, 10, 11, 14, 10, 19]


def bars(h=H, l=L, c=C, start="2026-11-01", freq="1D"):
    index = pd.date_range(start, periods=len(c), freq=freq, tz="UTC")
    return pd.DataFrame({"open": c, "high": h, "low": l, "close": c, "volume": 1.0}, index=index, dtype=float)


def test_true_range_hand_computed():
    assert list(ind.true_range(bars())) == [2, 2, 3, 4, 4, 10]


def test_atr_wilder_hand_computed():
    atr = ind.atr_wilder(bars(), n=3)
    assert atr.iloc[:2].isna().all()
    assert atr.iloc[2:].tolist() == pytest.approx([7 / 3, 26 / 9, 88 / 27, 446 / 81])


def test_bollinger_pct_b_population_std():
    pct_b = ind.bollinger_pct_b(bars()["close"], n=3, k=2.0)
    assert pct_b.iloc[:2].isna().all()
    assert pct_b.iloc[2:].tolist() == pytest.approx([0.8061862178, 0.8432032365, 0.2548548311, 0.8168751111])


def test_bollinger_flat_window_is_nan_not_crash():
    pct_b = ind.bollinger_pct_b(pd.Series([5.0] * 25), n=20)
    assert math.isnan(pct_b.iloc[-1])


def test_sma_ema():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    assert ind.sma(s, 2).tolist()[1:] == [1.5, 2.5, 3.5]
    # span-based EMA, adjust=False: alpha = 2/(n+1)
    assert ind.ema(s, 3).tolist() == pytest.approx([1.0, 1.5, 2.25, 3.125])


def test_trend_state_up_and_down():
    up = ind.trend_state(pd.Series(np.arange(1.0, 31.0)), n=20, slope_bars=5)
    assert up["trend"] == "up" and up["above_sma"] is True and up["sma_slope_pct"] > 0
    assert up["sma"] == pytest.approx(np.mean(np.arange(11.0, 31.0)))
    down = ind.trend_state(pd.Series(np.arange(30.0, 0.0, -1.0)), n=20, slope_bars=5)
    assert down["trend"] == "down" and down["above_sma"] is False
    assert ind.trend_state(pd.Series([1.0, 2.0]), n=20, slope_bars=5) is None  # too short


def _daily(n=40, drift=1.0):
    close = 100 + drift * np.arange(n, dtype=float)
    return bars(h=close + 2, l=close - 2, c=close, freq="1D", start="2026-09-01")


def test_regime_fields_and_z_flag():
    daily, h4 = _daily(40, drift=1.0), _daily(80, drift=0.25).set_axis(
        pd.date_range("2026-09-01", periods=80, freq="4h", tz="UTC"))
    reg = ind.regime(daily, h4, z_threshold=1.5)
    close = daily["close"].iloc[-1]
    sma20 = daily["close"].iloc[-20:].mean()
    atr = ind.atr_wilder(daily, 14).iloc[-1]
    assert reg["daily"]["close"] == close
    assert reg["daily"]["sma20"] == pytest.approx(sma20)
    assert reg["atr14_usd"] == pytest.approx(atr)
    assert reg["atr14_pct"] == pytest.approx(atr / close * 100)
    assert reg["z_sma20_atr"] == pytest.approx((close - sma20) / atr)
    assert reg["stretched"] is (abs(reg["z_sma20_atr"]) >= 1.5)
    assert reg["h4"]["ema50"] == pytest.approx(ind.ema(h4["close"], 50).iloc[-1])
    assert reg["h4"]["above_ema50"] is True
    assert reg["daily"]["trend"] == "up"


def test_regime_missing_data_is_none_not_crash():
    reg = ind.regime(_daily(5), _daily(5), z_threshold=1.5)
    assert reg["daily"] is None and reg["z_sma20_atr"] is None and reg["stretched"] is None


def _five_minute(n, log_step=0.01, start="2026-12-01T00:00Z"):
    index = pd.date_range(start, periods=n, freq="5min", tz="UTC")
    close = 100 * np.exp(log_step * np.arange(n))
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1.0}, index=index)


def test_rv_series_sum_of_squared_log_returns():
    b = _five_minute(12 * 10)
    starts = [pd.Timestamp("2026-12-01T01:00Z"), pd.Timestamp("2026-12-01T05:00Z"), pd.Timestamp("2026-12-01T09:00Z")]
    rv = ind.rv_series(b, starts, hours=3, as_of=pd.Timestamp("2026-12-01T10:00Z"))
    assert rv.iloc[0] == pytest.approx(36 * 0.01 ** 2)
    assert rv.iloc[1] == pytest.approx(36 * 0.01 ** 2)
    assert math.isnan(rv.iloc[2])  # window not finished by as_of


def test_rv_series_low_coverage_is_nan():
    b = _five_minute(12 * 6)
    b = b.drop(b.index[14:30])
    rv = ind.rv_series(b, [pd.Timestamp("2026-12-01T01:00Z")], hours=3, as_of=pd.Timestamp("2026-12-01T06:00Z"))
    assert math.isnan(rv.iloc[0])


def test_qlike():
    assert ind.qlike(np.array([1.0, 2.0]), np.array([1.0, 1.0])) == pytest.approx(0.1534264097)


def _rv_ar(n=140, seed=0):
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = 1.0
    for t in range(1, n):
        x[t] = 0.2 + 0.8 * x[t - 1] + 0.05 * rng.standard_normal()
    idx = pd.date_range("2026-07-01T10:40Z", periods=n, freq="1D")
    return pd.Series(np.abs(x) * 1e-4, index=idx)


def test_har_forecast_is_causal_and_positive():
    rv = _rv_ar()
    target = rv.copy()
    target.iloc[-1] = np.nan
    f1 = ind.har_forecast(target, fit_days=90)
    target.iloc[-1] = 123.0  # the target value must not leak into its own forecast
    assert ind.har_forecast(target, fit_days=90) == pytest.approx(f1)
    assert f1 > 0


def test_har_outlook_constant_series_scores_zero():
    rv = pd.Series(2e-4, index=pd.date_range("2026-07-01", periods=130, freq="1D"))
    rv.iloc[-1] = np.nan
    out = ind.har_outlook(rv, fit_days=90, qlike_days=30)
    assert out["status"] == "ok"
    assert out["forecast_rv"] == pytest.approx(2e-4, rel=1e-6)
    assert out["forecast_vol_pct"] == pytest.approx(math.sqrt(2e-4) * 100, rel=1e-6)
    assert out["qlike_har"] == pytest.approx(0.0, abs=1e-9)
    assert out["qlike_climatology"] == pytest.approx(0.0, abs=1e-9)
    assert out["qlike_n"] == 30


def test_har_outlook_backtest_is_causal():
    rv = _rv_ar()
    rv.iloc[-1] = np.nan
    base = ind.har_outlook(rv, fit_days=90, qlike_days=30)
    realised = rv.copy()
    realised.iloc[-1] = 5e-4
    longer = pd.concat([realised, pd.Series([np.nan], index=[rv.index[-1] + pd.Timedelta(days=1)])])
    # Once the old target is realised and a new target appended, the forecast that was
    # made for the old target (from data before it) must not change.
    assert ind.har_forecast(longer.iloc[:-1], fit_days=90) == pytest.approx(base["forecast_rv"])
    newer = ind.har_outlook(longer, fit_days=90, qlike_days=30)
    assert newer["qlike_n"] == 30
    assert base["status"] == "ok" and base["qlike_n"] == 30
    assert base["qlike_har"] > 0 and base["qlike_climatology"] > 0


def test_har_outlook_short_history_unavailable():
    rv = _rv_ar(20)
    rv.iloc[-1] = np.nan
    out = ind.har_outlook(rv, fit_days=90, qlike_days=30)
    assert out["status"] == "unavailable" and out["forecast_rv"] is None and out["reason"]
