"""Pure regime and volatility indicators for the daily NY-session report.

Bars are DataFrames with float columns ``open, high, low, close, volume`` indexed by
tz-aware UTC open time. Every function is deterministic, does no I/O and never raises
on short or empty input: values that cannot be computed are ``None`` (or ``NaN`` in
Series output).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

FIVE_MINUTES = pd.Timedelta(minutes=5)
BARS_PER_HOUR_5M = 12


def sma(series: pd.Series, n: int) -> pd.Series:
    """Simple rolling mean with ``min_periods=n``."""
    return series.rolling(n, min_periods=n).mean()


def ema(series: pd.Series, n: int) -> pd.Series:
    """Exponential moving average with ``adjust=False`` (span-based alpha)."""
    return series.ewm(span=n, adjust=False).mean()


def true_range(bars: pd.DataFrame) -> pd.Series:
    """Wilder true range; the first bar is simply high minus low."""
    if bars is None or not len(bars):
        return pd.Series(dtype="float64")
    high = bars["high"].astype("float64")
    low = bars["low"].astype("float64")
    prev_close = bars["close"].astype("float64").shift(1)
    gap = pd.concat([high - prev_close, low - prev_close], axis=1).abs().max(axis=1)
    out = np.maximum(high - low, gap)
    out.iloc[0] = high.iloc[0] - low.iloc[0]
    return out


def atr_wilder(bars: pd.DataFrame, n: int = 14) -> pd.Series:
    """Wilder average true range, seeded with the mean of the first ``n`` TRs."""
    tr = true_range(bars)
    values = tr.to_numpy(dtype="float64")
    out = np.full(values.shape, np.nan)
    if len(values) >= n:
        out[n - 1] = np.mean(values[:n])
        for i in range(n, len(values)):
            out[i] = (out[i - 1] * (n - 1) + values[i]) / n
    return pd.Series(out, index=tr.index, dtype="float64")


def bollinger_pct_b(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.Series:
    """Percent-B inside Bollinger bands using the population standard deviation."""
    mid = close.rolling(n, min_periods=n).mean()
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    width = 2.0 * k * sd
    pct_b = (close - (mid - k * sd)) / width
    return pct_b.where(width != 0)


def trend_state(close: pd.Series, n: int = 20, slope_bars: int = 5) -> dict | None:
    """Close vs its ``n``-bar SMA, SMA slope and Bollinger %B, or ``None`` if short."""
    if close is None or len(close) < n + slope_bars:
        return None
    sma_series = sma(close, n)
    last_sma = sma_series.iloc[-1]
    slope_sma = sma_series.iloc[-1 - slope_bars]
    last_close = close.iloc[-1]
    if not (math.isfinite(last_sma) and math.isfinite(slope_sma) and math.isfinite(last_close)):
        return None
    above = bool(last_close > last_sma)
    slope_pct = (last_sma / slope_sma - 1.0) * 100.0
    if above and slope_pct > 0:
        trend = "up"
    elif not above and slope_pct < 0:
        trend = "down"
    else:
        trend = "mixed"
    last_pct_b = bollinger_pct_b(close, 20, 2.0).iloc[-1]
    return {
        "close": float(last_close),
        "sma": float(last_sma),
        "sma_slope_pct": float(slope_pct),
        "above_sma": above,
        "trend": trend,
        "pct_b": float(last_pct_b) if math.isfinite(last_pct_b) else None,
    }


def regime(daily: pd.DataFrame, h4: pd.DataFrame, z_threshold: float = 1.5) -> dict:
    """Daily and 4h trend states, ATR and SMA-stretch in ATR units."""
    result: dict = {"daily": None, "h4": None, "atr14_usd": None, "atr14_pct": None,
                    "z_sma20_atr": None, "stretched": None}

    daily_close = daily["close"] if daily is not None and len(daily) else None
    if daily_close is not None:
        daily_state = trend_state(daily_close)
        if daily_state is not None:
            if len(daily_close) >= 20:
                daily_state["sma20"] = float(sma(daily_close, 20).iloc[-1])
            result["daily"] = daily_state

    if h4 is not None and len(h4) >= 50:
        h4_close = h4["close"]
        h4_state = trend_state(h4_close)
        if h4_state is not None:
            last_ema = float(ema(h4_close, 50).iloc[-1])
            h4_state["ema50"] = last_ema
            h4_state["above_ema50"] = bool(h4_close.iloc[-1] > last_ema)
            result["h4"] = h4_state

    atr = 0.0
    if daily is not None and len(daily):
        atr_series = atr_wilder(daily, 14)
        last_atr = atr_series.iloc[-1]
        if math.isfinite(last_atr):
            atr = float(last_atr)
            result["atr14_usd"] = atr
            close = float(daily["close"].iloc[-1])
            if close != 0:
                result["atr14_pct"] = atr / close * 100.0

    if daily_close is not None and len(daily_close) >= 20 and result["atr14_usd"] is not None and atr != 0:
        sma20 = float(sma(daily_close, 20).iloc[-1])
        close = float(daily_close.iloc[-1])
        if math.isfinite(sma20):
            z = (close - sma20) / atr
            if math.isfinite(z):
                result["z_sma20_atr"] = float(z)
                result["stretched"] = bool(abs(z) >= z_threshold)
    return result


def _utc_timestamp(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def rv_series(
    bars_5m: pd.DataFrame,
    starts,
    hours: float,
    as_of,
    min_coverage: float = 0.9,
) -> pd.Series:
    """Realized variance over ``[start, start+hours)`` for each start.

    Uses the sum of squared 5m log returns whose previous bar opened exactly five
    minutes earlier. Windows not finished at ``as_of`` and windows with too few
    returns are ``NaN``. Only bars closed by ``as_of`` are used.
    """
    start_list = list(starts)
    index = pd.DatetimeIndex(start_list, name="start")
    out = pd.Series(np.full(len(start_list), np.nan), index=index, dtype="float64")
    if not len(start_list) or bars_5m is None or not len(bars_5m):
        return out

    as_of_ts = _utc_timestamp(as_of)
    bar_index = bars_5m.index
    close = bars_5m["close"].astype("float64")
    complete = bar_index + FIVE_MINUTES <= as_of_ts
    log_close = np.log(close.where((close > 0) & np.isfinite(close)))
    diff = log_close.diff()
    exact_prev = pd.Series(bar_index, index=bar_index).diff() == FIVE_MINUTES

    for position, start in enumerate(start_list):
        start_ts = _utc_timestamp(start)
        end_ts = start_ts + pd.Timedelta(hours=hours)
        if end_ts > as_of_ts:
            continue
        in_window = (bar_index >= start_ts) & (bar_index < end_ts) & complete
        returns = diff[in_window & exact_prev].dropna()
        needed = min_coverage * hours * BARS_PER_HOUR_5M
        if len(returns) < needed:
            continue
        out.iloc[position] = float(np.sum(np.square(returns.to_numpy(dtype="float64"))))
    return out


def qlike(realized, forecast) -> float:
    """Mean QLIKE loss over pairs where both values are strictly positive."""
    rv = np.asarray(realized, dtype="float64")
    f = np.asarray(forecast, dtype="float64")
    mask = np.isfinite(rv) & np.isfinite(f) & (rv > 0) & (f > 0)
    if not mask.any():
        return float("nan")
    ratio = rv[mask] / f[mask]
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def _har_features(values: np.ndarray, t: int) -> tuple[float, float, float] | None:
    """HAR features at position ``t`` using only values before ``t``."""
    if t < 30:
        return None
    daily, weekly, monthly = values[t - 1], values[t - 7:t], values[t - 30:t]
    w, m = float(np.mean(weekly)), float(np.mean(monthly))
    if not (math.isfinite(daily) and math.isfinite(w) and math.isfinite(m)):
        return None
    return float(daily), w, m


def har_forecast(rv: pd.Series, fit_days: int = 90) -> float | None:
    """One-step HAR-RV forecast for the last position, using only earlier values."""
    if rv is None or len(rv) < 31:
        return None
    values = np.asarray(rv, dtype="float64")
    n = len(values)
    target = n - 1
    target_features = _har_features(values, target)
    if target_features is None:
        return None

    rows: list[tuple[float, float, float, float]] = []
    for t in range(30, target):
        y = values[t]
        if not (math.isfinite(y) and y > 0):
            continue
        features = _har_features(values, t)
        if features is None:
            continue
        rows.append((y, *features))
    rows = rows[-fit_days:] if fit_days > 0 else []
    if len(rows) < 20:
        return None

    data = np.asarray(rows, dtype="float64")
    design = np.column_stack([np.ones(len(data)), data[:, 1:]])
    coefficients, *_ = np.linalg.lstsq(design, data[:, 0], rcond=None)
    prediction = float(np.dot(np.array([1.0, *target_features]), coefficients))
    if not math.isfinite(prediction) or prediction <= 0:
        return target_features[2]
    return prediction


def har_outlook(rv: pd.Series, fit_days: int = 90, qlike_days: int = 30) -> dict:
    """HAR-RV forecast plus a causal QLIKE backtest against 30-day climatology."""
    keys = ("forecast_rv", "forecast_vol_pct", "climatology_rv", "last_rv",
            "qlike_har", "qlike_climatology", "qlike_n", "har_beats_climatology")
    unavailable = {"status": "unavailable", "reason": None, **dict.fromkeys(keys)}

    if rv is None or len(rv) < 31:
        unavailable["reason"] = "insufficient history"
        return unavailable
    forecast = har_forecast(rv, fit_days)
    if forecast is None:
        unavailable["reason"] = "HAR forecast unavailable"
        return unavailable

    values = np.asarray(rv, dtype="float64")
    n = len(values)
    history = values[: n - 1]

    finite_history = history[np.isfinite(history)]
    climatology = float(np.mean(finite_history[-30:])) if len(finite_history) else None
    last_rv = float(finite_history[-1]) if len(finite_history) else None

    positions = [t for t in range(n - 1) if math.isfinite(values[t]) and values[t] > 0]
    positions = positions[-qlike_days:] if qlike_days > 0 else []
    realized: list[float] = []
    forecasts_har: list[float] = []
    forecasts_clim: list[float] = []
    for t in positions:
        har_value = har_forecast(rv.iloc[: t + 1], fit_days)
        window = values[max(0, t - 30):t]
        finite_window = window[np.isfinite(window)]
        if har_value is None or not len(finite_window):
            continue
        realized.append(float(values[t]))
        forecasts_har.append(har_value)
        forecasts_clim.append(float(np.mean(finite_window)))

    qlike_n = len(realized)
    if qlike_n == 0:
        unavailable["reason"] = "no scored backtest positions"
        return unavailable

    score_har = qlike(realized, forecasts_har)
    score_clim = qlike(realized, forecasts_clim)
    return {
        "status": "ok",
        "forecast_rv": forecast,
        "forecast_vol_pct": math.sqrt(forecast) * 100.0,
        "climatology_rv": climatology,
        "last_rv": last_rv,
        "qlike_har": score_har,
        "qlike_climatology": score_clim,
        "qlike_n": qlike_n,
        "har_beats_climatology": bool(score_har < score_clim),
        "reason": None,
    }
