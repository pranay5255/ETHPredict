"""Assemble and render the read-only daily NY-session report.

Everything here is deterministic and causal: only bars that have closed by ``as_of``
are used, and the report contains no trade instructions. The module reads the lake,
the cached economic calendar and the forward-signal ledger; it never writes until
``write_outputs`` is called.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from scripts.daily_report import common, indicators, ledger as ledger_mod, levels, refresh_data

SCHEMA_VERSION = "daily_report/v0"
RECENT_DAYS = 10
SCORED_COLUMNS = [
    "candidate_id", "report_date", "rule_version", "symbol", "side", "status",
    "resolved", "filled", "fill_time", "exit_time", "exit_price", "r",
]
EVIDENCE_LABELS = {
    "regime": "descriptive",
    "levels": "descriptive",
    "watchlist": "hypothesis",
    "volatility": "baseline-under-test",
    "context": "descriptive",
    "calendar": "descriptive",
    "ledger": "hypothesis",
    "journal": "descriptive",
}
JOURNAL_TEMPLATE = (
    "For each candidate:\n"
    "- Which watch-list level was taken or skipped, and why?\n"
    "- Entry, exit and result in R.\n"
    "- Emotions and any rule breaks.\n"
    "- One lesson."
)


# --------------------------------------------------------------------------- helpers


def _utc(value) -> pd.Timestamp:
    """A tz-aware UTC timestamp from any timestamp-like value."""
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC")


def _missing(value) -> bool:
    """True for None or a non-finite float."""
    if value is None:
        return True
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return not math.isfinite(float(value))
    return False


def _num(value, digits: int = 2) -> str:
    """A number with fixed decimals, or ``unavailable``."""
    if _missing(value):
        return "unavailable"
    return f"{float(value):,.{digits}f}"


def _price(value) -> str:
    """A price with two decimals and thousands separators."""
    return _num(value, 2)


def _usd(value) -> str:
    """A dollar amount with two decimals."""
    if _missing(value):
        return "unavailable"
    return f"${float(value):,.2f}"


def _pct(value) -> str:
    """A percentage value with two decimals."""
    if _missing(value):
        return "unavailable"
    return f"{float(value):.2f}%"


def _rate(value) -> str:
    """A funding rate in percent with four decimals."""
    if _missing(value):
        return "unavailable"
    return f"{float(value):.4f}%"


def _yes_no(value) -> str:
    """Render a tri-state boolean."""
    if value is None:
        return "unavailable"
    return "yes" if value else "no"


def _rv_to_vol(value) -> str:
    """A realised-variance value rendered as percent volatility."""
    if _missing(value) or float(value) < 0:
        return "unavailable"
    return f"{math.sqrt(float(value)) * 100.0:.2f}%"


def _hhmm(value: str) -> str:
    """The local wall-clock HH:MM of an ISO schedule timestamp."""
    return pd.Timestamp(value).strftime("%H:%M")


# --------------------------------------------------------------------------- build


def _unavailable_symbol(reason: str) -> dict:
    """The per-symbol shape used when there are no complete 5m bars."""
    return {
        "status": "unavailable",
        "reason": reason,
        "last_price": None,
        "data_hash": None,
        "regime": None,
        "levels": None,
        "watchlist": None,
        "volatility": None,
        "context": None,
    }


def _funding_context(fundings: pd.DataFrame) -> dict | None:
    """Signed funding-rate context from completed hourly rows, or None."""
    if fundings is None or not len(fundings):
        return None
    rates = pd.to_numeric(fundings["rate"], errors="coerce").astype("float64")
    directions = fundings["direction"].astype(str).str.lower()
    signed = rates.abs() * directions.eq("long").map({True: 1.0, False: -1.0})
    signed = signed.dropna()
    if not len(signed):
        return None

    last_rate = float(signed.iloc[-1])
    mean_7d = float(signed.iloc[-168:].mean())
    previous = signed.iloc[-336:-168]
    mean_prev = float(previous.mean()) if len(previous) else None
    if mean_prev is None:
        trend = None
    elif abs(mean_7d - mean_prev) < 0.0001:
        trend = "flat"
    elif mean_7d > mean_prev:
        trend = "rising"
    else:
        trend = "falling"
    return {
        "last_rate_pct": last_rate,
        "mean_7d_pct": mean_7d,
        "mean_prev_7d_pct": mean_prev,
        "trend_7d": trend,
        "apr_7d_pct": mean_7d * 24.0 * 365.0,
        "payer": "longs pay" if mean_7d > 0 else "shorts pay",
    }


def _watch_note(z, threshold: float, rule_version: str) -> str:
    """A neutral explanation for an empty watch list."""
    if _missing(z):
        return f"z unavailable: no {rule_version} level today."
    if abs(float(z)) < threshold:
        return (f"|z| {abs(float(z)):.2f} < {threshold:.2f}: price not stretched; "
                f"no {rule_version} level today.")
    return (f"|z| {abs(float(z)):.2f} ≥ {threshold:.2f}: no qualifying "
            f"{rule_version} fade level today.")


def _window_label(start: pd.Timestamp, end: pd.Timestamp) -> str:
    """A local HH:MM-HH:MM window label."""
    return f"{start.strftime('%H:%M')}-{end.strftime('%H:%M')}"


def _build_symbol(cfg: dict, symbol: str, as_of: pd.Timestamp, report_date: date,
                  tz_name: str) -> tuple[dict, pd.DataFrame]:
    """Build one symbol's report section plus its complete 5m bars."""
    lake_root = cfg["lake_root"]
    five = common.completed(common.load_dataset(lake_root, symbol, "candles_5m"), "5m", as_of)
    if not len(five):
        return _unavailable_symbol("no 5m candles in lake"), common.to_bars(five)
    bars_5m = common.to_bars(five)
    if not len(bars_5m):
        return _unavailable_symbol("no 5m candles in lake"), bars_5m

    one_hour = common.completed(common.load_dataset(lake_root, symbol, "candles_1h"), "1h", as_of)
    bars_1h = common.to_bars(one_hour)
    fundings = common.completed(common.load_dataset(lake_root, symbol, "fundings_1h"), "1h", as_of)

    last_price = float(bars_5m["close"].iloc[-1])
    data_hash = common.frame_hash(five, one_hour, fundings)

    daily = common.daily_bars(bars_1h, tz_name, as_of)
    h4 = common.bars_4h(bars_1h, as_of)
    z_threshold = float(cfg["fade"]["z_threshold"])
    regime = {"label": "descriptive", **indicators.regime(daily, h4, z_threshold=z_threshold)}
    z = regime.get("z_sma20_atr")
    atr = regime.get("atr14_usd")

    session = levels.session_levels(bars_5m, report_date, tz_name, as_of)
    previous = levels.session_levels(bars_5m, report_date - timedelta(days=1), tz_name, as_of)
    previous_levels = [
        {**item, "name": f"prev_{item['name']}"}
        for item in levels.level_list(previous)
    ]
    sweeps = levels.detect_sweeps(
        bars_5m, levels.level_list(session) + previous_levels, as_of, 24
    )

    max_fvgs = int(cfg["fvg_max_listed"])
    cutoff = as_of - pd.Timedelta(days=30)
    fvgs = {
        "4h": levels.unfilled_fvgs(levels.detect_fvgs(h4, "4h", as_of), last_price, max_fvgs),
        "1h": levels.unfilled_fvgs(
            levels.detect_fvgs(bars_1h[bars_1h.index >= cutoff], "1h", as_of),
            last_price, max_fvgs,
        ),
    }

    rule_version = str(cfg["fade"]["rule_version"])
    watch_levels = [
        {"name": name, "price": item["price"], "side": item.get("side")}
        for name, item in session.items()
        if item.get("price") is not None
    ]
    # A stretched-up move fades at highs, so only high-side sweeps count (low-side when stretched down).
    fade_side = "high" if (z is not None and z > 0) else "low"
    swept_names = {sweep["name"] for sweep in sweeps
                   if sweep["name"] in session and sweep["side"] == fade_side}
    candidates = levels.fade_candidates(
        last_price, z, atr, watch_levels, swept_names,
        z_threshold=z_threshold,
        stop_atr_mult=float(cfg["fade"]["stop_atr_mult"]),
        risk_usd=float(cfg["risk_per_trade_usd"]),
        rule_version=rule_version,
        timeout_hours=float(cfg["fade"]["timeout_hours"]),
        generated_at=as_of,
    )
    watchlist = {
        "label": "hypothesis",
        "rule_version": rule_version,
        "z": z,
        "z_threshold": z_threshold,
        "candidates": candidates,
        "note": None if candidates else _watch_note(z, z_threshold, rule_version),
    }

    har_cfg = cfg.get("har", {})
    fit_days = int(har_cfg.get("fit_days", 90))
    qlike_days = int(har_cfg.get("qlike_days", 30))
    first_day = report_date - timedelta(days=fit_days + qlike_days + 40)
    days = [first_day + timedelta(days=offset)
            for offset in range((report_date - first_day).days + 1)]
    schedules = [common.schedule_for(day, cfg) for day in days]
    session_starts = [schedule.session_open for schedule in schedules]
    generation_starts = [schedule.generation for schedule in schedules]

    session_rv = indicators.rv_series(
        bars_5m, session_starts, float(cfg.get("session_hours", 3)), as_of
    )
    next_rv = indicators.rv_series(bars_5m, generation_starts, 24, as_of)
    today = common.schedule_for(report_date, cfg)
    volatility = {
        "label": "baseline-under-test",
        "session": {
            **indicators.har_outlook(session_rv, fit_days=fit_days, qlike_days=qlike_days),
            "window_local": _window_label(today.session_open, today.session_end),
        },
        "next_24h": {
            **indicators.har_outlook(next_rv, fit_days=fit_days, qlike_days=qlike_days),
            "window_local": _window_label(today.generation,
                                          today.generation + timedelta(hours=24)),
        },
    }

    last_open = bars_5m.index[-1]
    last_close = last_open + pd.Timedelta(minutes=5)
    max_staleness = float(cfg.get("max_5m_staleness_minutes", 10))
    age_minutes = (as_of - last_close).total_seconds() / 60.0
    context = {
        "label": "descriptive",
        "funding": _funding_context(fundings),
        "freshness": {
            "last_5m_open_utc": last_open.isoformat(),
            "last_5m_close_utc": last_close.isoformat(),
            "age_minutes": float(age_minutes),
            "max_staleness_minutes": max_staleness,
            "stale": bool(age_minutes > max_staleness),
        },
    }

    return {
        "status": "ok",
        "reason": None,
        "last_price": last_price,
        "data_hash": data_hash,
        "regime": regime,
        "levels": {"label": "descriptive", "session": session, "fvgs": fvgs, "sweeps": sweeps},
        "watchlist": watchlist,
        "volatility": volatility,
        "context": context,
    }, bars_5m


def _calendar_report(cfg: dict, report_date: date, tz_name: str) -> dict:
    """Filter the cached calendar to the configured events for one local day."""
    base = {"label": "descriptive", "status": "unavailable", "reason": None,
            "source": None, "events": []}
    path = refresh_data.calendar_path(cfg)
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        base["reason"] = "missing or unreadable calendar cache"
        return base
    if not isinstance(saved, dict):
        base["reason"] = "missing or unreadable calendar cache"
        return base

    base["source"] = saved.get("source")
    if saved.get("status") != "ok":
        base["reason"] = saved.get("reason") or "calendar cache not ok"
        return base
    raw_events = saved.get("events")
    if not isinstance(raw_events, list):
        base["reason"] = "calendar cache has no events list"
        return base

    calendar_cfg = cfg.get("calendar", {})
    currencies = set(calendar_cfg.get("currencies", []))
    impacts = set(calendar_cfg.get("impacts", []))
    tz = ZoneInfo(tz_name)
    selected: list[tuple[pd.Timestamp, dict]] = []
    for event in raw_events:
        if not isinstance(event, dict):
            continue
        if event.get("country") not in currencies or event.get("impact") not in impacts:
            continue
        try:
            when = pd.Timestamp(event["date"])
        except (KeyError, TypeError, ValueError):
            continue
        if when.tzinfo is None:
            when = when.tz_localize(tz)
        when = when.tz_convert(tz)
        if when.date() != report_date:
            continue
        selected.append((when, event))
    selected.sort(key=lambda item: (item[0], str(item[1].get("title", ""))))

    base["status"] = "ok"
    base["reason"] = None
    base["events"] = [
        {
            "time_local": when.strftime("%H:%M"),
            "title": str(event.get("title", "")),
            "country": str(event.get("country", "")),
            "impact": str(event.get("impact", "")),
            "forecast": str(event.get("forecast", "")),
            "previous": str(event.get("previous", "")),
        }
        for when, event in selected
    ]
    return base


def _recent_date(value) -> date | None:
    """Parse a ledger report_date, returning None when it is malformed."""
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def _ledger_report(cfg: dict, as_of: pd.Timestamp, report_date: date,
                   bars_by_symbol: dict[str, pd.DataFrame]) -> dict:
    """Score the forward ledger and keep the last ten days of results."""
    path = Path(cfg["reports_root"]) / "signals_ledger.csv"
    scored = ledger_mod.score_ledger(path, bars_by_symbol, as_of)
    rows = scored["scored"]
    rule_versions = sorted({str(row["rule_version"]) for row in rows})
    earliest = report_date - timedelta(days=RECENT_DAYS)
    recent = [
        row for row in rows
        if (day := _recent_date(row.get("report_date"))) is not None
        and earliest <= day <= report_date
    ]
    recent.sort(key=lambda row: (str(row["report_date"]), str(row["candidate_id"])),
                reverse=True)
    return {
        "label": "hypothesis",
        "rule_versions": rule_versions,
        "tally": scored["tally"],
        "recent": recent,
    }


def build_report(cfg: dict, as_of, report_date=None) -> dict:
    """Assemble the report dictionary; reads the lake, calendar and ledger."""
    as_of_ts = _utc(as_of)
    tz_name = cfg["timezone"]
    if report_date is None:
        report_date = common.report_date_for(as_of_ts, cfg)
    elif isinstance(report_date, str):
        report_date = date.fromisoformat(report_date)
    schedule = common.schedule_for(report_date, cfg)

    symbols: dict[str, dict] = {}
    stale_symbols: list[str] = []
    bars_by_symbol: dict[str, pd.DataFrame] = {}
    for symbol in cfg["symbols"]:
        section, bars_5m = _build_symbol(cfg, symbol, as_of_ts, report_date, tz_name)
        symbols[symbol] = section
        bars_by_symbol[symbol] = bars_5m
        if section["status"] != "ok":
            stale_symbols.append(symbol)
        elif section["context"]["freshness"]["stale"]:
            stale_symbols.append(symbol)

    return {
        "schema_version": SCHEMA_VERSION,
        "report_date": report_date.isoformat(),
        "timezone": tz_name,
        "generated_at_utc": as_of_ts.isoformat(),
        "schedule": schedule.as_dict(),
        "stale": bool(stale_symbols),
        "stale_symbols": stale_symbols,
        "evidence_labels": dict(EVIDENCE_LABELS),
        "symbols": symbols,
        "calendar": _calendar_report(cfg, report_date, tz_name),
        "ledger": _ledger_report(cfg, as_of_ts, report_date, bars_by_symbol),
        "journal": {"label": "descriptive", "template": JOURNAL_TEMPLATE},
    }


# --------------------------------------------------------------------------- markdown


def _render_regime(regime: dict) -> list[str]:
    """Regime section lines."""
    out: list[str] = []
    daily = regime.get("daily")
    if daily:
        out.append(
            f"- Daily: trend {daily.get('trend')} · close {_price(daily.get('close'))} vs "
            f"SMA20 {_price(daily.get('sma'))} (5-bar slope {_pct(daily.get('sma_slope_pct'))}) · "
            f"%B {_num(daily.get('pct_b'))}"
        )
    else:
        out.append("- Daily: unavailable")
    h4 = regime.get("h4")
    if h4:
        out.append(
            f"- 4h: trend {h4.get('trend')} · close {_price(h4.get('close'))} vs "
            f"EMA50 {_price(h4.get('ema50'))} · above EMA50 {_yes_no(h4.get('above_ema50'))} · "
            f"%B {_num(h4.get('pct_b'))}"
        )
    else:
        out.append("- 4h: unavailable")
    out.append(
        f"- ATR(14): {_usd(regime.get('atr14_usd'))} ({_pct(regime.get('atr14_pct'))}) · "
        f"z {_num(regime.get('z_sma20_atr'))} · stretched {_yes_no(regime.get('stretched'))}"
    )
    return out


def _render_levels(section: dict) -> list[str]:
    """Session levels, fair-value gaps and sweeps."""
    out: list[str] = ["- Session levels:"]
    session = section.get("session") or {}
    for name, item in session.items():
        out.append(f"  - {name}: {_price(item.get('price'))} ({item.get('side')})")
    fvgs = section.get("fvgs") or {}
    for timeframe in ("4h", "1h"):
        gaps = fvgs.get(timeframe) or []
        if gaps:
            rendered = ", ".join(
                f"{gap.get('kind')} {_price(gap.get('low'))}-{_price(gap.get('high'))} "
                f"(distance {_price(gap.get('distance'))})"
                for gap in gaps
            )
        else:
            rendered = "none"
        out.append(f"- FVG {timeframe} (unfilled): {rendered}")
    sweeps = section.get("sweeps") or []
    if sweeps:
        rendered_sweeps = ", ".join(
            f"{sweep.get('name')} {_price(sweep.get('price'))} "
            f"(extreme {_price(sweep.get('extreme'))})"
            for sweep in sweeps
        )
    else:
        rendered_sweeps = "none"
    out.append(f"- Sweeps (24h): {rendered_sweeps}")
    return out


def _candidate_line(candidate: dict, tz_name: str) -> str:
    """One neutral watch-list candidate line."""
    entry_level = str(candidate.get("entry_level"))
    if candidate.get("entry_swept"):
        entry_level += ", swept"
    valid_until = pd.Timestamp(candidate["valid_until_utc"]).tz_convert(tz_name)
    return (
        f"{candidate.get('rule_version')} {candidate.get('side')}-side limit at "
        f"{_price(candidate.get('entry'))} ({entry_level}) · "
        f"stop {_price(candidate.get('stop'))} · "
        f"target {_price(candidate.get('target'))} ({candidate.get('target_level')}) · "
        f"R {_num(candidate.get('r_multiple'))} · "
        f"size {_num(candidate.get('size_units'), 4)} units ≈ "
        f"${float(candidate.get('notional_usd', 0.0)):,.0f} for "
        f"${float(candidate.get('risk_usd', 0.0)):,.0f} risk · "
        f"valid until {valid_until.strftime('%Y-%m-%d %H:%M ET')}"
    )


def _render_watchlist(watchlist: dict, tz_name: str) -> list[str]:
    """Watch-list rule state and any candidates."""
    out = [
        f"- Rule {watchlist.get('rule_version')} · z {_num(watchlist.get('z'))} · "
        f"threshold {_num(watchlist.get('z_threshold'))}"
    ]
    candidates = watchlist.get("candidates") or []
    if candidates:
        out.extend(f"- {_candidate_line(candidate, tz_name)}" for candidate in candidates)
    else:
        out.append(f"- {watchlist.get('note') or 'no candidate'}")
    return out


def _render_volatility(section: dict) -> list[str]:
    """Session and next-24h HAR outlooks with their causal QLIKE backtest."""
    out: list[str] = []
    for key, title in (("session", "Session"), ("next_24h", "Next 24h")):
        block = section.get(key) or {}
        window = block.get("window_local", "unavailable")
        if block.get("status") == "ok":
            out.append(
                f"- {title} {window} ET: forecast "
                f"{_num(block.get('forecast_vol_pct'))}% (σ over window) · "
                f"climatology {_rv_to_vol(block.get('climatology_rv'))} · "
                f"last realised {_rv_to_vol(block.get('last_rv'))} · "
                f"QLIKE 30d: HAR {_num(block.get('qlike_har'), 4)} vs climatology "
                f"{_num(block.get('qlike_climatology'), 4)} "
                f"(n={_num(block.get('qlike_n'), 0)})"
            )
        else:
            out.append(
                f"- {title} {window} ET: unavailable "
                f"({block.get('reason') or 'no forecast'})"
            )
    return out


def _render_context(context: dict) -> list[str]:
    """Funding and data-freshness lines."""
    out: list[str] = []
    funding = context.get("funding")
    if funding:
        out.append(
            f"- Funding: last {_rate(funding.get('last_rate_pct'))} · "
            f"7d mean {_rate(funding.get('mean_7d_pct'))} · "
            f"prev 7d {_rate(funding.get('mean_prev_7d_pct'))} · "
            f"trend {funding.get('trend_7d') or 'unavailable'} · "
            f"APR 7d {_pct(funding.get('apr_7d_pct'))} · "
            f"{funding.get('payer') or 'unavailable'}"
        )
    else:
        out.append("- Funding: unavailable")
    freshness = context.get("freshness") or {}
    out.append(
        f"- Freshness: last 5m bar {freshness.get('last_5m_open_utc')} to "
        f"{freshness.get('last_5m_close_utc')} UTC · age "
        f"{_num(freshness.get('age_minutes'), 1)} min · "
        f"max {_num(freshness.get('max_staleness_minutes'), 0)} min · "
        f"{'stale' if freshness.get('stale') else 'fresh'}"
    )
    return out


def _render_calendar(calendar: dict) -> list[str]:
    """Calendar events or an unavailable reason."""
    if calendar.get("status") != "ok":
        return [f"Calendar unavailable: {calendar.get('reason') or 'unavailable'}"]
    events = calendar.get("events") or []
    if not events:
        return ["No configured events today."]
    return [
        f"- {event.get('time_local')} ET · {event.get('title')} · {event.get('impact')}"
        for event in events
    ]


def _tally_line(version: str, tally: dict) -> str:
    """One rule version's forward-test tally."""
    fill_rate = tally.get("fill_rate")
    win_rate = tally.get("win_rate")
    avg_r = tally.get("avg_r")
    ci = tally.get("avg_r_ci95")
    fill = "unavailable" if fill_rate is None else f"{float(fill_rate) * 100.0:.2f}%"
    win = "unavailable" if win_rate is None else f"{float(win_rate) * 100.0:.2f}%"
    if avg_r is None:
        average = "avg R unavailable (95% CI unavailable)"
    elif ci:
        average = (f"avg R {float(avg_r):.2f} "
                   f"(95% CI {float(ci[0]):.2f} to {float(ci[1]):.2f})")
    else:
        average = f"avg R {float(avg_r):.2f} (95% CI unavailable)"
    return (f"- {version}: resolved {tally.get('resolved')} · open {tally.get('open')} · "
            f"fill rate {fill} · win rate {win} · {average}")


def _render_ledger(section: dict) -> list[str]:
    """Forward ledger tallies."""
    tally = section.get("tally") or {}
    if not tally:
        return ["No resolved candidates yet."]
    versions = [version for version in (section.get("rule_versions") or []) if version in tally]
    if not versions:
        versions = sorted(tally)
    return [_tally_line(version, tally[version]) for version in versions]


def render_markdown(report: dict) -> str:
    """Render the report dictionary as deterministic Markdown."""
    tz_name = report["timezone"]
    schedule = report["schedule"]
    lines: list[str] = []

    if report["stale"]:
        max_minutes = next(
            (section["context"]["freshness"]["max_staleness_minutes"]
             for section in report["symbols"].values() if section.get("context")),
            10,
        )
        symbols = ", ".join(report["stale_symbols"])
        lines.append(
            f"**⚠️ STALE DATA — {symbols} older than {max_minutes:g} min or unavailable. "
            f"Do not treat as current.**"
        )
        lines.append("")

    lines.append(f"# NY session report — {report['report_date']} ({tz_name})")
    lines.append("")
    lines.append(
        f"Generated {pd.Timestamp(report['generated_at_utc']).tz_convert(report['timezone']).strftime('%H:%M')} ET · "
        f"delivery {_hhmm(schedule['delivery_local'])} ET · "
        f"session opens {_hhmm(schedule['session_open_local'])} ET"
    )
    lines.append("")
    lines.append("Read-only decision support. Nothing here is a trading instruction or a validated edge.")

    for symbol, section in report["symbols"].items():
        lines.append("")
        lines.append(f"## {symbol}")
        lines.append("")
        if section["status"] != "ok":
            lines.append(f"Data unavailable: {section.get('reason') or 'unavailable'}")
            continue

        lines.append(f"### Regime `{section['regime']['label']}`")
        lines.extend(_render_regime(section["regime"]))
        lines.append("")
        lines.append(f"### Levels (ICT) `{section['levels']['label']}`")
        lines.extend(_render_levels(section["levels"]))
        lines.append("")
        lines.append(
            f"### Watch list `{section['watchlist']['label']}` — HYPOTHESIS — not validated"
        )
        lines.extend(_render_watchlist(section["watchlist"], tz_name))
        lines.append("")
        lines.append(
            f"### Volatility outlook `{section['volatility']['label']}` — baseline — under test"
        )
        lines.extend(_render_volatility(section["volatility"]))
        lines.append("")
        lines.append(f"### Context `{section['context']['label']}`")
        lines.extend(_render_context(section["context"]))

    lines.append("")
    lines.append(f"## Calendar `{report['calendar']['label']}`")
    lines.extend(_render_calendar(report["calendar"]))
    lines.append("")
    lines.append(f"## Forward ledger `{report['ledger']['label']}`")
    lines.extend(_render_ledger(report["ledger"]))
    lines.append("")
    lines.append(f"## Journal `{report['journal']['label']}`")
    lines.append(report["journal"]["template"])
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- output


def _csv_value(value) -> str:
    """A deterministic CSV cell value."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _scored_csv(rows: list[dict]) -> str:
    """The scored-ledger CSV text (header only when there are no rows)."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=SCORED_COLUMNS, extrasaction="ignore",
                            lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: _csv_value(row.get(column)) for column in SCORED_COLUMNS})
    return buffer.getvalue()


def write_outputs(cfg: dict, report: dict, out_dir=None, append_ledger: bool = True) -> dict:
    """Write report.json, report.md, the scored CSV and append watch-list rows."""
    reports_root = Path(cfg["reports_root"])
    target = Path(out_dir) if out_dir is not None else reports_root / report["report_date"]
    json_path = target / "report.json"
    markdown_path = target / "report.md"
    ledger_path = reports_root / "signals_ledger.csv"
    scored_path = target / "signals_scored.csv"

    common.write_text_atomic(json_path, json.dumps(report, indent=2, sort_keys=False) + "\n")
    common.write_text_atomic(markdown_path, render_markdown(report))

    appended = 0
    if append_ledger:
        for symbol, section in report["symbols"].items():
            if section["status"] != "ok":
                continue
            appended += ledger_mod.append_candidates(
                ledger_path, report["report_date"], report["generated_at_utc"], symbol,
                section["watchlist"]["candidates"], data_hash=section["data_hash"],
            )
    common.write_text_atomic(scored_path, _scored_csv(report["ledger"]["recent"]))
    return {
        "json": str(json_path),
        "markdown": str(markdown_path),
        "ledger": str(ledger_path),
        "ledger_appended": appended,
    }


# --------------------------------------------------------------------------- CLI


def main() -> None:
    """Build, write and print one JSON summary line."""
    parser = argparse.ArgumentParser(description="Build the daily NY-session report")
    parser.add_argument("--config", default=None)
    parser.add_argument("--as-of", default=None, help="ISO timestamp (default: now UTC)")
    parser.add_argument("--date", default=None, help="Local report date, YYYY-MM-DD")
    parser.add_argument("--no-ledger", action="store_true", help="Do not append to the ledger")
    parser.add_argument("--out-dir", default=None, help="Write report files here (default reports/<date>)")
    args = parser.parse_args()

    cfg = common.load_config(args.config)
    as_of = _utc(args.as_of) if args.as_of else pd.Timestamp(datetime.now(timezone.utc))
    report_date = date.fromisoformat(args.date) if args.date else None
    report = build_report(cfg, as_of, report_date)
    paths = write_outputs(cfg, report, out_dir=args.out_dir, append_ledger=not args.no_ledger)
    print(json.dumps({
        "report_date": report["report_date"],
        "stale": report["stale"],
        "json": paths["json"],
        "markdown": paths["markdown"],
        "ledger_appended": paths["ledger_appended"],
    }))


if __name__ == "__main__":
    main()