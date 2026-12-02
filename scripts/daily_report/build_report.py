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

from scripts.daily_report import render_md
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


# Markdown rendering lives in render_md.py (tables, level map, rule flowchart).
render_markdown = render_md.render_markdown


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