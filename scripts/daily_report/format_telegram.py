"""Plain-text Telegram messages for the daily NY-session report.

The deterministic report is the source of truth; this module only renders a short
summary and attaches the full Markdown file. Telegram caps a message at 4096
characters, so ``LIMIT`` leaves a safety margin and whole symbol blocks are dropped
from the end when the summary would not fit.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from scripts.daily_report import common, narrative as narrative_mod

LIMIT = 3800
FOOTER = ("Full report attached. Read-only decision support; nothing here is a trading "
          "instruction or a validated edge.")
TRUNCATED = "… more symbols in the full report"
DASH = "—"


def _missing(value) -> bool:
    """True for None or a non-finite number."""
    if value is None:
        return True
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return not math.isfinite(float(value))
    return False


def _num(value, digits: int = 2) -> str:
    """A fixed-decimal number, or ``unavailable``."""
    if _missing(value):
        return "unavailable"
    return f"{float(value):,.{digits}f}"


def _price(value) -> str:
    """A price with thousands separators and two decimals."""
    return _num(value, 2)


def _pct(value) -> str:
    """A percentage with two decimals."""
    if _missing(value):
        return "unavailable"
    return f"{float(value):.2f}%"


def _rate(value) -> str:
    """A funding rate with four decimals and a per-hour suffix."""
    if _missing(value):
        return "unavailable"
    return f"{float(value):.4f}%/h"


def _signed(value) -> str:
    """A signed, two-decimal number for the stretch score."""
    if _missing(value):
        return "unavailable"
    number = float(value)
    return f"{number:+.2f}" if number else "0.00"


def _hhmm(value) -> str:
    """Local wall-clock HH:MM of an ISO timestamp."""
    if not value:
        return "unavailable"
    try:
        return datetime.fromisoformat(str(value)).strftime("%H:%M")
    except ValueError:
        return "unavailable"


def _local_hhmm(value, tz_name: str) -> str:
    """Convert an ISO timestamp to the configured timezone's HH:MM."""
    if not value:
        return "unavailable"
    try:
        stamp = datetime.fromisoformat(str(value))
    except ValueError:
        return "unavailable"
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    try:
        return stamp.astimezone(ZoneInfo(tz_name)).strftime("%H:%M")
    except (KeyError, ValueError):
        return "unavailable"


def _price_range(low, high) -> str:
    """A low-high price range, or ``unavailable`` when neither side exists."""
    if _missing(low) and _missing(high):
        return "unavailable"
    return f"{_price(low)}–{_price(high)}"


def _watch_line(watchlist: dict) -> str:
    """One neutral watch-list line (hypothesis, never an instruction)."""
    prefix = "Watch (HYPOTHESIS — not validated): "
    candidates = (watchlist or {}).get("candidates") or []
    if not candidates:
        note = (watchlist or {}).get("note") or "no candidate"
        return f"{prefix}none {DASH} {note}"
    candidate = candidates[0]
    rule = candidate.get("rule_version") or (watchlist or {}).get("rule_version") or "unknown"
    side = str(candidate.get("side") or "unknown").lower()
    return (
        f"{prefix}{rule} {side}-side limit at {_price(candidate.get('entry'))} · "
        f"stop {_price(candidate.get('stop'))} · "
        f"target {_price(candidate.get('target'))} · R {_num(candidate.get('r_multiple'))}"
    )


def _vol_line(volatility: dict) -> str:
    """Session and next-24h volatility forecasts with the HAR QLIKE score."""
    session = (volatility or {}).get("session") or {}
    next_24h = (volatility or {}).get("next_24h") or {}
    return (
        f"Vol (baseline — under test): session σ {_pct(session.get('forecast_vol_pct'))} · "
        f"next 24h σ {_pct(next_24h.get('forecast_vol_pct'))} · "
        f"QLIKE HAR {_num(session.get('qlike_har'), 3)} vs clim "
        f"{_num(session.get('qlike_climatology'), 3)}"
    )


def _context_line(context: dict, tz_name: str) -> str:
    """Funding and data-freshness line."""
    funding = (context or {}).get("funding") or {}
    freshness = (context or {}).get("freshness") or {}
    trend = funding.get("trend_7d") or "unavailable"
    bar_time = _local_hhmm(freshness.get("last_5m_open_utc"), tz_name)
    age = _num(freshness.get("age_minutes"), 1)
    return (
        f"Funding 7d: {_rate(funding.get('mean_7d_pct'))} ({trend}) · "
        f"Data: last 5m bar {bar_time} ET, {age} min old"
    )


def _symbol_block(symbol: str, section: dict, tz_name: str) -> list[str]:
    """The compact per-symbol block; one line when the symbol is unavailable."""
    if (section or {}).get("status") != "ok":
        reason = (section or {}).get("reason") or "unavailable"
        return [f"{symbol}: unavailable {DASH} {reason}"]

    regime = section.get("regime") or {}
    daily = regime.get("daily") or {}
    h4 = regime.get("h4") or {}
    if regime.get("stretched") is None:
        stretched = "unavailable"
    else:
        stretched = "stretched" if regime.get("stretched") else "not stretched"
    atr_usd = ("unavailable" if _missing(regime.get("atr14_usd"))
               else f"${_price(regime.get('atr14_usd'))}")
    first = (
        f"{symbol} {_price(section.get('last_price'))} · "
        f"1D {daily.get('trend') or 'unavailable'} / 4h {h4.get('trend') or 'unavailable'} · "
        f"ATR {_pct(regime.get('atr14_pct'))} ({atr_usd}) · "
        f"z {_signed(regime.get('z_sma20_atr'))} ({stretched})"
    )

    levels = section.get("levels") or {}
    session = levels.get("session") or {}
    prices = {name: item.get("price") for name, item in session.items()}
    levels_line = (
        f"Levels: PDH {_price(prices.get('prior_day_high'))} · "
        f"PDL {_price(prices.get('prior_day_low'))} · "
        f"PWH {_price(prices.get('prior_week_high'))} · "
        f"PWL {_price(prices.get('prior_week_low'))} · "
        f"Mid {_price(prices.get('midnight_open'))} · "
        f"Asia {_price_range(prices.get('asia_low'), prices.get('asia_high'))} · "
        f"London {_price_range(prices.get('london_low'), prices.get('london_high'))}"
    )

    sweeps = [str(sweep.get("name")) for sweep in (levels.get("sweeps") or [])
              if sweep.get("name")]
    sweep_line = "Sweeps 24h: " + (", ".join(sweeps) if sweeps else "none")

    return [
        first,
        levels_line,
        sweep_line,
        _watch_line(section.get("watchlist") or {}),
        _vol_line(section.get("volatility") or {}),
        _context_line(section.get("context") or {}, tz_name),
    ]


def _calendar_line(calendar: dict) -> str:
    """Calendar events, an unavailable note, or an empty-day note."""
    if (calendar or {}).get("status") != "ok":
        return "Calendar unavailable"
    events = (calendar or {}).get("events") or []
    if not events:
        return "Calendar: no configured events today"
    rendered = "; ".join(
        f"{event.get('time_local')} {event.get('title')} ({event.get('impact')})"
        for event in events
    )
    return f"Calendar: {rendered}"


def _ledger_lines(ledger: dict) -> list[str]:
    """One tally line per rule version."""
    tally = (ledger or {}).get("tally") or {}
    versions = [version for version in ((ledger or {}).get("rule_versions") or [])
                if version in tally]
    if not versions:
        versions = sorted(tally)
    lines = []
    for version in versions:
        entry = tally.get(version) or {}
        fill = (entry.get("fill_rate") if entry.get("fill_rate") is not None
                else None)
        win = (entry.get("win_rate") if entry.get("win_rate") is not None else None)
        fill_text = "unavailable" if fill is None else f"{float(fill) * 100.0:.2f}%"
        win_text = "unavailable" if win is None else f"{float(win) * 100.0:.2f}%"
        lines.append(
            f"Ledger {version}: resolved {entry.get('resolved')} · fill {fill_text} · "
            f"win {win_text} · avg R {_num(entry.get('avg_r'))}"
        )
    return lines


def _header(report: dict, test: bool, narrative: str | None) -> list[str]:
    """Warning/title header plus the optional narrative paragraph."""
    prefix = "[TEST] " if test else ""
    title = (
        f"NY session report {report.get('report_date')} · "
        f"delivery {_hhmm((report.get('schedule') or {}).get('delivery_local'))} ET · "
        f"open {_hhmm((report.get('schedule') or {}).get('session_open_local'))} ET"
    )
    lines: list[str] = []
    if report.get("stale"):
        symbols = ", ".join(report.get("stale_symbols") or [])
        lines.append(f"{prefix}⚠️ STALE DATA: {symbols} {DASH} not current")
        lines.append(title)
    else:
        lines.append(f"{prefix}{title}")
    if narrative:
        lines.append(narrative)
        lines.append("")
    return lines


def headline(report: dict, test: bool = False, narrative: str | None = None) -> str:
    """The compact plain-text summary, always at most ``LIMIT`` characters."""
    tz_name = str(report.get("timezone") or "UTC")
    header = _header(report, test, narrative)
    blocks = [
        _symbol_block(symbol, section, tz_name)
        for symbol, section in (report.get("symbols") or {}).items()
    ]
    tail = [
        _calendar_line(report.get("calendar") or {}),
        *_ledger_lines(report.get("ledger") or {}),
        FOOTER,
    ]

    def assemble(kept: list[list[str]]) -> str:
        lines = list(header)
        for block in kept:
            lines.extend(block)
        if len(kept) < len(blocks):
            lines.append(TRUNCATED)
        lines.extend(tail)
        return "\n".join(lines)

    kept = list(blocks)
    text = assemble(kept)
    while len(text) > LIMIT and kept:
        kept.pop()
        text = assemble(kept)
    return text


def messages(report: dict, report_md_path, test: bool = False,
             narrative: str | None = None) -> list[str]:
    """The headline message and the full-report attachment message."""
    first = headline(report, test=test, narrative=narrative)
    prefix = "[TEST] " if test else ""
    path = Path(report_md_path).resolve()
    second = f"{prefix}Full report {report.get('report_date')} MEDIA:{path}"
    return [first, second]


def failure_notice(step: str, detail: str, last_good_date, report_date,
                   test: bool = False) -> str:
    """A short failure message for the ops channel."""
    prefix = "[TEST] " if test else ""
    lines = [
        f"{prefix}⛔ Daily NY report FAILED for {report_date}",
        f"Step: {step}",
        f"Detail: {str(detail)[:1500]}",
        f"Last good report: {last_good_date or 'none'}",
        "No report was sent for today. Logs: logs/daily_report/",
    ]
    return "\n".join(lines)[:LIMIT]


def main() -> None:
    """Render the messages from an existing report JSON and write the output files."""
    parser = argparse.ArgumentParser(description="Format the daily report for Telegram")
    parser.add_argument("--report-json", required=True, help="Path to report.json")
    parser.add_argument("--out-dir", required=True, help="Directory for the message files")
    parser.add_argument("--test", action="store_true", help="Prefix messages with [TEST]")
    parser.add_argument("--no-narrative", action="store_true", help="Skip the optional narrative")
    parser.add_argument("--config", default=None, help="Config path (narrative settings)")
    args = parser.parse_args()

    report_path = Path(args.report_json)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    config = common.load_config(args.config)
    if args.no_narrative:
        meta = {"status": "disabled", "text": None, "reasons": []}
    else:
        meta = narrative_mod.generate_narrative(report, config)

    markdown_path = report_path.parent / "report.md"
    rendered = messages(report, markdown_path, test=args.test, narrative=meta.get("text"))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    message_1 = out_dir / "message_1.txt"
    message_2 = out_dir / "message_2.txt"
    narrative_path = out_dir / "narrative.json"
    message_1.write_text(rendered[0], encoding="utf-8")
    message_2.write_text(rendered[1], encoding="utf-8")
    narrative_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "message_1": str(message_1),
        "message_2": str(message_2),
        "narrative": str(narrative_path),
    }))


if __name__ == "__main__":
    main()
