"""Telegram messages for the daily NY-session report (Telegram HTML).

Hermes sends any text that contains HTML tags with Telegram's HTML parse mode; plain text
is converted as Markdown, which turns names like ``prior_day_low`` into italics. So every
message here is HTML: bold headers, plain-English lines, and a monospace price ladder in
<pre>. All dynamic text is escaped.

The deterministic report.json is the source of truth; this module only presents it. The
full report goes as a Markdown attachment. Telegram caps a message at 4096 characters, so
``LIMIT`` leaves a margin and whole symbol blocks are dropped from the end if needed.
"""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

from scripts.daily_report import common, narrative as narrative_mod
from scripts.daily_report import present as p

LIMIT = 3800
TRUNCATED = "<i>… more symbols in the full report</i>"


def _e(value) -> str:
    return escape(str(value), quote=False)


def _title(report: dict, test: bool) -> list[str]:
    tz = report.get("timezone") or "America/New_York"
    schedule = report.get("schedule") or {}
    prefix = "[TEST] " if test else ""
    lines = []
    if report.get("stale"):
        symbols = ", ".join(report.get("stale_symbols") or [])
        lines.append(f"{prefix}⚠️ <b>STALE DATA</b> — {_e(symbols)} not current. Treat with care.")
        prefix = ""
    lines.append(f"{prefix}<b>🗽 NY Session Brief · {_e(p.nice_date(report['report_date']))}</b>")
    lines.append(f"<i>Session opens {_e(p.local(schedule.get('session_open_utc'), tz))} ET · "
                 f"data as of {_e(p.local(report.get('generated_at_utc'), tz))} ET</i>")
    return lines


def _candidate_lines(candidate: dict, symbol: str, tz: str) -> list[str]:
    side = "Short-side" if candidate.get("side") == "short" else "Long-side"
    entry_level = p.level_label(candidate.get("entry_level", ""), short=True)
    swept = " ⚡swept" if candidate.get("entry_swept") else ""
    stop_pct = p.pct_from(candidate.get("entry"), candidate.get("stop"))
    rows = [
        f"{side} fade at {p.price(candidate.get('entry'))}",
        f"  ({entry_level}{swept})",
        f"Stop    {p.price(candidate.get('stop')):>10}  {p.signed(stop_pct, 1, '%')}",
        f"Target  {p.price(candidate.get('target')):>10}  "
        f"{p.level_label(candidate.get('target_level', ''), short=True)}",
        f"Reward/risk  R {candidate.get('r_multiple', 0):.2f}",
        f"Size {candidate.get('size_units', 0):.4f} {symbol} ≈ ${candidate.get('notional_usd', 0):,.0f}"
        f" for ${candidate.get('risk_usd', 0):,.0f} risk",
        f"Valid until {p.local(candidate.get('valid_until_utc'), tz, '%a %H:%M')} ET",
    ]
    return ["🎯 <b>fade-v0 idea</b> <i>(hypothesis, not validated)</i>",
            "<pre>" + _e("\n".join(rows)) + "</pre>"]


def _symbol_block(symbol: str, section: dict, tz: str) -> list[str]:
    icon = p.SYMBOL_ICONS.get(symbol, "•")
    if section.get("status") != "ok":
        return ["", f"<b>{icon} {_e(symbol)}</b> — data unavailable ({_e(section.get('reason') or 'unknown')})"]
    regime = section.get("regime") or {}
    daily, h4 = regime.get("daily") or {}, regime.get("h4") or {}
    vol = section.get("volatility") or {}
    sess, day = vol.get("session") or {}, vol.get("next_24h") or {}
    context = section.get("context") or {}
    fresh = context.get("freshness") or {}
    watch = section.get("watchlist") or {}

    lines = ["", f"<b>{icon} {_e(symbol)}  {_e(p.price(section.get('last_price')))}</b>"]
    lines.append(f"Trend: {_e(p.trend_text(daily.get('trend')))} daily · {_e(p.trend_text(h4.get('trend')))} 4h")
    lines.append(f"🌡 Price is {_e(p.stretch_text(regime.get('z_sma20_atr')))}")
    lines.append(f"📏 Typical daily range (ATR) {_e(p.pct(regime.get('atr14_pct')))} "
                 f"≈ ${_e(p.price(regime.get('atr14_usd'), 0))}")
    s_sig, s_usual = p.vol_sigma_pct(sess.get("forecast_rv")), p.vol_sigma_pct(sess.get("climatology_rv"))
    d_sig = p.vol_sigma_pct(day.get("forecast_rv"))
    lines.append(f"🌊 Vol forecast <i>(baseline)</i>: NY session {_e(p.pct(s_sig))} (usual {_e(p.pct(s_usual))}) → "
                 f"<b>{_e(p.vol_compare(sess.get('forecast_rv'), sess.get('climatology_rv')))}</b> · "
                 f"next 24h {_e(p.pct(d_sig))}")
    lines.append(f"💸 Funding: {_e(p.funding_text(context.get('funding')))}")

    ladder = p.ladder_text(section)
    if ladder:
        lines.append("<b>Key levels</b> <i>(% from price · ⚡ swept in last 24h)</i>")
        lines.append("<pre>" + _e("\n".join(ladder)) + "</pre>")

    candidates = watch.get("candidates") or []
    if candidates:
        for candidate in candidates:
            lines.extend(_candidate_lines(candidate, symbol, tz))
    else:
        z = watch.get("z")
        reason = ("price not stretched" if not p.missing(z) and abs(z) < (watch.get("z_threshold") or 1.5)
                  else "no qualifying level")
        lines.append(f"🎯 fade-v0 <i>(hypothesis)</i>: no idea today — {_e(reason)}")

    age = fresh.get("age_minutes")
    ok = "✅" if fresh.get("stale") is False else "⚠️"
    lines.append(f"{ok} <i>Last 5m bar {_e(p.local(fresh.get('last_5m_close_utc'), tz))} ET"
                 f" ({'n/a' if p.missing(age) else f'{age:.0f} min old'})</i>")
    return lines


def _calendar_lines(calendar: dict) -> list[str]:
    if calendar.get("status") != "ok":
        return ["📅 <i>Calendar unavailable today</i>"]
    events = calendar.get("events") or []
    if not events:
        return ["📅 No high/medium USD events today"]
    out = ["📅 <b>Today (ET)</b>"]
    for event in events:
        out.append(f"  {_e(event.get('time_local'))} · {_e(event.get('title'))} <i>({_e(event.get('impact'))})</i>")
    return out


def _ledger_lines(ledger: dict) -> list[str]:
    tally = ledger.get("tally") or {}
    if not tally:
        return ["📒 Forward ledger: no candidates scored yet"]
    out = []
    for version, t in tally.items():
        win = "n/a" if t.get("win_rate") is None else f"{t['win_rate'] * 100:.0f}%"
        avg = "n/a" if t.get("avg_r") is None else f"{t['avg_r']:+.2f}R"
        out.append(f"📒 Ledger {_e(version)}: {t.get('resolved', 0)} resolved · {t.get('open', 0)} open · "
                   f"win {win} · avg {avg}")
    return out


FOOTER = ("<i>Read-only decision support — nothing here is a trading instruction or a validated edge. "
          "Full report attached below.</i>")


def headline(report: dict, test: bool = False, narrative: str | None = None) -> str:
    """The Telegram brief (HTML), always at most ``LIMIT`` characters."""
    tz = str(report.get("timezone") or "America/New_York")
    header = _title(report, test)
    if narrative:
        header += ["", f"<blockquote>{_e(narrative)}</blockquote>"]
    blocks = [_symbol_block(symbol, section, tz) for symbol, section in (report.get("symbols") or {}).items()]
    tail = ["", *_calendar_lines(report.get("calendar") or {}), *_ledger_lines(report.get("ledger") or {}),
            "", FOOTER]

    def assemble(kept: list[list[str]]) -> str:
        lines = list(header)
        for block in kept:
            lines.extend(block)
        if len(kept) < len(blocks):
            lines += ["", TRUNCATED]
        return "\n".join(lines + tail)

    kept = list(blocks)
    text = assemble(kept)
    while len(text) > LIMIT and kept:
        kept.pop()
        text = assemble(kept)
    return text


def messages(report: dict, report_md_path, test: bool = False, narrative: str | None = None) -> list[str]:
    """The brief and the full-report attachment (Hermes attaches MEDIA:<path>)."""
    first = headline(report, test=test, narrative=narrative)
    prefix = "[TEST] " if test else ""
    path = Path(report_md_path).resolve()
    second = (f"{prefix}📄 <b>Full report</b> · {_e(p.nice_date(report['report_date']))} "
              f"<i>(tables, level map, rule flowchart)</i> MEDIA:{path}")
    return [first, second]


def failure_notice(step: str, detail: str, last_good_date, report_date, test: bool = False) -> str:
    """Failure message (HTML) naming the step and the last good report."""
    prefix = "[TEST] " if test else ""
    lines = [
        f"{prefix}⛔ <b>Daily NY report FAILED</b> · {_e(report_date)}",
        f"Step: <code>{_e(step)}</code>",
        f"Last good report: {_e(last_good_date or 'none')}",
        "No report was sent for today. Logs: <code>logs/daily_report/</code>",
        "<pre>" + _e(str(detail)[:1500]) + "</pre>",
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
    print(json.dumps({"message_1": str(message_1), "message_2": str(message_2), "narrative": str(narrative_path)}))


if __name__ == "__main__":
    main()
