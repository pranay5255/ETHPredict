"""Markdown rendering of report.json: tables, a level map and the fade-v0 decision flowchart.

Written for Telegram's built-in Markdown viewer (and any GitHub-style viewer): plain GFM
tables, and diagrams as box-drawing text inside ```text blocks, which render everywhere.
Deterministic: the same report always renders the same text.
"""

from __future__ import annotations

from scripts.daily_report import present as p

LABEL_MEANINGS = [
    ("`descriptive`", "Measured from data. No claim about the future."),
    ("`hypothesis`", "A rule under forward test in the ledger. **Not validated.**"),
    ("`baseline-under-test`", "A simple forecast scored against a naive benchmark. Not proven."),
    ("`validated`", "Approved by the frozen grader. Nothing in v0 has this label."),
]


def _row(*cells) -> str:
    return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"


def _table(header: list[str], rows: list[list], align: list[str] | None = None) -> list[str]:
    align = align or ["l"] * len(header)
    rule = ["--:" if a == "r" else ":--" for a in align]
    return [_row(*header), _row(*rule), *(_row(*r) for r in rows)]


def _size(candidate: dict, symbol: str) -> str:
    return (f"{candidate.get('size_units', 0):.4f} {symbol} ≈ ${candidate.get('notional_usd', 0):,.0f} "
            f"for ${candidate.get('risk_usd', 0):,.0f} risk")


# --------------------------------------------------------------------------- header


def _header(report: dict) -> list[str]:
    tz = report.get("timezone") or "America/New_York"
    sched = report.get("schedule") or {}
    lines = []
    if report.get("stale"):
        symbols = ", ".join(report.get("stale_symbols") or [])
        limit = next((s["context"]["freshness"]["max_staleness_minutes"] for s in report["symbols"].values()
                      if s.get("status") == "ok"), 10)
        lines.append(f"**⚠️ STALE DATA — {symbols} older than {limit:.0f} min or unavailable. "
                     f"Do not treat as current.**")
        lines.append("")
    lines += [
        f"# 🗽 NY Session Report — {p.nice_date(report['report_date'])}",
        "",
        "> **Read-only decision support. Nothing here is a trading instruction or a validated edge.**",
        f"> Generated {p.local(report.get('generated_at_utc'), tz)} ET · delivered "
        f"{p.local(sched.get('delivery_utc'), tz)} ET · NY AM session "
        f"{p.local(sched.get('session_open_utc'), tz)}–{p.local(sched.get('session_end_utc'), tz)} ET · "
        f"all times {tz}",
        "",
    ]
    return lines


def _glance(report: dict) -> list[str]:
    symbols = list((report.get("symbols") or {}).items())
    head = [""] + [f"{p.SYMBOL_ICONS.get(s, '')} {s}".strip() for s, _ in symbols]
    rows: dict[str, list[str]] = {k: [] for k in (
        "Price", "Daily trend", "4h trend", "Stretch (z)", "Daily range (ATR)", "NY session vol",
        "Funding (7d avg)", "fade-v0 idea", "Data")}
    for symbol, s in symbols:
        if s.get("status") != "ok":
            for key in rows:
                rows[key].append("unavailable" if key != "Data" else "⚠️ unavailable")
            continue
        reg = s.get("regime") or {}
        sess = (s.get("volatility") or {}).get("session") or {}
        fund = (s.get("context") or {}).get("funding") or {}
        fresh = (s.get("context") or {}).get("freshness") or {}
        z = reg.get("z_sma20_atr")
        stretch = "n/a" if p.missing(z) else (
            f"{p.signed(z)} **stretched**" if reg.get("stretched") else f"{p.signed(z)} normal")
        cands = (s.get("watchlist") or {}).get("candidates") or []
        idea = "none" if not cands else "; ".join(
            f"{c['side']}-side at {p.price(c['entry'])} (R {c['r_multiple']:.2f})" for c in cands)
        mean = fund.get("mean_7d_pct")
        arrow = {"rising": "↑", "falling": "↓", "flat": "→"}.get(fund.get("trend_7d"), "")
        rows["Price"].append(f"**{p.price(s.get('last_price'))}**")
        rows["Daily trend"].append(p.trend_text((reg.get("daily") or {}).get("trend")))
        rows["4h trend"].append(p.trend_text((reg.get("h4") or {}).get("trend")))
        rows["Stretch (z)"].append(stretch)
        rows["Daily range (ATR)"].append(f"{p.pct(reg.get('atr14_pct'))} (${p.price(reg.get('atr14_usd'), 0)})")
        rows["NY session vol"].append(f"{p.pct(p.vol_sigma_pct(sess.get('forecast_rv')))} · "
                                      f"{p.vol_compare(sess.get('forecast_rv'), sess.get('climatology_rv'))}")
        rows["Funding (7d avg)"].append("n/a" if p.missing(mean) else
                                        f"{'longs' if mean > 0 else 'shorts'} pay {abs(mean):.4f}%/h {arrow}")
        rows["fade-v0 idea"].append(idea)
        age = fresh.get("age_minutes")
        rows["Data"].append(("✅" if fresh.get("stale") is False else "⚠️") +
                            ("" if p.missing(age) else f" {age:.0f} min old"))
    table = _table(head, [[f"**{k}**", *v] for k, v in rows.items()], ["l"] + ["r"] * len(symbols))
    return ["## At a glance", "", *table, ""]


def _timeline(report: dict) -> list[str]:
    tz = report.get("timezone") or "America/New_York"
    sched = report.get("schedule") or {}
    cal = report.get("calendar") or {}
    events = [(p.local(sched.get("generation_utc"), tz), "report generated"),
              (p.local(sched.get("delivery_utc"), tz), "report delivered")]
    open_t, end_t = p.local(sched.get("session_open_utc"), tz), p.local(sched.get("session_end_utc"), tz)
    events += [(open_t, "┌─ NY AM session opens"), (end_t, "└─ NY AM session ends")]
    for e in cal.get("events") or []:
        events.append((e.get("time_local"), f"📅 {e.get('title')} ({e.get('impact')})"))
    events.sort(key=lambda item: (item[0], 0 if "┌" in item[1] else 2 if "└" in item[1] else 1))
    lines, inside = [], False
    for t, text in events:
        if "┌" in text:
            inside = True
        elif "└" in text:
            inside = False
        elif inside:
            text = "│  " + text
        lines.append(f"{t}  {text}")
    note = {"ok": "", "unavailable": "  (calendar unavailable today)"}.get(cal.get("status"), "")
    return ["## Today's timeline (ET)" + note, "", "```text", *lines, "```", ""]


def _labels() -> list[str]:
    return ["## How to read the labels", "", *_table(["Label", "Meaning"], [list(r) for r in LABEL_MEANINGS]), ""]


# --------------------------------------------------------------------------- per symbol


def _regime(s: dict) -> list[str]:
    reg = s.get("regime") or {}
    daily, h4 = reg.get("daily"), reg.get("h4")
    rows = []
    for name, st in (("Daily", daily), ("4h", h4)):
        if not st:
            rows.append([name, "unavailable", "", "", "", "", ""])
            continue
        rows.append([name, p.trend_text(st.get("trend")), p.price(st.get("close"), 2), p.price(st.get("sma"), 2),
                     p.signed(st.get("sma_slope_pct"), 2, "%"),
                     p.price(st.get("ema50"), 2) if "ema50" in st else "—",
                     "n/a" if p.missing(st.get("pct_b")) else f"{st['pct_b']:.2f}"])
    return [
        "### 1 · Regime `descriptive`", "",
        *_table(["Timeframe", "Trend", "Close", "SMA20", "SMA20 slope (5 bars)", "EMA50", "%B"], rows,
                ["l", "l", "r", "r", "r", "r", "r"]),
        "",
        f"> Price is **{p.stretch_text(reg.get('z_sma20_atr'))}**. Typical daily range (ATR14) is "
        f"**{p.pct(reg.get('atr14_pct'))}** (${p.price(reg.get('atr14_usd'), 2)}). "
        "%B reads 0 at the lower Bollinger band and 1 at the upper; |z| ≥ 1.5 counts as stretched.",
        "",
    ]


def _levels(s: dict, tz: str) -> list[str]:
    lv = s.get("levels") or {}
    session = lv.get("session") or {}
    ladder = p.ladder_rows(s)
    width = max((len(p.price(r["price"], 2)) for r in ladder), default=8)
    diagram = []
    for r in ladder:
        if r["kind"] == "price":
            diagram.append(f"▶{p.price(r['price'], 2):>{width}} ┼──── PRICE NOW")
            continue
        flag = "⚡" if r["swept"] else " "
        atr = "" if p.missing(r["atr"]) else f"{p.signed(r['atr'], 1)} ATR"
        diagram.append(f" {p.price(r['price'], 2):>{width}} ┤ {flag} {r['label']:<16}"
                       f"{p.signed(r['pct'], 2, '%'):>8}  {atr:>9}")
    rows = []
    for r in ladder:
        if r["kind"] == "price":
            continue
        established = (session.get(r["name"]) or {}).get("established_at")
        rows.append([r["label"], p.price(r["price"], 2), p.signed(r["pct"], 2, "%"),
                     "n/a" if p.missing(r["atr"]) else p.signed(r["atr"], 2),
                     p.local(established, tz, "%a %H:%M"), "⚡ yes" if r["swept"] else ""])
    out = ["### 2 · Key levels (ICT) `descriptive`", "",
           "Where price sits among today's levels, from high to low. ⚡ marks a level swept in the last 24h "
           "(a wick through it, then a close back inside).", "",
           "```text", *diagram, "```", "",
           *_table(["Level", "Price", "From price", "In ATR", "Set at (ET)", "Swept 24h"], rows,
                   ["l", "r", "r", "r", "l", "l"]), ""]
    fvgs = lv.get("fvgs") or {}
    fvg_rows = [[tf, f"{'🟢' if f['kind'] == 'bullish' else '🔴'} {f['kind']}",
                 f"{p.price(f['low'], 2)} – {p.price(f['high'], 2)}", p.price(f.get("distance"), 2),
                 p.local(f.get("created_at"), tz, "%a %d %b %H:%M")]
                for tf in ("4h", "1h") for f in fvgs.get(tf) or []]
    out += ["**Unfilled fair value gaps** (nearest first)", ""]
    out += (_table(["TF", "Type", "Zone", "Distance", "Formed (ET)"], fvg_rows, ["l", "l", "r", "r", "l"])
            if fvg_rows else ["None open."])
    sweeps = lv.get("sweeps") or []
    sweep_rows = [[p.level_label(x["name"]), "high (wick above)" if x["side"] == "high" else "low (wick below)",
                   p.price(x["price"], 2), p.price(x.get("extreme"), 2), p.price(x.get("close"), 2),
                   p.local(x.get("time"), tz, "%a %H:%M")] for x in sweeps]
    out += ["", "**Liquidity sweeps, last 24h**", ""]
    out += (_table(["Level", "Side", "Level price", "Wick to", "Closed at", "When (ET)"], sweep_rows,
                   ["l", "l", "r", "r", "r", "l"]) if sweep_rows else ["None."])
    return out + [""]


def _flow(s: dict, symbol: str, tz: str) -> list[str]:
    watch = s.get("watchlist") or {}
    reg = s.get("regime") or {}
    z, thr = watch.get("z"), watch.get("z_threshold") or 1.5
    atr = reg.get("atr14_usd")
    cands = watch.get("candidates") or []
    lines = ["fade-v0 decision path for today", ""]
    if p.missing(z):
        return lines + [" [1] Stretched?   z unavailable ............ ✘", "        │",
                        "        └──▶ no fade-v0 idea today"]
    stretched = abs(z) >= thr
    lines += [f" [1] Stretched?   |z| = {abs(z):.2f} {'≥' if stretched else '<'} {thr:.2f} "
              f"{'.' * 8} {'✔ yes' if stretched else '✘ no'}", "        │"]
    if not stretched:
        return lines + ["        └──▶ no fade-v0 idea today (price near its average)"]
    up = z > 0
    lines += [f" [2] Direction    stretched {'UP' if up else 'DOWN'} → {'short' if up else 'long'}-side fade",
              "        │"]
    if not cands:
        return lines + [f" [3] Entry        no {'high' if up else 'low'}-side level beyond price with an opposite "
                        "target", "        │", "        └──▶ no fade-v0 idea today"]
    c = cands[0]
    sign = "+" if up else "−"
    stop_pct = p.pct_from(c["entry"], c["stop"])
    lines += [
        f" [3] Entry        nearest {'high' if up else 'low'}-side level {'above' if up else 'below'} price"
        f"{' (swept preferred)' if c.get('entry_swept') else ''}",
        f"                  → {p.level_label(c['entry_level'])} {p.price(c['entry'], 2)}"
        f"{'  ⚡ swept' if c.get('entry_swept') else ''}",
        "        │",
        f" [4] Stop         entry {sign} 1.5 × ATR ({p.price(atr, 2)}) = {p.price(c['stop'], 2)}"
        f"  ({p.signed(stop_pct, 2, '%')})",
        "        │",
        f" [5] Target       opposite end of the range → {p.level_label(c['target_level'])} "
        f"{p.price(c['target'], 2)}",
        "        │",
        f" [6] Outcome      R {c['r_multiple']:.2f} · size {c['size_units']:.4f} {symbol} · valid 72h",
        f"                  (until {p.local(c['valid_until_utc'], tz, '%a %d %b %H:%M')} ET), then scored",
    ]
    return lines


def _watchlist(s: dict, symbol: str, tz: str) -> list[str]:
    watch = s.get("watchlist") or {}
    out = ["### 3 · Watch list `hypothesis` — HYPOTHESIS — not validated", "",
           "```text", *_flow(s, symbol, tz), "```", ""]
    for c in watch.get("candidates") or []:
        rows = [
            ["Rule", c.get("rule_version")],
            ["Side", f"{c.get('side')}-side limit (conditional, not an instruction)"],
            ["Entry", f"{p.price(c.get('entry'), 2)} — {p.level_label(c.get('entry_level', ''))}"
                      f"{' ⚡ swept' if c.get('entry_swept') else ''}"],
            ["Stop", f"{p.price(c.get('stop'), 2)} ({p.signed(p.pct_from(c.get('entry'), c.get('stop')), 2, '%')})"],
            ["Target", f"{p.price(c.get('target'), 2)} — {p.level_label(c.get('target_level', ''))}"],
            ["Reward / risk", f"R {c.get('r_multiple', 0):.2f}"],
            ["Size", _size(c, symbol)],
            ["Valid until", f"{p.local(c.get('valid_until_utc'), tz, '%a %d %b %H:%M')} ET"],
        ]
        out += _table(["Field", "Value"], rows) + [""]
    if not watch.get("candidates"):
        out += [f"_{watch.get('note') or 'No candidate.'}_", ""]
    out += ["> Every idea is logged to the forward ledger when it is generated and scored after 72h "
            "(fill, then stop, target or timeout). It stays a hypothesis until the ledger says otherwise.", ""]
    return out


def _volatility(s: dict) -> list[str]:
    vol = s.get("volatility") or {}
    rows = []
    for name, key in (("NY session", "session"), ("Next 24h", "next_24h")):
        v = vol.get(key) or {}
        if v.get("status") != "ok":
            rows.append([f"{name} {v.get('window_local', '')}", "unavailable", "", "", "", ""])
            continue
        har, clim = v.get("qlike_har"), v.get("qlike_climatology")
        score = "n/a" if p.missing(har) or p.missing(clim) else (
            f"{har:.3f} vs {clim:.3f} " + ("HAR ✔" if v.get("har_beats_climatology") else "usual ✔"))
        rows.append([f"{name} {v.get('window_local', '')} ET", p.pct(p.vol_sigma_pct(v.get("forecast_rv"))),
                     p.pct(p.vol_sigma_pct(v.get("climatology_rv"))), p.pct(p.vol_sigma_pct(v.get("last_rv"))),
                     p.vol_compare(v.get("forecast_rv"), v.get("climatology_rv")), score])
    return ["### 4 · Volatility outlook `baseline-under-test` — baseline — under test", "",
            *_table(["Window", "Forecast σ", "Usual σ (30d)", "Last σ", "Vs usual", "QLIKE HAR vs usual (30d)"],
                    rows, ["l", "r", "r", "r", "l", "r"]), "",
            "> σ is the volatility of 5-minute returns over the window (√ of realised variance). The forecast is "
            "a HAR-RV model; \"usual\" is the 30-day average. QLIKE scores both on the last 30 days; lower is "
            "better.", ""]


def _context(s: dict, tz: str) -> list[str]:
    ctx = s.get("context") or {}
    f = ctx.get("funding") or {}
    fresh = ctx.get("freshness") or {}
    rows = [
        ["Funding, last hour", p.signed(f.get("last_rate_pct"), 4, "%")],
        ["Funding, 7-day avg", f"{p.signed(f.get('mean_7d_pct'), 4, '%')} per hour ({f.get('payer', 'n/a')})"],
        ["Funding, prior 7 days", p.signed(f.get("mean_prev_7d_pct"), 4, "%")],
        ["Funding trend", f.get("trend_7d") or "n/a"],
        ["Funding, annualised (7d)", p.signed(f.get("apr_7d_pct"), 2, "%")],
        ["Last 5m bar", f"{p.local(fresh.get('last_5m_open_utc'), tz)}–{p.local(fresh.get('last_5m_close_utc'), tz)}"
                        f" ET ({'n/a' if p.missing(fresh.get('age_minutes')) else f'{fresh['age_minutes']:.0f}'}"
                        f" min old, limit {fresh.get('max_staleness_minutes', 10):.0f})"],
        ["Data status", "✅ fresh" if fresh.get("stale") is False else "⚠️ stale"],
    ]
    return ["### 5 · Context `descriptive`", "", *_table(["Item", "Value"], rows, ["l", "r"]),
            "", "> Positive funding means longs pay shorts (Lighter funding is paid hourly).", ""]


def _symbol(symbol: str, s: dict, tz: str) -> list[str]:
    icon = p.SYMBOL_ICONS.get(symbol)
    title = f"## {icon} {symbol}" if icon else f"## {symbol}"
    if s.get("status") != "ok":
        return ["---", "", title, "", f"Data unavailable: {s.get('reason') or 'unknown'}.", ""]
    return ["---", "", f"{title} — {p.price(s.get('last_price'))}", "",
            *_regime(s), *_levels(s, tz), *_watchlist(s, symbol, tz), *_volatility(s), *_context(s, tz)]


# --------------------------------------------------------------------------- tail


def _calendar(report: dict) -> list[str]:
    cal = report.get("calendar") or {}
    out = ["---", "", "## 📅 Calendar `descriptive`", ""]
    if cal.get("status") != "ok":
        return out + [f"Calendar unavailable: {cal.get('reason') or 'no data'}. No events are invented.", ""]
    events = cal.get("events") or []
    if not events:
        return out + ["No configured events today (USD, high/medium impact).", ""]
    rows = [[e.get("time_local"), e.get("title"), e.get("impact"), e.get("forecast") or "—",
             e.get("previous") or "—"] for e in events]
    return out + _table(["Time (ET)", "Event", "Impact", "Forecast", "Previous"], rows) + [""]


def _ci(interval, fmt) -> str:
    return "" if not interval else f" ({fmt(interval[0])} to {fmt(interval[1])})"


def _ledger(report: dict) -> list[str]:
    ledger = report.get("ledger") or {}
    tally = ledger.get("tally") or {}
    out = ["## 📒 Forward ledger `hypothesis`", "",
           "The clean forward test: every watch-list idea since the first report, scored conservatively.", ""]
    if not tally:
        out += ["No resolved candidates yet.", ""]
    else:
        rows = []
        for version, t in tally.items():
            pct = lambda x: f"{x * 100:.0f}%"  # noqa: E731
            rows.append([version, t.get("resolved", 0), t.get("open", 0),
                         "n/a" if t.get("fill_rate") is None else pct(t["fill_rate"]),
                         ("n/a" if t.get("win_rate") is None else pct(t["win_rate"])) +
                         _ci(t.get("win_rate_ci95"), pct),
                         ("n/a" if t.get("avg_r") is None else f"{t['avg_r']:+.2f}") +
                         _ci(t.get("avg_r_ci95"), lambda x: f"{x:+.2f}")])
        out += _table(["Rule", "Resolved", "Open", "Fill rate", "Win rate (95% CI)", "Avg R (95% CI)"], rows,
                      ["l", "r", "r", "r", "r", "r"]) + [""]
    recent = ledger.get("recent") or []
    if recent:
        rows = [[r.get("report_date"), r.get("symbol"), r.get("side"), r.get("status"),
                 "" if r.get("r") is None else f"{r['r']:+.2f}"] for r in recent]
        out += ["**Last 10 days**", "", *_table(["Date", "Symbol", "Side", "Status", "R"], rows,
                                                ["l", "l", "l", "l", "r"]), ""]
    return out


def _journal(report: dict) -> list[str]:
    return ["## 📝 Journal `descriptive`", "",
            "Fill this in after the session:", "",
            "- [ ] Which watch-list levels did I take or skip, and why?",
            "- [ ] Entry, exit and result in R:",
            "- [ ] Emotions and any rule breaks:",
            "- [ ] One lesson for tomorrow:", ""]


def render_markdown(report: dict) -> str:
    tz = report.get("timezone") or "America/New_York"
    lines = _header(report) + _glance(report) + _timeline(report) + _labels()
    for symbol, section in (report.get("symbols") or {}).items():
        lines += _symbol(symbol, section, tz)
    lines += _calendar(report) + _ledger(report) + _journal(report)
    return "\n".join(lines).rstrip() + "\n"
