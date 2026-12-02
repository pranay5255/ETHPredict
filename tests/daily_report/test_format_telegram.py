"""Acceptance tests for scripts/daily_report/format_telegram.py and narrative.py."""

import copy
import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from scripts.daily_report import build_report as br
from scripts.daily_report import format_telegram as ft
from scripts.daily_report import narrative as nv

AS_OF = pd.Timestamp("2026-12-03T10:40Z")
LIMIT = 3800  # Telegram caps a message at 4096 characters; keep a margin.


@pytest.fixture
def report(report_cfg):
    return br.build_report(report_cfg, AS_OF)


def test_headline_fits_and_covers_each_symbol(report):
    text = ft.headline(report)
    assert len(text) <= LIMIT
    for needle in ("BTC", "ETH", "Thu 3 Dec 2026", "hypothesis", "baseline", "ATR", "Asia", "London",
                   "Day high", "Day low", "Week high", "PRICE NOW", "Trend", "Funding", "Read-only"):
        assert needle in text, needle
    assert "min old" in text  # data freshness per symbol
    lower = text.lower()
    for phrase in ("buy now", "sell now", "go long", "go short", "enter now", "you should"):
        assert phrase not in lower


def test_headline_watchlist_candidate_is_shown(report_cfg):
    report_cfg["fade"] = {**report_cfg["fade"], "z_threshold": 0.0}
    rep = br.build_report(report_cfg, AS_OF)
    text = ft.headline(rep)
    assert "fade-v0 idea" in text and "not validated" in text and "Stop" in text and "Target" in text
    assert "R " in text and "risk" in text


def _balanced(text):
    import re
    stack = []
    for closing, tag in re.findall(r"<(/?)(\w+)[^>]*>", text):
        if closing:
            assert stack and stack.pop() == tag, text
        else:
            stack.append(tag)
    assert not stack


def test_headline_is_telegram_html(report_cfg, report):
    report_cfg["fade"] = {**report_cfg["fade"], "z_threshold": 0.0}
    for rep in (report, br.build_report(report_cfg, AS_OF)):
        text = ft.headline(rep, test=True, narrative="Calm <start> & quiet.")
        _balanced(text)
        assert "&lt;start&gt; &amp; quiet" in text  # dynamic text is escaped
        assert "_" not in text.replace("fade-v0", "")  # no raw snake_case keys reach Telegram
        tags = set(__import__("re").findall(r"</?(\w+)", text))
        assert tags <= {"b", "i", "pre", "code", "blockquote"}, tags
    _balanced(ft.failure_notice("build_report", "Traceback <x> & y", "2026-12-02", "2026-12-03"))


def test_stale_and_test_prefix(report_cfg):
    stale = br.build_report(report_cfg, AS_OF + pd.Timedelta(minutes=45))
    text = ft.headline(stale, test=True)
    first = text.splitlines()[0]
    assert first.startswith("[TEST]") and "STALE" in first


def test_headline_truncates_many_symbols(report):
    big = copy.deepcopy(report)
    for i in range(40):
        big["symbols"][f"X{i}"] = copy.deepcopy(report["symbols"]["BTC"])
    text = ft.headline(big)
    assert len(text) <= LIMIT
    assert "full report" in text.lower()


def test_unavailable_symbol_in_headline(report):
    rep = copy.deepcopy(report)
    rep["symbols"]["SOL"] = {"status": "unavailable", "reason": "no 5m candles in lake", "last_price": None,
                             "data_hash": None, "regime": None, "levels": None, "watchlist": None,
                             "volatility": None, "context": None}
    text = ft.headline(rep)
    assert "SOL" in text and "unavailable" in text


def test_messages_attach_full_report(report, tmp_path):
    md = tmp_path / "report.md"
    md.write_text("x")
    msgs = ft.messages(report, md)
    assert len(msgs) == 2 and len(msgs[0]) <= LIMIT
    assert f"MEDIA:{md.resolve()}" in msgs[1]
    with_narr = ft.messages(report, md, narrative="Calm overnight range.")
    assert "Calm overnight range." in with_narr[0] and len(with_narr[0]) <= LIMIT


def test_failure_notice():
    text = ft.failure_notice("refresh_data", "Lighter verification page", last_good_date="2026-12-02",
                             report_date="2026-12-03", test=True)
    assert text.startswith("[TEST]")
    assert "refresh_data" in text and "2026-12-02" in text and "2026-12-03" in text and "FAILED" in text.upper()
    assert len(text) <= LIMIT
    long_detail = ft.failure_notice("build", "x" * 10_000, last_good_date=None, report_date="2026-12-03")
    assert len(long_detail) <= LIMIT and "none" in long_detail.lower()


def test_check_narrative_numbers_must_come_from_json(report):
    price = report["symbols"]["BTC"]["last_price"]
    atr_pct = report["symbols"]["BTC"]["regime"]["atr14_pct"]
    good = f"BTC trades near {price:,.2f} with daily ATR around {atr_pct:.2f}% on 2026-12-03."
    ok, reasons = nv.check_narrative(good, report)
    assert ok, reasons
    ok, reasons = nv.check_narrative("BTC H4 and ATR14 over 7d and 24h.", report)
    assert ok, reasons  # digits inside names are not numeric claims
    ok, reasons = nv.check_narrative("BTC z_sma20_atr is low.", report)
    assert not ok and any("z_sma20_atr" in r for r in reasons)
    ok, reasons = nv.check_narrative("BTC may reach 123456.78 today.", report)
    assert not ok and any("123456.78" in r for r in reasons)


@pytest.mark.parametrize("text", ["Consider a buy near the low.", "Sell the rally.", "A long setup is forming.",
                                  "Shorts look attractive.", "BUY NOW"])
def test_check_narrative_rejects_trade_words(report, text):
    ok, reasons = nv.check_narrative(text, report)
    assert not ok and reasons


def test_generate_narrative_timeout_and_rejection_fall_back(report):
    cfg = {"narrative": {"enabled": True, "model": "m", "timeout_seconds": 60}}

    def timeout(prompt, model, seconds):
        raise subprocess.TimeoutExpired("opencode", seconds)

    result = nv.generate_narrative(report, cfg, runner=timeout)
    assert result["text"] is None and result["status"] == "timeout"
    result = nv.generate_narrative(report, cfg, runner=lambda p, m, s: "Price could hit 999999.99 soon.")
    assert result["text"] is None and result["status"] == "rejected" and result["reasons"]
    result = nv.generate_narrative(report, cfg, runner=lambda p, m, s: "\x1b[0m> build · m\nQuiet overnight tape.\n")
    assert result["status"] == "ok" and result["text"] == "Quiet overnight tape."
    seen = {}

    def capture(prompt, model, seconds):
        seen.update(prompt=prompt, model=model, seconds=seconds)
        return "Quiet."

    nv.generate_narrative(report, cfg, runner=capture)
    assert seen["model"] == "m" and seen["seconds"] == 30  # 60 s budget split over 2 attempts
    calls = []

    def flaky(prompt, model, seconds):
        calls.append(seconds)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired("opencode", seconds)
        return "Quiet tape."

    assert nv.generate_narrative(report, cfg, runner=flaky)["status"] == "ok" and calls == [30, 30]
    assert "buy" in seen["prompt"].lower() and "number" in seen["prompt"].lower()  # rules stated to the model
    assert nv.generate_narrative(report, {"narrative": {"enabled": False}})["status"] == "disabled"


def test_main_writes_message_files(report_cfg, tmp_path, monkeypatch):
    rep = br.build_report(report_cfg, AS_OF)
    paths = br.write_outputs(report_cfg, rep)
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["format_telegram", "--report-json", paths["json"], "--out-dir", str(out),
                                     "--no-narrative", "--test"])
    ft.main()
    first = (out / "message_1.txt").read_text()
    second = (out / "message_2.txt").read_text()
    assert first.startswith("[TEST]") and len(first) <= LIMIT
    assert "MEDIA:" in second and str(Path(paths["markdown"]).resolve()) in second
    meta = json.loads((out / "narrative.json").read_text())
    assert meta["status"] == "disabled"
