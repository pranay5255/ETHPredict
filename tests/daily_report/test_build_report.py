"""Acceptance tests for scripts/daily_report/build_report.py (synthetic lake from conftest.py)."""

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from scripts.daily_report import build_report as br
from scripts.daily_report import ledger as lg
from tests.daily_report.conftest import build_synthetic_lake

AS_OF = pd.Timestamp("2026-12-03T10:40Z")  # 05:40 ET, the scheduled generation time
GOLDEN = Path(__file__).parent / "golden" / "report.md"
ALLOWED = {"descriptive", "hypothesis", "baseline-under-test"}  # nothing is "validated" in v0


def labels(report):
    found = [section["label"] for sym in report["symbols"].values() if sym["status"] == "ok"
             for section in (sym["regime"], sym["levels"], sym["watchlist"], sym["volatility"], sym["context"])]
    found += [report["calendar"]["label"], report["ledger"]["label"], report["journal"]["label"]]
    return found


def test_report_structure_and_labels(report_cfg):
    report = br.build_report(report_cfg, AS_OF)
    assert report["schema_version"] == "daily_report/v0"
    assert report["report_date"] == "2026-12-03"
    assert report["schedule"]["delivery_local"].startswith("2026-12-03T06:00")
    assert report["stale"] is False
    assert set(labels(report)) <= ALLOWED
    assert "validated" not in json.dumps(report["evidence_labels"]).replace("not validated", "")
    for symbol in ("BTC", "ETH"):
        sym = report["symbols"][symbol]
        assert sym["status"] == "ok"
        assert sym["watchlist"]["label"] == "hypothesis"
        assert sym["volatility"]["label"] == "baseline-under-test"
        assert sym["regime"]["atr14_usd"] > 0
        assert sym["regime"]["daily"]["trend"] in {"up", "down", "mixed"}
        assert sym["levels"]["session"]["london_high"]["price"] is not None
        assert sym["volatility"]["next_24h"]["status"] == "ok"
        assert sym["volatility"]["session"]["status"] == "ok"
        assert sym["volatility"]["next_24h"]["qlike_n"] == 30
        assert sym["context"]["freshness"]["age_minutes"] == pytest.approx(0.0)
        assert sym["context"]["freshness"]["stale"] is False
        assert sym["context"]["funding"]["trend_7d"] in {"rising", "falling", "flat"}
        assert len(sym["data_hash"]) == 64
        assert sym["last_price"] > 0
    json.dumps(report)  # fully JSON-serialisable


def test_calendar_filtered_to_today_and_config(report_cfg):
    cal = br.build_report(report_cfg, AS_OF)["calendar"]
    assert cal["status"] == "ok"
    assert [(e["time_local"], e["title"]) for e in cal["events"]] == [
        ("08:30", "Unemployment Claims"), ("10:00", "ISM Services PMI")]


def test_calendar_missing_is_unavailable(report_cfg):
    (Path(report_cfg["lake_root"]) / "_calendar" / "latest.json").unlink()
    report = br.build_report(report_cfg, AS_OF)
    assert report["calendar"]["status"] == "unavailable" and report["calendar"]["events"] == []
    assert "calendar unavailable" in br.render_markdown(report).lower()


def test_missing_symbol_renders_unavailable(report_cfg):
    report_cfg["symbols"] = ["BTC", "ETH", "SOL"]
    report = br.build_report(report_cfg, AS_OF)
    assert report["symbols"]["SOL"]["status"] == "unavailable"
    assert report["symbols"]["SOL"]["reason"]
    md = br.render_markdown(report)
    assert "## SOL" in md and "unavailable" in md.split("## SOL")[1]


def test_stale_data_gets_banner(report_cfg):
    report = br.build_report(report_cfg, AS_OF + pd.Timedelta(minutes=45))
    assert report["stale"] is True and set(report["stale_symbols"]) == {"BTC", "ETH"}
    first_line = br.render_markdown(report).splitlines()[0]
    assert "STALE" in first_line


def test_report_is_causal(report_cfg, tmp_path):
    longer = build_synthetic_lake(tmp_path / "longer", end="2026-12-04T12:00Z")
    a = br.build_report(report_cfg, AS_OF)
    b = br.build_report({**report_cfg, "lake_root": str(longer)}, AS_OF)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_no_trade_instructions_in_render(report_cfg):
    report_cfg["fade"] = {**report_cfg["fade"], "z_threshold": 0.0}  # force candidates
    md = br.render_markdown(br.build_report(report_cfg, AS_OF))
    lower = md.lower()
    assert "hypothesis — not validated" in lower
    assert "baseline — under test" in lower
    for phrase in ("buy now", "sell now", "go long", "go short", "enter now", "you should"):
        assert phrase not in lower
    assert "read-only decision support" in lower


def test_write_outputs_and_ledger_idempotent(report_cfg):
    report_cfg["fade"] = {**report_cfg["fade"], "z_threshold": 0.0}  # force candidates
    report = br.build_report(report_cfg, AS_OF)
    n_candidates = sum(len(s["watchlist"]["candidates"]) for s in report["symbols"].values() if s["status"] == "ok")
    assert n_candidates >= 1
    paths = br.write_outputs(report_cfg, report)
    out_dir = Path(report_cfg["reports_root"]) / "2026-12-03"
    assert Path(paths["json"]) == out_dir / "report.json" and Path(paths["markdown"]) == out_dir / "report.md"
    assert json.loads(Path(paths["json"]).read_text())["report_date"] == "2026-12-03"
    ledger_path = Path(report_cfg["reports_root"]) / "signals_ledger.csv"
    assert len(lg.read_ledger(ledger_path)) == n_candidates
    assert paths["ledger_appended"] == n_candidates
    first = ledger_path.read_bytes()
    again = br.write_outputs(report_cfg, br.build_report(report_cfg, AS_OF))  # re-run the same day
    assert again["ledger_appended"] == 0 and ledger_path.read_bytes() == first
    # The next day's report scores yesterday's candidates.
    later = br.build_report(report_cfg, AS_OF + pd.Timedelta(minutes=0))
    assert set(later["ledger"]["tally"]) <= {"fade-v0"}
    assert len(later["ledger"]["recent"]) == n_candidates


def test_golden_render(report_cfg):
    md = br.render_markdown(br.build_report(report_cfg, AS_OF))
    if os.environ.get("UPDATE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(md, encoding="utf-8")
    assert GOLDEN.exists(), "run once with UPDATE_GOLDEN=1 to create the golden file"
    assert md == GOLDEN.read_text(encoding="utf-8")
