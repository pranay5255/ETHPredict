"""Append-only forward-signal ledger and 5m-bar scorer.

The ledger is the clean forward test of the watch-list rule: rows are only ever
appended, never rewritten, and re-running the same report day is a no-op.
"""

from __future__ import annotations

import csv
import fcntl
import hashlib
import math
from pathlib import Path

import pandas as pd
from scipy import stats

LEDGER_COLUMNS = [
    "candidate_id", "report_date", "generated_at_utc", "rule_version", "symbol", "side",
    "entry", "stop", "target", "r_multiple", "valid_until_utc", "entry_level",
    "target_level", "data_hash",
]
FLOAT_COLUMNS = ("entry", "stop", "target", "r_multiple")
STR_COLUMNS = tuple(column for column in LEDGER_COLUMNS if column not in FLOAT_COLUMNS)
BAR_INTERVAL = pd.Timedelta(minutes=5)
WILSON_Z = 1.959964


def candidate_id(report_date, rule_version, symbol, side) -> str:
    """Stable 16-hex id for one (day, rule, symbol, side) candidate."""
    key = f"{report_date}|{rule_version}|{symbol}|{side}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _empty_ledger() -> pd.DataFrame:
    data = {column: pd.Series(dtype="float64" if column in FLOAT_COLUMNS else "object")
            for column in LEDGER_COLUMNS}
    return pd.DataFrame(data)


def _utc(value) -> pd.Timestamp:
    """Awaitable timestamp in UTC, localizing naive input as UTC."""
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        return stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC")


def _iso(value) -> str:
    return _utc(value).isoformat()


def read_ledger(path) -> pd.DataFrame:
    """Read the ledger with fixed columns and dtypes (empty if missing)."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return _empty_ledger()
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame = frame.reindex(columns=LEDGER_COLUMNS)
    for column in FLOAT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    for column in STR_COLUMNS:
        frame[column] = frame[column].astype(str)
    return frame


def append_candidates(path, report_date, generated_at, symbol, candidates, data_hash) -> int:
    """Append unseen candidates to the ledger; return how many rows were added."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    generated_iso = _iso(generated_at)
    lock_path = Path(f"{path}.lock")
    with lock_path.open("a", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            known = set(read_ledger(path)["candidate_id"]) if path.exists() else set()
            rows: list[list[str]] = []
            for candidate in candidates:
                rule_version = str(candidate["rule_version"])
                side = str(candidate["side"])
                cid = candidate_id(report_date, rule_version, symbol, side)
                if cid in known:
                    continue
                known.add(cid)
                rows.append([
                    cid, str(report_date), generated_iso, rule_version, str(symbol), side,
                    repr(float(candidate["entry"])), repr(float(candidate["stop"])),
                    repr(float(candidate["target"])), repr(float(candidate["r_multiple"])),
                    str(candidate["valid_until_utc"]), str(candidate["entry_level"]),
                    str(candidate["target_level"]), str(data_hash),
                ])
            if not rows:
                return 0
            write_header = not path.exists() or path.stat().st_size == 0
            with path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                if write_header:
                    writer.writerow(LEDGER_COLUMNS)
                writer.writerows(rows)
            return len(rows)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _result(row, **overrides) -> dict:
    base = {
        "candidate_id": str(row["candidate_id"]),
        "symbol": str(row["symbol"]),
        "rule_version": str(row["rule_version"]),
        "report_date": str(row["report_date"]),
        "side": str(row["side"]),
        "status": "no-data",
        "resolved": False,
        "filled": False,
        "fill_time": None,
        "exit_time": None,
        "exit_price": None,
        "r": None,
    }
    base.update(overrides)
    return base


def score_candidate(row, bars_5m, as_of) -> dict:
    """Score one ledger row against completed 5m bars, without look-ahead."""
    if bars_5m is None or not len(bars_5m):
        return _result(row)

    side = str(row["side"]).lower()
    if side not in {"long", "short"}:
        raise ValueError(f"unknown side: {side!r}")
    entry = float(row["entry"])
    stop = float(row["stop"])
    target = float(row["target"])
    generated = _utc(row["generated_at_utc"])
    valid_until = _utc(row["valid_until_utc"])
    as_of = _utc(as_of)

    frame = bars_5m.sort_index()
    index = pd.DatetimeIndex(frame.index)
    index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    closes_at = index + BAR_INTERVAL
    mask = (index >= generated) & (closes_at <= valid_until) & (closes_at <= as_of)
    window = index[mask]
    highs = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype="float64")[mask]
    lows = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype="float64")[mask]
    closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype="float64")[mask]

    is_short = side == "short"
    fill_pos = None
    for position in range(len(window)):
        filled_here = highs[position] >= entry if is_short else lows[position] <= entry
        if filled_here:
            fill_pos = position
            break

    if fill_pos is None:
        resolved = as_of >= valid_until
        return _result(row, status="unfilled" if resolved else "pending", resolved=bool(resolved))

    fill_time = window[fill_pos].isoformat()
    stop_in_fill = highs[fill_pos] >= stop if is_short else lows[fill_pos] <= stop
    if stop_in_fill:
        return _result(row, status="stop", resolved=True, filled=True, fill_time=fill_time,
                       exit_time=fill_time, exit_price=stop, r=-1.0)

    exit_pos = None
    exit_status = None
    for position in range(fill_pos + 1, len(window)):
        hits_stop = highs[position] >= stop if is_short else lows[position] <= stop
        hits_target = lows[position] <= target if is_short else highs[position] >= target
        if hits_stop:
            exit_pos, exit_status = position, "stop"
            break
        if hits_target:
            exit_pos, exit_status = position, "target"
            break

    if exit_status is not None:
        exit_time = window[exit_pos].isoformat()
        exit_price = stop if exit_status == "stop" else target
        r = -1.0 if exit_status == "stop" else abs(target - entry) / abs(stop - entry)
        return _result(row, status=exit_status, resolved=True, filled=True, fill_time=fill_time,
                       exit_time=exit_time, exit_price=float(exit_price), r=float(r))

    if as_of < valid_until:
        return _result(row, status="open", resolved=False, filled=True, fill_time=fill_time)

    exit_price = float(closes[-1])
    exit_time = window[-1].isoformat()
    if is_short:
        r = (entry - exit_price) / (stop - entry)
    else:
        r = (exit_price - entry) / (entry - stop)
    return _result(row, status="timeout", resolved=True, filled=True, fill_time=fill_time,
                   exit_time=exit_time, exit_price=exit_price, r=float(r))


def _wilson(wins: int, total: int) -> list[float] | None:
    """Wilson score interval for a binomial proportion."""
    if total == 0:
        return None
    z = WILSON_Z
    proportion = wins / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    margin = z * math.sqrt(proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)) / denominator
    return [float(max(0.0, center - margin)), float(min(1.0, center + margin))]


def tally(scored) -> dict[str, dict]:
    """Aggregate scored candidates per rule version."""
    groups: dict[str, list[dict]] = {}
    for item in scored:
        groups.setdefault(str(item["rule_version"]), []).append(item)

    out: dict[str, dict] = {}
    for rule_version, items in groups.items():
        resolved_items = [item for item in items if item["resolved"]]
        filled_items = [item for item in resolved_items if item["filled"]]
        r_values = [float(item["r"]) for item in filled_items if item["r"] is not None]
        resolved = len(resolved_items)
        filled = len(filled_items)
        wins = sum(1 for value in r_values if value > 0)
        avg_r = float(sum(r_values) / len(r_values)) if r_values else None

        ci = None
        if len(r_values) >= 2:
            mean = sum(r_values) / len(r_values)
            variance = sum((value - mean) ** 2 for value in r_values) / (len(r_values) - 1)
            std = math.sqrt(variance)
            half = float(stats.t.ppf(0.975, len(r_values) - 1)) * std / math.sqrt(len(r_values))
            ci = [float(mean - half), float(mean + half)]

        out[rule_version] = {
            "resolved": resolved,
            "open": len(items) - resolved,
            "filled": filled,
            "fill_rate": float(filled / resolved) if resolved else None,
            "wins": wins,
            "win_rate": float(wins / filled) if filled else None,
            "avg_r": avg_r,
            "avg_r_ci95": ci,
            "win_rate_ci95": _wilson(wins, filled),
        }
    return out


def score_ledger(path, bars_by_symbol: dict[str, pd.DataFrame], as_of) -> dict:
    """Score every ledger row against its symbol's bars and tally the results."""
    frame = read_ledger(path)
    scored = []
    for row in frame.to_dict("records"):
        bars = bars_by_symbol.get(str(row["symbol"]))
        scored.append(score_candidate(row, bars, as_of))
    return {"scored": scored, "tally": tally(scored)}