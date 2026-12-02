"""Predictive evaluator v1. Training workers receive features but evaluation labels stay here."""
from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
import subprocess
import uuid

import numpy as np
import pandas as pd

from grader.data import LakeLoader
from grader.tiers import build_walk_forward_blocks, load_tiers

from .compute import ExecutionBackend, validate_result
from .forecast_workload import MODEL, VAR_FLOOR, ForecastJob, digest, worker_sha256
from .journal import write_json


VERSION = "predictive-rv-v1"
INTERVAL_MS = 300_000
LOOKBACKS = (6, 24, 48)
HORIZON = 24


def source_commit() -> str:
    root = Path(__file__).resolve().parents[1]
    git = ["git", "-C", str(root)]
    if subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"], text=True):
        raise ValueError("Commit tracked edits before running a reproducible forecast")
    return subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()


def observations(lake: Path | None):
    if lake is None:
        steps = np.arange(1_440)
        returns = (0.001 + 0.0007 * np.cos(steps / 48)) * np.sin(steps / 2.7)
        frame = pd.DataFrame({
            "available_at_ms": 1_748_995_200_000 + INTERVAL_MS * steps,
            "close": 1_900 * np.exp(np.cumsum(returns)),
        })
        identity = {"kind": "synthetic", "recipe": "sinusoidal-volatility-v1", "rows": len(frame)}
    else:
        dev = load_tiers()["dev"]
        stop = dev.end_ms
        start = max(dev.start_ms, stop - 14 * 24 * 60 * 60 * 1_000)
        candles = LakeLoader(lake).load(
            "ETH", "candles_5m", "5m",
            pd.Timestamp(start, unit="ms", tz="UTC"), pd.Timestamp(stop, unit="ms", tz="UTC"),
        )
        frame = candles.frame[["available_at_ms", "close"]]
        identity = {"kind": "public-dev", "source": candles.provenance}
    return frame, identity


def features_and_targets(frame: pd.DataFrame) -> pd.DataFrame:
    """Features include returns through each completed decision bar. Targets start at the next bar."""
    clock = pd.to_datetime(frame["available_at_ms"], unit="ms", utc=True)
    if not clock.diff().iloc[1:].eq(pd.Timedelta(milliseconds=INTERVAL_MS)).all():
        raise ValueError("Forecast observations require a complete 5-minute clock")
    close = frame["close"].astype(float)
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Forecast observations require finite, positive closes")
    variance = np.log(close).diff().pow(2)
    features = {str(lag): np.log(variance.rolling(lag).sum().clip(lower=VAR_FLOOR)) for lag in LOOKBACKS}
    values = pd.DataFrame(features)
    values["actual"] = variance.rolling(HORIZON).sum().shift(-HORIZON)
    values["available_at_ms"] = frame["available_at_ms"]
    ny = clock.dt.tz_convert("America/New_York")
    minutes = ny.dt.hour * 60 + ny.dt.minute
    values["session"] = np.searchsorted([570, 960], minutes, side="right")
    return values.dropna().reset_index(drop=True)


def qlike(actual, predicted) -> float:
    return float(np.mean(np.log(predicted) + actual / predicted))


def evaluate(
    backend: ExecutionBackend, *, lake: Path | None, output: Path, seed: int, smoke: bool,
    allow_modal_dev: bool = False,
) -> Path:
    commit = source_commit()
    output = output.resolve()
    if output.is_relative_to("/srv/ethpredict-grader"):
        raise ValueError("Forecast output requires a directory outside the private grader root")
    directory = output / uuid.uuid4().hex
    directory.mkdir(mode=0o700, parents=True)
    attempt = {
        "version": VERSION, "source_commit": commit, "worker_sha256": worker_sha256(),
        "backend": backend.name, "model": MODEL, "seed": seed, "smoke": smoke,
        "horizon_bars": HORIZON, "lookback_bars": LOOKBACKS, "session_timezone": "America/New_York",
    }
    write_json(directory / "attempt.json", attempt)
    try:
        if lake is not None:
            lake = lake.resolve(strict=True)
            if lake.is_relative_to("/srv/ethpredict-grader"):
                raise ValueError("Use a public development lake outside the private grader root")
            if backend.name == "modal" and not allow_modal_dev:
                raise ValueError("Pass --allow-modal-dev to submit features from the verified public development lake")
        backend.preflight()
        frame, identity = observations(lake)
        data_hash = digest({"available_at_ms": frame["available_at_ms"].tolist(), "close": frame["close"].tolist()})
        values = features_and_targets(frame)
        clock = pd.DatetimeIndex(pd.to_datetime(values["available_at_ms"], unit="ms", utc=True))
        blocks = build_walk_forward_blocks(clock, resolution="5m", max_horizon_bars=HORIZON,
                                           lookback_bars=max(LOOKBACKS))
        metrics = []
        for block in blocks[:1] if smoke else blocks:
            train, test = values.iloc[block.train], values.iloc[block.evaluation]
            columns = [str(lag) for lag in LOOKBACKS]
            job = ForecastJob(commit, attempt["worker_sha256"], data_hash, identity["kind"], seed,
                              train[columns].to_numpy().tolist(), train["actual"].tolist(),
                              test[columns].to_numpy().tolist())
            result = backend.run(job)
            validate_result(job, result)
            means = train.groupby("session")["actual"].mean()
            baseline = test["session"].map(means).fillna(train["actual"].mean()).clip(lower=VAR_FLOOR)
            actual = test["actual"].to_numpy()
            predictions = np.asarray(result.predictions)
            model_loss, baseline_loss = qlike(actual, predictions), qlike(actual, baseline.to_numpy())
            if not all(math.isfinite(value) for value in (model_loss, baseline_loss)):
                raise ValueError("Forecast evaluation produced non-finite metrics")
            metrics.append({
                "block": block.block, "train_rows": len(train), "evaluation_rows": len(test),
                "qlike": model_loss, "baseline_qlike": baseline_loss,
                "qlike_improvement": baseline_loss - model_loss, "split": block.audit,
                "provenance": {key: value for key, value in asdict(result).items() if key != "predictions"},
            })
            write_json(directory / f"predictions-{block.block}.json", {
                "available_at_ms": test["available_at_ms"].tolist(), "forecast": result.predictions,
                "actual": actual.tolist(), "baseline": baseline.tolist(),
            })
        write_json(directory / "result.json", {
            **attempt, "status": "complete", "data_sha256": data_hash, "data": identity, "blocks": metrics,
        })
    except BaseException as exc:
        write_json(directory / "failure.json", {"status": "failed", "error": type(exc).__name__, "message": str(exc)})
        raise
    return directory / "result.json"
