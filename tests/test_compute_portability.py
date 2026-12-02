import json
from dataclasses import asdict
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autoresearch import compute, predictive, service
from autoresearch.forecast_workload import ForecastJob, ForecastResult, encode, worker_sha256
from grader.data import utc_ms


@pytest.mark.parametrize("cuda", [False, True])
def test_backend_selection_honors_requirements_and_opt_in(monkeypatch, cuda):
    monkeypatch.setattr(compute, "cuda_available", lambda: cuda)
    assert compute.resolve_backend("auto", gpu_required=False, modal_enabled=True).name == "cpu"
    assert compute.resolve_backend("auto", gpu_required=True, modal_enabled=True).name == ("cuda" if cuda else "modal")
    assert compute.resolve_backend("cuda", gpu_required=False, modal_enabled=True).name == "cuda"
    assert compute.local_grader_device("auto") == ("cuda" if cuda else "cpu")
    with pytest.raises(compute.BackendUnavailable, match="requires a GPU"):
        compute.resolve_backend("cpu", gpu_required=True, modal_enabled=True)
    with pytest.raises(compute.BackendUnavailable, match="--enable-modal"):
        compute.resolve_backend("modal", gpu_required=True, modal_enabled=False)
    if not cuda:
        with pytest.raises(compute.BackendUnavailable, match="visible NVIDIA"):
            compute.local_grader_device("cuda")


def test_forecast_projects_only_causal_features_and_scores_locally(tmp_path, monkeypatch):
    monkeypatch.setattr(predictive, "source_commit", lambda: "a" * 40)
    frame, _ = predictive.observations(None)
    cutoff = len(frame) // 2
    original = predictive.features_and_targets(frame)
    revised = frame.copy()
    revised.loc[cutoff + 1:, "close"] *= 1.02
    changed = predictive.features_and_targets(revised)
    size = cutoff + 1 - max(predictive.LOOKBACKS)
    np.testing.assert_array_equal(original.iloc[:size, :3], changed.iloc[:size, :3])
    assert original.iloc[size - 1]["actual"] != changed.iloc[size - 1]["actual"]

    def remote(payload):
        data = json.loads(payload)
        assert set(data) == {"source_commit", "worker_sha256", "data_sha256", "input_kind",
                             "seed", "train_x", "train_y", "predict_x"}
        job = ForecastJob.from_bytes(payload)
        assert job.input_kind == "synthetic"
        result = ForecastResult([float(np.mean(job.train_y))] * len(job.predict_x), sha256(payload).hexdigest(),
                                worker_sha256(), "3.13.2", "2.11.0+cu128", "12.8", "cuda:0", "fixture gpu")
        return encode(asdict(result))

    backend = compute.ModalGPU(remote)
    monkeypatch.setattr(backend, "preflight", lambda: {})
    result_path = predictive.evaluate(backend, lake=None, output=tmp_path, seed=17, smoke=True)
    receipt = json.loads(result_path.read_text())
    predictions = json.loads((result_path.parent / "predictions-0.json").read_text())
    assert receipt["backend"] == "modal"
    assert receipt["blocks"][0]["provenance"]["accelerator"] == "fixture gpu"
    assert receipt["blocks"][0]["evaluation_rows"] == len(predictions["actual"])
    assert (result_path.parent / "attempt.json").exists()

    with pytest.raises(ValueError, match="--allow-modal-dev"):
        predictive.evaluate(backend, lake=tmp_path, output=tmp_path, seed=17, smoke=True)
    assert len(list(tmp_path.glob("*/failure.json"))) == 1


def test_public_forecast_uses_explicit_utc_bounds_inside_dev_tier(tmp_path, monkeypatch):
    frame = pd.DataFrame({"available_at_ms": [1], "close": [1.0]})
    dev = predictive.load_tiers()["dev"]

    def load(market, dataset, resolution, start, end):
        assert (market, dataset, resolution) == ("ETH", "candles_5m", "5m")
        assert dev.start_ms <= utc_ms(start) < utc_ms(end) == dev.end_ms
        return SimpleNamespace(frame=frame, provenance={"manifest_sha256": "a" * 64})

    monkeypatch.setattr(predictive, "LakeLoader", lambda root: SimpleNamespace(load=load))
    observed, identity = predictive.observations(tmp_path)
    assert observed.equals(frame)
    assert identity["kind"] == "public-dev"


@pytest.mark.parametrize("tier", ["dev", "shadow"])
def test_broker_forwards_cpu_to_the_frozen_cli(tmp_path, monkeypatch, tier):
    controller = object.__new__(service.Controller)
    controller.closed = False
    controller.device = compute.local_grader_device("cpu")
    controller.root = tmp_path
    controller.config = {"grader_root": str(tmp_path), "dev_lake": "/dev-lake",
                         "private_lake": "/shadow-lake", "model_paths": {}}
    controller.journal = SimpleNamespace(path=tmp_path / "ledger.jsonl")
    controller.hidden_journal = SimpleNamespace(path=tmp_path / "shadow-ledger.jsonl")
    trial_id = "a" * 32
    controller._path(trial_id).mkdir(parents=True)

    def popen(command, **kwargs):
        assert command[command.index("--device") + 1] == "cpu"
        assert command[command.index("--tier") + 1] == tier
        return SimpleNamespace(wait=lambda timeout: 0, poll=lambda: 0, returncode=0)

    monkeypatch.setattr(service.subprocess, "Popen", popen)
    monkeypatch.setattr(service, "read_report", lambda _: {
        "mode": "production", "tier": tier, "trial_id": trial_id, "artifacts": {"manifest": None},
    })
    assert controller._grade(trial_id, tier, tmp_path / "candidate")["tier"] == tier
