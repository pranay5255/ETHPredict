"""Bounded, path-free forecasting payload shared by local and Modal workers."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import re


MODEL = "eth-5m-rv-mlp-v1"
FEATURE_COUNT = 3
MAX_ROWS = 8_064
MAX_BYTES = 2_000_000
VAR_FLOOR = 1e-12


def encode(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value) -> str:
    return sha256(encode(value)).hexdigest()


def worker_sha256() -> str:
    return sha256(Path(__file__).read_bytes()).hexdigest()


@dataclass(frozen=True)
class ForecastJob:
    source_commit: str
    worker_sha256: str
    data_sha256: str
    input_kind: str
    seed: int
    train_x: list[list[float]]
    train_y: list[float]
    predict_x: list[list[float]]

    def to_bytes(self) -> bytes:
        return encode(asdict(self))

    @classmethod
    def from_bytes(cls, payload: bytes) -> ForecastJob:
        if len(payload) > MAX_BYTES:
            raise ValueError("Forecast job exceeds the input byte budget")
        job = cls(**json.loads(payload))
        job.validate()
        return job

    def validate(self) -> None:
        for value, width in [(self.source_commit, 40), (self.worker_sha256, 64), (self.data_sha256, 64)]:
            if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]+", value) or len(value) != width:
                raise ValueError("Forecast job needs full source and data hashes")
        if self.input_kind not in ("synthetic", "public-dev"):
            raise ValueError("Forecast job requires synthetic or public dev inputs")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Forecast seed must be an unsigned 32-bit integer")
        if not 16 <= len(self.train_x) == len(self.train_y) <= MAX_ROWS or not 1 <= len(self.predict_x) <= MAX_ROWS:
            raise ValueError("Forecast job exceeds the row budget or has mismatched training data")
        for row in [*self.train_x, *self.predict_x]:
            if len(row) != FEATURE_COUNT or any(type(v) not in (float, int) or not math.isfinite(v) or abs(v) > 50 for v in row):
                raise ValueError("Invalid forecast features")
        if any(type(y) not in (float, int) or not 0 <= y <= 100 for y in self.train_y):
            raise ValueError("Invalid realized variance")


@dataclass(frozen=True)
class ForecastResult:
    predictions: list[float]
    input_sha256: str
    worker_sha256: str
    python_version: str
    torch_version: str
    cuda_version: str | None
    device: str
    accelerator: str | None


def fit_predict(job: ForecastJob, device: str) -> ForecastResult:
    """Fit a fixed small MLP on training rows and return forecasts in input order."""
    import torch
    from torch import nn

    job.validate()
    code_hash = worker_sha256()
    if code_hash != job.worker_sha256:
        raise ValueError("Forecast worker source differs from the submitted revision")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(job.seed)
        model = nn.Sequential(nn.Linear(FEATURE_COUNT, 32), nn.Tanh(), nn.Linear(32, 1)).to(device)
        x = torch.tensor(job.train_x, dtype=torch.float32, device=device)
        target = torch.tensor(job.train_y, dtype=torch.float32, device=device).clamp_min(VAR_FLOOR).log()
        mean = x.mean(dim=0)
        scale = x.std(dim=0).clamp_min(1e-4)
        x = (x - mean) / scale
        intercept = target.mean()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(40):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x).squeeze(1), target - intercept)
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            evaluation = torch.tensor(job.predict_x, dtype=torch.float32, device=device)
            forecasts = (model((evaluation - mean) / scale).squeeze(1) + intercept).clamp(
                math.log(VAR_FLOOR), math.log(100)
            ).exp().cpu().tolist()
    return ForecastResult(
        forecasts, sha256(job.to_bytes()).hexdigest(), code_hash, platform.python_version(),
        str(torch.__version__), torch.version.cuda, device,
        torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
    )
