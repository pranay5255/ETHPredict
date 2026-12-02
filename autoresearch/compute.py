"""Resolve compute once, at the trusted CLI or broker boundary."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
import json
import math
from typing import Literal, Protocol

from .forecast_workload import ForecastJob, ForecastResult, MAX_BYTES, fit_predict


BackendName = Literal["auto", "cpu", "cuda", "modal"]
BACKENDS = ("auto", "cpu", "cuda", "modal")
LOCAL_BACKENDS = ("auto", "cpu", "cuda")


class BackendUnavailable(RuntimeError):
    pass


def cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


class ExecutionBackend(Protocol):
    name: str

    def preflight(self) -> dict: ...
    def run(self, job: ForecastJob) -> ForecastResult: ...


class _LocalTorch:
    name: str
    device: str

    def preflight(self) -> dict:
        import torch

        torch.empty(1, device=self.device)
        return {"backend": self.name, "torch": str(torch.__version__), "device": self.device}

    def run(self, job: ForecastJob) -> ForecastResult:
        return fit_predict(job, self.device)


class LocalCPU(_LocalTorch):
    name = "cpu"
    device = "cpu"


class LocalCUDA(_LocalTorch):
    name = "cuda"
    device = "cuda:0"

    def preflight(self) -> dict:
        import torch

        if not cuda_available():
            raise BackendUnavailable("Local CUDA is unavailable. Check the CUDA profile and NVIDIA driver.")
        details = super().preflight()
        torch.cuda.synchronize(self.device)
        return {**details, "accelerator": torch.cuda.get_device_name(self.device)}


class ModalGPU:
    name = "modal"

    def __init__(self, submit: Callable[[bytes], bytes] | None = None):
        self.submit = submit

    def preflight(self) -> dict:
        try:
            from .modal_compute import check_client
        except ModuleNotFoundError as exc:
            if exc.name != "modal":
                raise
            raise BackendUnavailable("Install the optional Modal dependency group with --group modal.") from exc
        check_client()
        return {"backend": self.name, "device": "remote cuda:0", "workspace_authenticated": True}

    def run(self, job: ForecastJob) -> ForecastResult:
        job.validate()
        payload = job.to_bytes()
        if len(payload) > MAX_BYTES:
            raise ValueError("Forecast job exceeds the input byte budget")
        submit = self.submit
        if submit is None:
            from .modal_compute import submit
        response = submit(payload)
        if not isinstance(response, bytes) or len(response) > MAX_BYTES:
            raise ValueError("Modal returned an invalid forecast payload")
        try:
            result = ForecastResult(**json.loads(response))
        except (TypeError, ValueError) as exc:
            raise ValueError("Modal returned an invalid forecast result") from exc
        if result.device != "cuda:0" or not result.accelerator or not result.cuda_version:
            raise ValueError("The Modal worker did not report an active CUDA device")
        return result


def resolve_backend(
    requested: BackendName, *, gpu_required: bool, modal_enabled: bool,
    modal_backend: ModalGPU | None = None,
) -> ExecutionBackend:
    if requested == "auto":
        if not gpu_required:
            return LocalCPU()
        if cuda_available():
            return LocalCUDA()
        requested = "modal" if modal_enabled else "cuda"
    if requested == "cpu":
        if gpu_required:
            raise BackendUnavailable("This job requires a GPU. Select local CUDA or configure Modal.")
        return LocalCPU()
    if requested == "cuda":
        return LocalCUDA()
    if requested == "modal":
        if not modal_enabled:
            raise BackendUnavailable("Enable Modal for this workload with --enable-modal.")
        return modal_backend if modal_backend is not None else ModalGPU()
    raise ValueError(f"Unknown backend: {requested}")


def local_grader_device(requested: str) -> Literal["cpu", "cuda"]:
    """Keep private grading on the current host, including for older broker configurations."""
    if requested == "cpu":
        return "cpu"
    if requested == "auto":
        return "cuda" if cuda_available() else "cpu"
    if requested == "cuda":
        if not cuda_available():
            raise BackendUnavailable("Frozen CUDA grading requires the CUDA profile and a visible NVIDIA device")
        return "cuda"
    raise ValueError("The frozen grader requires a local CPU or CUDA backend")


def validate_result(job: ForecastJob, result: ForecastResult) -> None:
    if result.input_sha256 != sha256(job.to_bytes()).hexdigest() or result.worker_sha256 != job.worker_sha256:
        raise ValueError("Forecast output does not match the submitted inputs and source")
    if (
        not isinstance(result.predictions, list)
        or len(result.predictions) != len(job.predict_x)
        or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in result.predictions)
    ):
        raise ValueError("Forecast output requires one finite positive prediction per decision")
