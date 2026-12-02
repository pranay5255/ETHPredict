"""Modal CLI and SDK entry points for the bounded development forecast worker."""
from dataclasses import asdict
from pathlib import Path

import modal

from .compute import BackendUnavailable, ModalGPU


ROOT = Path(__file__).resolve().parents[1]
image = (
    modal.Image.debian_slim(python_version="3.13.2")
    .uv_sync(str(ROOT), extra_options="--only-group cuda", uv_version="0.6.5")
    .env({"PYTHONPATH": "/opt/ethpredict"})
    .add_local_file(ROOT / "autoresearch/forecast_workload.py", "/opt/ethpredict/forecast_workload.py", copy=True)
)
app = modal.App("ethpredict-dev-forecast", include_source=False)


@app.function(
    image=image, gpu="T4", cpu=2, memory=4096, timeout=180, max_containers=1,
    serialized=True, block_network=True, restrict_modal_access=True,
)
def run_gpu(payload: bytes) -> bytes:
    from forecast_workload import ForecastJob, encode, fit_predict

    return encode(asdict(fit_predict(ForecastJob.from_bytes(payload), "cuda:0")))


def check_client() -> None:
    try:
        modal.Client.from_env()
    except modal.exception.Error as exc:
        raise BackendUnavailable(f"Modal authentication or connection failed: {exc}") from exc


def submit(payload: bytes) -> bytes:
    with modal.enable_output(), app.run():
        return run_gpu.remote(payload)


@app.local_entrypoint()
def main(output: str, lake: str = "", allow_modal_dev: bool = False, seed: int = 17, smoke: bool = True):
    from .predictive import evaluate

    result = evaluate(ModalGPU(run_gpu.remote), lake=Path(lake) if lake else None,
                      output=Path(output), seed=seed, smoke=smoke, allow_modal_dev=allow_modal_dev)
    print(result)
