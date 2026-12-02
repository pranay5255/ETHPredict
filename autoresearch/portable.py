"""Common CPU, workstation CUDA and Modal CLI for development workloads."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .compute import BACKENDS, LOCAL_BACKENDS, BackendUnavailable, local_grader_device, resolve_backend


ROOT = Path(__file__).resolve().parents[1]


def require_frozen_grader() -> None:
    from grader.checks import verify_frozen_grader

    if not verify_frozen_grader(ROOT).passed:
        raise BackendUnavailable("Fetch the grader-v1 tag and use the matching frozen grader files")


def grader_preflight(device: str) -> dict:
    from grader.baselines import materialize
    from grader.runner import StrategyRunner
    from grader.sandbox import landlock_abi

    require_frozen_grader()
    if sys.platform != "linux":
        raise BackendUnavailable("Frozen grading requires Linux")
    try:
        abi = landlock_abi()
        ctypes.CDLL("libseccomp.so.2")
    except (OSError, RuntimeError) as exc:
        raise BackendUnavailable(f"Frozen grading needs Landlock and libseccomp.so.2: {exc}") from exc
    if abi < 3:
        raise BackendUnavailable(f"Frozen grading needs Landlock ABI >= 3, found {abi}")
    if shutil.which("strace", path="/usr/bin:/bin") is None:
        raise BackendUnavailable("Install strace on the grader host")
    if device == "cuda":
        from grader.resources import GpuMonitor

        for node in ("/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm"):
            if not os.access(node, os.R_OK | os.W_OK):
                raise BackendUnavailable(f"Frozen CUDA grading needs read/write access to {node}")
        monitor = GpuMonitor()
        try:
            monitor.processes()
        finally:
            monitor.close()

    with tempfile.TemporaryDirectory(prefix="ethpredict-check-") as scratch:
        path = Path(scratch)
        candidate = materialize("flat", path / "source", markets=["ETH"], resolution="1h")
        with StrategyRunner(candidate, path / "worker", seed=17, device=device) as runner:
            runner.declare()
            call = runner.calls[-1]
            if not call.audit.passed:
                raise BackendUnavailable("Frozen grader strace audit failed")
            if device == "cuda" and (runner.gpu_reservation is None or call.peak_vram_bytes <= 0):
                raise BackendUnavailable("Frozen grader could not independently account for CUDA memory")
            return {
                "landlock_abi": abi, "seccomp": "libseccomp.so.2", "strace_audit": "passed",
                "peak_vram_bytes": call.peak_vram_bytes, "vram_reservation": runner.gpu_reservation,
            }


def run_public_grade(args, device: str) -> Path:
    from grader.artifacts import verify_artifacts
    from grader.report import read_report

    require_frozen_grader()
    lake = args.lake.resolve(strict=True)
    output = args.output.resolve()
    if any(path.is_relative_to("/srv/ethpredict-grader") for path in (lake, output)):
        raise ValueError("Public grading requires paths outside the private grader root")
    mode = "baseline" if args.strategy is None else "grade"
    grade_output = output / "grade" if mode == "baseline" else output
    if output.exists():
        raise ValueError("Choose a new output directory for the public grade")
    command = [sys.executable, "-m", "grader.cli", mode, "--tier", "dev",
               "--lake", str(lake), "--output", str(output), "--device", device]
    if mode == "baseline":
        command += ["--name", "flat"]
    else:
        strategy = args.strategy.resolve(strict=True)
        if strategy.is_relative_to("/srv/ethpredict-grader"):
            raise ValueError("Public grading requires a candidate outside the private grader root")
        command += ["--strategy", str(strategy),
                    "--ledger", str(output.parent / f"{output.name}.ledger.jsonl"),
                    "--baseline-cache", str(output.parent / f"{output.name}.baseline-cache")]
        if args.baseline_bank is not None:
            bank = args.baseline_bank.resolve(strict=True)
            if bank.is_relative_to("/srv/ethpredict-grader"):
                raise ValueError("Public grading requires a baseline bank outside the private grader root")
            command += ["--baseline-bank", str(bank)]
        for model_path in args.model_path:
            command += ["--model-path", model_path]
    subprocess.run(command, check=True, cwd=ROOT)
    report_path = grade_output / "grade_report.json"
    report = read_report(report_path)
    if report["resources"]["device"] != device or not report["integrity"] or not all(
        check["passed"] for check in report["integrity"]
    ):
        failures = ", ".join(check["name"] for check in report["integrity"] if not check["passed"])
        raise BackendUnavailable(f"Frozen grader integrity failed ({failures}). Inspect {report_path}")
    verify_artifacts(grade_output, report["artifacts"]["manifest"])
    return report_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--backend", choices=BACKENDS, default="auto")
    common.add_argument("--require-gpu", action="store_true")
    common.add_argument("--enable-modal", action="store_true")

    preflight = commands.add_parser("preflight", parents=[common], help="Verify the selected runtime")
    preflight.add_argument("--grader", action="store_true", help="Run an actual frozen-worker confinement probe")

    forecast = commands.add_parser("forecast", parents=[common], help="Run the versioned realized-variance evaluator")
    forecast.add_argument("--lake", type=Path, help="Verified public dev lake. Defaults to synthetic input.")
    forecast.add_argument("--allow-modal-dev", action="store_true")
    forecast.add_argument("--output", type=Path, required=True)
    forecast.add_argument("--seed", type=int, default=17)
    forecast.add_argument("--smoke", action="store_true", help="Run one predeclared walk-forward block")

    grade = commands.add_parser("grade", help="Run the frozen grader on the public dev tier")
    grade.add_argument("--backend", choices=LOCAL_BACKENDS, default="auto")
    grade.add_argument("--lake", type=Path, required=True)
    grade.add_argument("--output", type=Path, required=True)
    grade.add_argument("--strategy", type=Path, help="Candidate checkout. Defaults to the frozen flat baseline.")
    grade.add_argument("--baseline-bank", type=Path)
    grade.add_argument("--model-path", action="append", default=[])

    args = parser.parse_args(argv)
    try:
        if args.command == "grade":
            if args.strategy is None and (args.baseline_bank is not None or args.model_path):
                raise ValueError("--baseline-bank and --model-path require --strategy")
            print(run_public_grade(args, local_grader_device("cpu" if args.backend == "auto" else args.backend)))
            return 0
        backend = resolve_backend(args.backend, gpu_required=args.require_gpu, modal_enabled=args.enable_modal)
        if args.command == "preflight":
            if args.grader and backend.name not in ("cpu", "cuda"):
                raise ValueError("Frozen-grader preflight requires a local backend")
            details = backend.preflight()
            if args.grader:
                details.update(grader_preflight(backend.name))
            print(json.dumps(details, sort_keys=True))
        else:
            from .predictive import evaluate

            print(evaluate(backend, lake=args.lake, output=args.output, seed=args.seed, smoke=args.smoke,
                           allow_modal_dev=args.allow_modal_dev))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"ethpredict: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
