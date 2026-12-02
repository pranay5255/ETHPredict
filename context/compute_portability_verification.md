# Compute portability verification

The workload implementation tested here is
`aa5303d2b767133827f8e625797dc79e2a678079` on the branch based on draft PR #64.
`grader-v1` resolves to `58228cbad987ea59f1d172b461fba823a8de0e64`.
`git diff --exit-code grader-v1 -- grader src strategy` passed.

## CPU profile on the workstation

Run from the portability worktree with `PUBLIC_DEV_LAKE` pointing at the
verified public 5-minute and 1-hour lake.

```bash
export UV_PROJECT_ENVIRONMENT=/tmp/ethpredict-portability-cpu-env
uv sync --locked --no-default-groups --group cpu
uv run --locked --no-default-groups --group cpu python -c 'import importlib.metadata as m, torch; assert torch.version.cuda is None; assert not any(d.metadata["Name"].lower().startswith("nvidia-") for d in m.distributions()); assert not any(d.metadata["Name"].lower() == "modal" for d in m.distributions()); print(torch.__version__)'
uv run --locked --no-default-groups --group cpu python -m autoresearch.portable preflight --grader
export OMP_NUM_THREADS=2
uv run --locked --no-default-groups --group cpu python -m autoresearch.portable forecast --lake "$PUBLIC_DEV_LAKE" --smoke --output /tmp/ethpredict-portability-cpu-results
uv run --locked --no-default-groups --group cpu python -m autoresearch.portable grade --lake "$PUBLIC_DEV_LAKE" --output /tmp/ethpredict-portability-grade-cpu-02
uv run --locked --no-default-groups --group cpu python -m autoresearch.portable forecast --output /tmp/ethpredict-portability-cpu-five-blocks
```

- PyTorch `2.11.0+cpu`, Landlock ABI 4, libseccomp and a successful strace
  worker audit. The environment had no NVIDIA packages or Modal client.
- The public 5-minute forecast fit 588 rows and scored 660. The report
  identifies the exact code, data, seed, worker SHA-256 and backend.
- A separate synthetic run without `--smoke` completed all five blocks.
- The frozen public ETH 1-hour flat control executed 225 worker calls on CPU.
  Every integrity check and artifact verification passed. The expected flat
  control outcome is economic/statistical rejection at score 0.
  Its grade report SHA-256 is
  `f2e78925df527567c9b422dd7ee140d5ede5e596f650a149a71bdf59fa1e8041`.

## RTX 4090 on the same workstation

```bash
export UV_PROJECT_ENVIRONMENT=/tmp/ethpredict-portability-cuda-env
uv sync --locked
uv run --locked python -m autoresearch.portable preflight --backend cuda --grader
uv run --locked python -m autoresearch.portable forecast --backend cuda --lake "$PUBLIC_DEV_LAKE" --smoke --output /tmp/ethpredict-portability-cuda-results
uv run --locked python -m autoresearch.portable grade --backend cuda --lake "$PUBLIC_DEV_LAKE" --output /tmp/ethpredict-portability-grade-cuda-01
uv run --locked pytest -q -m cuda tests/test_lighter_experiments.py
```

- PyTorch `2.11.0+cu128` saw the RTX 4090. Landlock ABI 4, libseccomp,
  strace audit and independent NVML accounting passed. The VRAM guard
  reserved 3,252,724,736 bytes to enforce the 22,000,000,000-byte cap.
- The CPU and CUDA public forecasts used identical inputs and had matching
  decision timestamps and labels across all 660 forecasts. Their largest
  absolute difference was approximately `8.73e-11`.
- The frozen public ETH 1-hour flat control also passed all integrity checks
  and artifact verification on CUDA. It completed 225 worker calls with
  complete traces and no audit violations. Peak VRAM was 469,762,048 bytes.
  Its grade report SHA-256 is
  `f8bd1da5f239a6801018403b1398a6c9832286ff6a4618532e948d5f237faaee`.
- The three workstation CUDA tests passed.

## Modal GPU from the workstation CPU profile

```bash
uv sync --locked --no-default-groups --group cpu --group modal
uv run --locked --no-default-groups --group cpu --group modal python -m autoresearch.portable preflight --backend modal --enable-modal
uv run --locked --no-default-groups --group cpu --group modal modal run -m autoresearch.modal_compute --output /tmp/ethpredict-portability-modal-results
```

- Modal ran one synthetic forecast block on a Tesla T4 with Python
  `3.13.2`, PyTorch `2.11.0+cu128` and CUDA 12.8. The remote worker used
  the same source hash as the local paths. The local evaluator scored 228
  forecasts and wrote the attempt and result with a validated input hash.
- The minimal worker image emitted a PyTorch warning about its optional NumPy
  integration. The training and JSON result completed successfully.
  [Modal run](https://modal.com/apps/pranay5255-80470/main/ap-cdk2JEJxdfeZH1qzQSxNMo)

## Tests and server acceptance

```bash
UV_PROJECT_ENVIRONMENT=/tmp/ethpredict-portability-cpu-env uv run --locked --no-default-groups --group cpu pytest -q tests/test_compute_portability.py tests/test_autoresearch_service.py tests/test_autoresearch_provision.py
UV_PROJECT_ENVIRONMENT=/tmp/ethpredict-portability-cpu-env uv run --locked --no-default-groups --group cpu pytest -q tests
```

17 tests passed, including backend selection and CPU device forwarding through
both broker subprocess command paths. The private deployment keeps its own
review and provisioning process.

The full CPU suite started on the preceding implementation revision
`9cf0844` and finished with 565 passed, 12 skipped and 21 warnings.
The focused run on `aa5303d` includes the UTC-bounds regression. The
public-data smoke runs also used that revision.

The CPU profile returned exit status 1 with the expected prerequisite message
for explicit CUDA, explicit Modal without the client, and Modal without the
workload opt-in.

The actual CPU-only server is pending setup. Its clean-checkout CPU install,
public-dev grade and Modal submission are pending target acceptance. The CPU
tests and Modal smoke above ran from the workstation.
