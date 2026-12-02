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

The workstation CPU checks above established the dependency and confinement
behavior before SSH access to the actual CPU-only server was available.

## Transfer the verified revision to the CPU server

The local `artifacts/compute-portability.bundle` is a Git bundle for
`944ea9797f59fceea9ffb98554db22908c720306`. Its SHA-256 is
`d3a2d84afaa0b64b53525a7e53491a09c1c1719c9ac869da186c7e898b9dbd4d`.
It contains the three portability commits above the published PR #64 base
`05fcd22f2b5d34ec4201aba79e9f6cd4ff5d940f`. Use the separately provisioned,
verified public development lake and an authorized Modal profile on the server.

After transferring the bundle, fetch it into a clone of the PR #64 base:

```bash
git clone --single-branch --branch autoresearch/p4-loop https://github.com/pranay5255/ETHPredict.git
cd ETHPredict
git bundle verify /path/to/compute-portability.bundle
git fetch /path/to/compute-portability.bundle refs/heads/codex/compute-portability:refs/heads/codex/compute-portability
git switch --detach 944ea9797f59fceea9ffb98554db22908c720306
git diff --exit-code grader-v1 -- grader src strategy
```

The workstation validation used a new clone of the same base and the same
bundle fetch. The [CPU server and Modal commands](../README.md#run-on-cpu-the-rtx-4090-or-modal)
also run from this checkout.

## Checks from a clean bundle checkout

The clone had a clean detached HEAD at the bundled revision. These commands
ran on the workstation with the verified `PUBLIC_DEV_LAKE`.

```bash
export UV_PROJECT_ENVIRONMENT=/tmp/ethpredict-portability-clean-cpu-env
uv sync --locked --no-default-groups --group cpu --quiet
uv run --locked --no-default-groups --group cpu python -m autoresearch.portable preflight --grader
uv run --locked --no-default-groups --group cpu pytest -q tests
export OMP_NUM_THREADS=2
uv run --locked --no-default-groups --group cpu python -m autoresearch.portable forecast --lake "$PUBLIC_DEV_LAKE" --smoke --output /tmp/ethpredict-portability-clean-cpu-forecast
uv run --locked --no-default-groups --group cpu python -m autoresearch.portable grade --lake "$PUBLIC_DEV_LAKE" --output /tmp/ethpredict-portability-clean-cpu-grade
```

```bash
export UV_PROJECT_ENVIRONMENT=/tmp/ethpredict-portability-cuda-env
uv run --locked python -m autoresearch.portable preflight --backend cuda --grader
uv run --locked python -m autoresearch.portable forecast --backend cuda --lake "$PUBLIC_DEV_LAKE" --smoke --output /tmp/ethpredict-portability-clean-cuda-forecast
```

- The clean CPU install had PyTorch `2.11.0+cpu`, no CUDA runtime or NVIDIA
  packages, and no Modal client. Landlock ABI 4, libseccomp, and the worker
  trace passed.
- The full CPU test suite completed with **566 passed, 12 skipped, and 21
  warnings** in 454.65 seconds.
- Both forecasts scored 660 rows from the same revision, with the same data
  and input hashes. The 4090 preflight passed the worker audit and verified a
  22,000,000,000-byte VRAM cap.
- The CPU grade confirmed 225 complete, violation-free worker traces and
  passed every integrity check. Its grade report SHA-256 is
  `4eabba6332f4d184fa63a2e6e5f19b8186252f15894b162e7f6afbafbef47998`.
- In the workstation's separate CPU-and-Modal environment,
  `uv run --locked --no-default-groups --group cpu --group modal python -m autoresearch.portable preflight --require-gpu --enable-modal`
  selected Modal automatically and authenticated to the workspace.

## CPU server acceptance at the bundled revision

The target is an Ubuntu 22.04 x86-64 KVM guest reached over SSH. A fresh
GitHub clone of the P4 base restored the bundle at
`944ea9797f59fceea9ffb98554db22908c720306`. The worktree was clean and
`grader-v1` resolved to the same frozen commit. The test directory was
`/root/ethpredict-portability.LGBNDa`.

For the public grade and forecast, the test directory received 33 verified
ETH development partitions covering 5-minute and 1-hour candles and hourly
funding. Every transferred partition matched its source manifest hash and
contained timestamps within the declared development tier. The transport
archive SHA-256 was
`7fa2e678e6ffd141b937775474fa677dcc01950b74ac54af9ce7f8a4f85aaf60`.

```bash
base=/root/ethpredict-portability.LGBNDa
cd "$base/source"
export UV_PYTHON_INSTALL_DIR="$base/python" UV_CACHE_DIR="$base/cache" OMP_NUM_THREADS=2
export UV_PROJECT_ENVIRONMENT="$base/venv-cpu"
"$base/uv" sync --locked --no-default-groups --group cpu --python 3.13.2 --quiet
"$base/uv" run --locked --no-default-groups --group cpu python -m autoresearch.portable forecast --smoke --output "$base/cpu-forecast"
"$base/uv" run --locked --no-default-groups --group cpu python -m autoresearch.portable forecast --lake "$base/public-lake" --smoke --output "$base/public-forecast"

export UV_PROJECT_ENVIRONMENT="$base/venv-modal"
"$base/uv" sync --locked --no-default-groups --group cpu --group modal --python 3.13.2 --quiet
"$base/uv" run --locked --no-default-groups --group cpu --group modal python -m autoresearch.portable preflight --require-gpu --enable-modal
"$base/uv" run --locked --no-default-groups --group cpu --group modal python -m autoresearch.portable forecast --require-gpu --enable-modal --smoke --output "$base/modal-forecast"
```

- The server's CPU-only environment passed inspection. It used PyTorch
  `2.11.0+cpu` and contained neither NVIDIA packages nor the Modal client.
- The CPU run scored 660 public forecasts. Its payload SHA-256
  `4f4820fbc5fa32c827ec0f9616a2482dd131517b651c3744096a1f5549228ed8`
  matches the workstation's CUDA run from the same checkout revision.
- Auto selection authenticated using the server's existing Modal profile and
  submitted one synthetic block. A Tesla T4 returned 228 forecasts. The
  same evaluator on the server validated the payload and scored the forecasts
  locally. Its input hash matches the server's local synthetic CPU run, and
  the result records revision, worker hash, data hash, model, seed and backend.
  [Server-submitted Modal run](https://modal.com/apps/pranay5255-80470/main/ap-jxgTMp4p0mxBqXctjb7nPf)
- The server's initial Linux kernel `5.15.0-47-generic` exposed Landlock ABI 1.
  The frozen grader preflight exited with the expected ABI 3 prerequisite.

After approval, Ubuntu's HWE package was installed with the following command.
APT planned 14 new packages and zero removals or upgrades. The installer
created the 6.8 initramfs, the default GRUB entry pointed to
`6.8.0-149-generic`, and the prior kernel entries were present.

```bash
DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=180 --no-remove -y install --install-recommends linux-generic-hwe-22.04
systemctl reboot
```

After the reboot, the host answered ICMP before SSH became available. SSH
then returned with a new boot ID and kernel `6.8.0-149-generic`. SSH,
containerd, and Docker were active. The clean checkout and frozen tag verified
again before grading.

```bash
base=/root/ethpredict-portability.LGBNDa
cd "$base/source"
export UV_PROJECT_ENVIRONMENT="$base/venv-cpu" UV_PYTHON_INSTALL_DIR="$base/python" UV_CACHE_DIR="$base/cache" OMP_NUM_THREADS=2
"$base/uv" run --locked --no-default-groups --group cpu python -m autoresearch.portable preflight --grader
"$base/uv" run --locked --no-default-groups --group cpu python -m autoresearch.portable grade --lake "$base/public-lake" --output "$base/public-flat-grade-944ea97"
```

- The CPU server passed the frozen worker preflight with Landlock ABI 4,
  libseccomp, and a complete strace audit.
- The ETH 1-hour public-dev flat control completed all 225 worker calls.
  Every call had a complete trace with zero violations. All integrity
  checks and artifact verification passed. The flat control received the
  expected economic/statistical rejection at score 0.
- The server-side report at
  `/root/ethpredict-portability.LGBNDa/public-flat-grade-944ea97/grade/grade_report.json`
  has SHA-256 `317bd13606e573b364f1307628962f0ffa2140deec7af71b1229de6ee5053b9c`.

The actual CPU host and RTX 4090 ran the same checkout revision. The Modal
smoke also originated on the CPU server from that revision. Later
documentation commits record these measurements.
