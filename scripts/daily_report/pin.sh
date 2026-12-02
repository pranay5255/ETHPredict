#!/usr/bin/env bash
# Point the production worktree at a release tag of the daily report (issue #66).
#
# Usage: pin.sh daily-report-v0.N
# The scheduler always runs /root/ethpredict/daily-report-pinned, a detached worktree at a tag, so other
# agents moving branches cannot change what runs at 05:40 ET. Re-run with a new tag to re-pin; the data lake,
# reports and logs stay under DAILY_REPORT_HOME (/root/ethpredict/daily-report) and are not touched.
set -euo pipefail
export PATH="/root/.local/bin:$PATH"
TAG="${1:?usage: pin.sh daily-report-v0.N}"
MAIN_REPO="${MAIN_REPO:-/root/ethpredict/ETHPredict}"
PINNED="${PINNED_DIR:-/root/ethpredict/daily-report-pinned}"

git -C "$MAIN_REPO" fetch --tags origin "refs/tags/$TAG:refs/tags/$TAG" 2>/dev/null || true
git -C "$MAIN_REPO" rev-parse -q --verify "refs/tags/$TAG" >/dev/null || { echo "tag $TAG not found" >&2; exit 1; }
if [ -d "$PINNED/.git" ] || [ -f "$PINNED/.git" ]; then
  git -C "$PINNED" checkout -q --detach "refs/tags/$TAG"
else
  git -C "$MAIN_REPO" worktree add -q --detach "$PINNED" "refs/tags/$TAG"
fi
cd "$PINNED"
uv sync --frozen -q
.venv/bin/python -m scripts.daily_report.common --print-schedule >/dev/null
echo "pinned $PINNED at $(git describe --tags) ($(git rev-parse --short HEAD))"
