#!/usr/bin/env bash
# Daily NY-session report (issue #66): lock -> refresh -> build -> format -> wait -> send.
#
# Usage: run_daily.sh [--test] [--no-wait] [--no-narrative]
#   --test          prefix messages with [TEST], keep the ledger untouched, write to reports/_test/,
#                   and send immediately (implies --no-wait)
#   --no-wait       send as soon as the report is ready instead of at the configured delivery time
#   --no-narrative  skip the optional LLM paragraph
#
# Code runs from this checkout (the pinned tag worktree in production). State lives under
# DAILY_REPORT_HOME: data/lake/live_report, reports/, logs/daily_report/.
# Stdout stays empty on success so a Hermes --no-agent job delivers nothing extra; every message is sent
# here with `hermes send`. Exit codes: 0 sent, 1 failure notice sent, 2 could not even send the notice.
set -uo pipefail

CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export DAILY_REPORT_HOME="${DAILY_REPORT_HOME:-$CODE_DIR}"
export PATH="/root/.local/bin:/root/.opencode/bin:/usr/local/bin:/usr/bin:/bin:${PATH:-}"
PY="${DAILY_REPORT_PYTHON:-$CODE_DIR/.venv/bin/python}"
BUDGET_SECONDS="${DAILY_REPORT_BUDGET_SECONDS:-900}"
cd "$CODE_DIR" || exit 2

TEST=0; WAIT=1; NARRATIVE=1
for arg in "$@"; do
  case "$arg" in
    --test) TEST=1; WAIT=0 ;;
    --no-wait) WAIT=0 ;;
    --no-narrative) NARRATIVE=0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

LOG_ROOT="$DAILY_REPORT_HOME/logs/daily_report"
REPORTS="$DAILY_REPORT_HOME/reports"
mkdir -p "$LOG_ROOT" "$REPORTS"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)$([ "$TEST" = 1 ] && echo -test)"
RUN_DIR="$LOG_ROOT/$RUN_ID"
mkdir -p "$RUN_DIR"
exec >>"$RUN_DIR/run.log" 2>&1
START=$(date +%s)
log() { echo "$(date -u +%FT%TZ) $*"; }
log "run $RUN_ID code=$CODE_DIR ($(git -C "$CODE_DIR" describe --tags --always 2>/dev/null)) home=$DAILY_REPORT_HOME test=$TEST"

TEST_PREFIX=""; [ "$TEST" = 1 ] && TEST_PREFIX="[TEST] "
TARGET="telegram"; REPORT_DATE="$(TZ=America/New_York date +%F)"; DELIVERY_EPOCH=$START
if sched=$("$PY" -m scripts.daily_report.common --print-schedule 2>>"$RUN_DIR/run.log"); then
  REPORT_DATE=$(printf '%s' "$sched" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["report_date"])')
  DELIVERY_UTC=$(printf '%s' "$sched" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["delivery_utc"])')
  DELIVERY_EPOCH=$(date -d "$DELIVERY_UTC" +%s)
  TARGET=$("$PY" -c 'from scripts.daily_report.common import load_config; print(load_config().get("telegram_target", "telegram"))')
fi
log "report_date=$REPORT_DATE delivery_utc=${DELIVERY_UTC:-unknown} target=$TARGET"

wait_for_delivery() {
  [ "$WAIT" = 1 ] || return 0
  local now; now=$(date +%s)
  if [ "$now" -lt "$DELIVERY_EPOCH" ]; then
    log "waiting $((DELIVERY_EPOCH - now))s until delivery time"
    sleep $((DELIVERY_EPOCH - now))
  fi
}

send_text() {  # send_text <file>; one retry
  local file="$1" attempt
  for attempt in 1 2; do
    if hermes send -t "$TARGET" --json -f "$file" >>"$RUN_DIR/send.json" 2>&1; then
      log "sent $(basename "$file") (attempt $attempt)"; return 0
    fi
    log "hermes send failed for $(basename "$file") (attempt $attempt)"; sleep 20
  done
  return 1
}

send_media_line() {  # send_media_line <file containing 'caption MEDIA:/path'>; one retry
  local text attempt; text="$(cat "$1")"
  for attempt in 1 2; do
    if hermes send -t "$TARGET" --json "$text" >>"$RUN_DIR/send.json" 2>&1; then
      log "sent $(basename "$1") (attempt $attempt)"; return 0
    fi
    log "hermes send failed for $(basename "$1") (attempt $attempt)"; sleep 20
  done
  return 1
}

fail() {  # fail <step> <detail>
  local step="$1" detail="$2" last_good="none" notice="$RUN_DIR/failure_notice.txt"
  [ -s "$REPORTS/LAST_GOOD" ] && last_good="$(cat "$REPORTS/LAST_GOOD")"
  log "FAILED at $step: $detail"
  if ! "$PY" - "$step" "$detail" "$last_good" "$REPORT_DATE" "$TEST" >"$notice" <<'PYEOF'
import sys
from scripts.daily_report.format_telegram import failure_notice
step, detail, last_good, report_date, test = sys.argv[1:6]
print(failure_notice(step, detail, None if last_good == "none" else last_good, report_date, test=test == "1"))
PYEOF
  then
    printf '%s⛔ Daily NY report FAILED for %s\nStep: %s\nDetail: %s\nLast good report: %s\nLogs: logs/daily_report/%s\n' \
      "$TEST_PREFIX" "$REPORT_DATE" "$step" "${detail:0:1500}" "$last_good" "$RUN_ID" >"$notice"
  fi
  wait_for_delivery
  if send_text "$notice"; then exit 1; fi
  log "could not send the failure notice either"
  echo "Daily NY report failed at $step and the failure notice could not be sent: $detail"  # Hermes delivers stdout
  exit 2
}

remaining() { local left=$((BUDGET_SECONDS - ($(date +%s) - START))); [ "$left" -lt 1 ] && left=1; echo "$left"; }
tail_err() { tail -c 600 "$1" 2>/dev/null | tr '\n' ' '; }

exec 9>"$LOG_ROOT/run.lock"
flock -n 9 || fail "lock" "another daily report run holds $LOG_ROOT/run.lock"

# 1. Refresh data (incremental, paced). Exit 3 means another refresh holds the lake lock.
log "step refresh_data"
timeout "$(remaining)" "$PY" -m scripts.daily_report.refresh_data >"$RUN_DIR/refresh.json" 2>"$RUN_DIR/refresh.err"
rc=$?
[ "$rc" = 0 ] || fail "refresh_data" "exit $rc$([ "$rc" = 124 ] && echo ' (time budget)'): $(tail_err "$RUN_DIR/refresh.err")"

# 2. Build report.json + report.md (+ ledger append on real runs).
log "step build_report"
build_args=()
[ "$TEST" = 1 ] && build_args+=(--no-ledger --out-dir "$REPORTS/_test/$REPORT_DATE")
timeout "$(remaining)" "$PY" -m scripts.daily_report.build_report "${build_args[@]}" >"$RUN_DIR/build.json" 2>"$RUN_DIR/build.err"
rc=$?
[ "$rc" = 0 ] || fail "build_report" "exit $rc: $(tail_err "$RUN_DIR/build.err")"
REPORT_JSON=$("$PY" -c 'import json,sys; print(json.loads(open(sys.argv[1]).read().strip().splitlines()[-1])["json"])' "$RUN_DIR/build.json") \
  || fail "build_report" "could not read build output"
STALE=$("$PY" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["stale"]))' "$REPORT_JSON") \
  || fail "build_report" "could not read report.json"

# 3. Format the Telegram messages (headline + full report attachment).
log "step format_telegram"
fmt_args=(--report-json "$REPORT_JSON" --out-dir "$RUN_DIR")
[ "$TEST" = 1 ] && fmt_args+=(--test)
[ "$NARRATIVE" = 1 ] || fmt_args+=(--no-narrative)
timeout "$(remaining)" "$PY" -m scripts.daily_report.format_telegram "${fmt_args[@]}" >"$RUN_DIR/format.json" 2>"$RUN_DIR/format.err"
rc=$?
[ "$rc" = 0 ] || fail "format_telegram" "exit $rc: $(tail_err "$RUN_DIR/format.err")"
[ -s "$RUN_DIR/message_1.txt" ] && [ -s "$RUN_DIR/message_2.txt" ] \
  || fail "format_telegram" "no message files written: $(tail_err "$RUN_DIR/format.err")"
log "narrative: $(cat "$RUN_DIR/narrative.json" 2>/dev/null | tr -d '\n' | cut -c1-300)"

# 4. Send at the delivery time. A stale report is still sent (it carries a STALE banner), followed by a
#    failure notice, and the run exits non-zero.
wait_for_delivery
log "step send"
send_text "$RUN_DIR/message_1.txt" || { log "headline send failed"; echo "Daily NY report: hermes send failed (see $RUN_DIR)"; exit 2; }
send_media_line "$RUN_DIR/message_2.txt" || log "attachment send failed (headline was delivered)"
if [ "$STALE" = 1 ]; then
  fail "freshness" "latest 5m bar older than the staleness limit or a symbol unavailable; the report above carries a STALE banner"
fi
[ "$TEST" = 1 ] || echo "$REPORT_DATE" >"$REPORTS/LAST_GOOD"
log "done in $(( $(date +%s) - START ))s"
exit 0
