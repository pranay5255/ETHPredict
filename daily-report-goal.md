# Goal: deliver a daily New York-session trading report to Telegram, end to end

You are the **orchestrator**. You run on the user's desktop
(`/home/pranay5255/Documents/ethpredict/ETHPredict`) and do all server work with
`ssh 79.98.25.136`. Coding work goes to cheap **opencode worker agents** that you start on the
server. You review their work, run the tests, handle git, and own the result.

Done means: every day, **one hour before the New York session opens**, the server
builds a report from fresh data and sends it to the user's Telegram through Hermes,
with no human involved. If anything fails, a failure notice arrives at the same time.

Read this whole file before starting. Work phase by phase. Verify each acceptance
criterion with real command output, not with a worker's claim.

---

## 1. Verified starting state (checked 2026-12-02 ~21:00 UTC; re-check before relying on it)

- **Server**: `5zbm.l.time4vps.cloud`, system timezone `Europe/Vilnius`. Never use the
  server's local time; always use `America/New_York` explicitly.
- **Non-login ssh has a minimal PATH**. Start every remote command with
  `export PATH=/root/.local/bin:/root/.opencode/bin:$PATH`.
  Tools: `uv` (/root/.local/bin), `opencode` v2.4.3 (/root/.opencode/bin),
  `hermes` (/root/.local/bin; lowercase, `Hermes` does not exist), `gh`, `crontab`, `systemctl`.
- **Repo** `/root/ethpredict/ETHPredict` is checked out on branch `issue-65/00-setup`. It has an
  uncommitted change to `scripts/lighter_backfill_lake.py` and untracked
  `context/issue65_goal_prompt.md` and `context/issue65_run_ledger.md`. A separate,
  interactive #65 run owns that checkout, and a Lighter collector process was live there.
  **Do not switch branches, stash, commit, or edit files in that checkout. Do not
  touch `data/lake/lighter/` or its manifests.**
- **Worker model works**: `opencode run --archived -m "openrouter/deepseek/deepseek-v4.1-flash-1017#high" "<prompt>"`
  replied `OK` in a smoke test. Use `opencode run …` for workers. Bare `opencode --prompt …`
  starts the interactive TUI and will hang without a terminal.
- **Hermes**: `hermes send -t telegram -f <file>` (or text on stdin) delivers to the Telegram home DM
  without an LLM or a running gateway. `hermes cron create` supports `--script`, `--no-agent`,
  `--deliver telegram`, `--failure-deliver`, `--timezone`, `--catch-up`, `--grace-minutes`,
  `--workdir`. No cron jobs exist yet (`hermes cron list`). Read the full
  `hermes cron create --help` and `hermes send --help` before using them (check the message size
  limit and whether file attachments are supported).
- **Lighter public API**: `https://mainnet.zklighter.elliot.ai/api/v1`. Request bursts trigger an
  HTML human-verification page. Keep requests to one at a time, pace them ≥0.6 s apart, and never
  run alongside another heavy backfill (`pgrep -af lighter_` first). Never try to bypass the check;
  back off instead. Existing tool: `scripts/lighter_backfill_lake.py` (`--root`, `--start`, `--symbols`,
  `--datasets`, `--request-pause-seconds`).
- **Sealed tiers**: the shadow and holdout windows were exposed on 2026-12-02. Data recorded after
  2026-12-02 is the only clean forward evidence. The report's forward signal ledger (Phase 3) is
  that evidence, so it must be append-only and versioned.

If anything differs, trust what you observe and record the difference in the issue.

## 2. Session timing (configurable; DST-aware)

- One config file, `configs/daily_report.yaml`, holds `timezone: America/New_York`,
  `ny_session_open: "07:00"` (ICT New York AM killzone), `deliver_minutes_before: 60` and
  `symbols: [BTC, ETH]`.
- **Delivery is 06:00 America/New_York every day.** That is 11:00 UTC in winter (EST, UTC−5) and
  10:00 UTC in summer (EDT, UTC−4). The user said "UTC−4", which holds only in summer. Never hard-code
  a UTC offset. If the user later wants the 08:00 ET or 09:30 ET open, changing one config value
  must move the delivery time.
- Generation starts at delivery − 20 min. The report must arrive within 2 minutes of the delivery time.

## 3. Authority

You may:
- read anything in the repo and on GitHub;
- create the worktree, branch, and tag described below;
- push that branch and open **one PR** (do not merge it);
- create **one new issue**, "Daily NY-session report v0", with the acceptance criteria below,
  linking #43, #45 and #65, and post progress comments on #43, #45 and #65;
- install the scheduled job, send test messages to Telegram marked `[TEST]`, and start opencode workers.

You may not:
- merge PRs, or close #43, #45, #65 or any other issue;
- touch the `issue-65/00-setup` checkout or the #65 lake;
- place orders, or read or use any trading keys;
- add paid services;
- publish any account indices or wallet addresses in GitHub.

## 4. Workspace (isolated from the #65 run)

```bash
ssh 79.98.25.136 'cd /root/ethpredict/ETHPredict && git fetch origin &&
  git worktree add -b daily-report/v0 /root/ethpredict/daily-report origin/main'
```
- All work happens in `/root/ethpredict/daily-report`.
- The report's own data lives in `/root/ethpredict/daily-report/data/lake/live_report/`
  (git-ignored by `data/lake/`).
- Outputs go to `/root/ethpredict/daily-report/reports/YYYY-MM-DD/` (add `reports/` to
  `.gitignore` if it isn't there).
- The scheduled job runs from a **pinned tag** (`daily-report-v0.N`), never from a branch other
  agents might move. Each fix gets a new tag and a re-pin.

## 5. Worker protocol (opencode, cheap model)

```bash
ssh 79.98.25.136 'export PATH=/root/.local/bin:/root/.opencode/bin:$PATH;
  cd /root/ethpredict/daily-report &&
  timeout 1800 opencode run --archived --auto --title "<wp-id>" \
    -m "openrouter/deepseek/deepseek-v4.1-flash-1017#high" "$(cat /tmp/<wp-id>.prompt)"' \
  > logs/<wp-id>.log
```
- Copy each worker prompt to the server first. Each prompt must state:
  - the exact files it owns;
  - files it must not touch;
  - the acceptance tests to make pass (`uv run pytest tests/daily_report -q`);
  - "no git commands, no network except paced Lighter/calendar calls named in this prompt,
    no deletes outside your files".
- One worker at a time per file set. At most two concurrent workers, and only on disjoint files.
- Budget: **≤ 15 worker runs in total**. If a work package fails twice, do it yourself.
- After each worker: read its diff, run the tests yourself, and reject anything that edits files
  outside its scope, weakens tests, or hard-codes data.

## 6. Phases and acceptance criteria

### Phase 1: live data refresh (scoped slice of #43)
- Add `scripts/daily_report/refresh_data.py`. It updates `live_report/` for the configured symbols:
  - 1m/5m/1h candles, 1h funding, and 5m mark price;
  - the trailing 120 days on first run, then only incremental updates;
  - it reuses `scripts/lighter_backfill_lake.py` or its client and does not duplicate the API code.
- Paced and resumable, with a lock file and a manifest that records the hash and last timestamp.
- Optional macro calendar (a free public source). If unavailable, record it as **unavailable**;
  never invent events.
- ✅ Two consecutive runs: the second makes few requests and adds only new bars. The last 5m bar
  is ≤ 10 min old at generation time. No duplicate timestamps.

### Phase 2: report engine (scoped slice of #45; deterministic, no LLM numbers)
`scripts/daily_report/build_report.py` produces `report.json` (all numbers) and `report.md` (rendered).
Use completed bars only; everything causal as of the generation time. For each symbol:
1. **Regime**:
   - 1D and 4h trend (close vs a 20-period SMA and its 5-bar slope; 4h close vs EMA50);
   - daily ATR(14) in % and $;
   - Bollinger(20,2) %B on 1D and 4h;
   - distance from the 20-day SMA in ATR units, flagged when |z| ≥ 1.5.
2. **Levels (ICT)**:
   - prior day and week high/low;
   - midnight ET open;
   - Asia (20:00–00:00 ET) and London (02:00–05:00 ET) session high/low;
   - unfilled fair value gaps on 4h and 1h (three-candle gap, which exists only after the third candle closes);
   - liquidity sweeps in the last 24h (a wick past a level, then a close back inside).
3. **Watch list, labelled "HYPOTHESIS — not validated"**:
   - rule `fade-v0`: a limit order at a swept or ICT level **against** a stretched move (|z| ≥ 1.5);
   - stop = 1.5 × daily ATR;
   - exit = opposite level or 72h timeout.
   - For each candidate: entry, stop, target and R multiple, plus position size for a configurable
     fixed risk in $ (`risk_per_trade_usd`).
   - Never phrase anything as "buy/sell now".
4. **Volatility outlook**: a HAR-RV baseline forecast of realized variance over the session and the
   next 24h, labelled "baseline — under test", with its trailing 30-day QLIKE vs a climatology baseline.
5. **Context**:
   - funding rate and its 7-day trend;
   - data freshness;
   - today's scheduled events (or "calendar unavailable").
6. **Journal prompt**: what the user took or skipped, and why (blank template).

Every section carries an evidence label: `descriptive` / `hypothesis` / `baseline-under-test` / `validated`.
Nothing is `validated` in v0.

- ✅ Unit tests in `tests/daily_report/`:
  - DST transitions (2026-11-01 and 2027-03-14), so delivery lands at 06:00 ET on both sides;
  - session windows that cross midnight;
  - FVG and sweep detection are causal (appending future bars doesn't change past outputs);
  - ATR and %B against hand-computed fixtures;
  - missing data renders as "unavailable", not as a crash;
  - a golden-file render.

### Phase 3: forward signal ledger
- Append every watch-list candidate to `reports/signals_ledger.csv` with its rule version, its
  timestamp, and the hash of the data used.
- Each report scores earlier candidates that have since resolved (filled or not, then stop, target
  or timeout) and prints a running tally per rule version: count, fill rate, win rate, average R,
  and a 95% interval.
- This is the clean forward test.
- ✅ Re-running the same day is idempotent: no duplicate rows. A synthetic fixture of price paths
  checks the scoring.

### Phase 4: delivery formatting
- `scripts/daily_report/format_telegram.py` turns `report.json` into a Telegram message that fits
  the platform limit.
  - First message: a headline per symbol (regime, key levels, any watch-list candidate, volatility
    outlook, data freshness).
  - Follow-up message(s) or a file attachment: the full report, whichever `hermes send` supports.
- **Optional** narrative paragraph from the worker model (`opencode run … -m …flash-1017#high`),
  generated from `report.json` only. A checker rejects it if it contains any number not present in
  the JSON, or the words buy/sell/long/short as instructions. On rejection or timeout (60 s), send
  the template text without the narrative.
- ✅ A `[TEST]` message actually arrives in the user's Telegram DM. Check this with
  `hermes send … --json` output, and ask the user to confirm receipt once.

### Phase 5: schedule and failure handling
- `scripts/daily_report/run_daily.sh` does:
  1. take a lock;
  2. refresh data;
  3. build the report;
  4. format it;
  5. send it;
  6. write logs to `logs/daily_report/`;
  7. exit non-zero on failure.
- Hard time budget: 15 min. If the data is stale or a step fails, send a **failure notice** with the
  failing step and the last good report date. Never send silence, and never send a stale report
  without a STALE banner.
- Preferred scheduler: Hermes cron, using `--script` (the script must be under `~/.hermes/scripts/`,
  so use a thin wrapper that `cd`s into the pinned tag worktree) with `--no-agent --deliver telegram
  --failure-deliver telegram --timezone America/New_York --catch-up off`, schedule `"40 5 * * *"`.
  The script itself sends at 06:00 ET; or use the Hermes delivery if it delivers stdout verbatim
  and on time.
- If Hermes cron can't guarantee verbatim, on-time delivery, use a systemd timer:
  `OnCalendar=*-*-* 05:40 America/New_York`, `Persistent=false`, with `hermes send` inside the script.
  Use exactly one scheduler, not both.
- ✅ Prove the real scheduler path: schedule a one-shot `[TEST]` run about 10 minutes ahead through
  the same mechanism and confirm it arrives. Then show the installed recurring job and its next run
  time in America/New_York and UTC.

### Phase 6: handover
- Add the docs file `context/daily_report.md`. It covers:
  - what each section means and its evidence label;
  - how to change the session time or the symbols;
  - where logs and reports live;
  - how to pause the job (`hermes pause` or `systemctl stop`);
  - how to re-pin to a new tag.
- Push `daily-report/v0`, tag `daily-report-v0.N`, open the PR (description lists every acceptance
  check with its output), and comment on #43, #45 and #65 with what was delivered and what remains.
- Final message to the user:
  - PR link;
  - tag;
  - scheduler and next delivery time;
  - a sample report;
  - the evidence that the test messages arrived;
  - known gaps.

## 7. Rules that always apply
- Never present any section as a trading instruction or as validated edge. Until the #65 grader
  validates a model, nothing is `validated`. Model outputs enter the report only as frozen,
  grader-approved checkpoints (#44), and that is out of scope for v0.
- Keep the user's trade history and any other trader's data out of GitHub. The Telegram report may
  reference the user's own aggregate stats.
- No sealed-store access, no order placement, no trading keys.
- When something can't be verified, say so in the final message rather than claiming success.
