# Daily NY-session report (issue #66)

A read-only report that reaches the owner's Telegram every day at **06:00 America/New_York**, one hour
before the 07:00 ET New York AM session (ICT killzone). It is built from fresh public Lighter data on the
CPU server. Nothing in it is a trading instruction or a validated edge. It is v0 of the read-only decision
support described in #65, built from scoped slices of #43 (live data) and #45 (current-state view).

## Pipeline

| Step | Module | Output |
| --- | --- | --- |
| Lock | `scripts/daily_report/run_daily.sh` (`flock logs/daily_report/run.lock`) | — |
| Refresh | `scripts/daily_report/refresh_data.py` (reuses `scripts/lighter_backfill_lake.py`) | `data/lake/live_report/<SYM>/<dataset>/<YYYY-MM>.parquet`, `_manifest.json`, `_calendar/latest.json` |
| Build | `scripts/daily_report/build_report.py` (+ `indicators.py`, `levels.py`, `ledger.py`; Markdown via `render_md.py`) | `reports/<date>/report.json`, `report.md`, `signals_scored.csv`; appends `reports/signals_ledger.csv` |
| Format | `scripts/daily_report/format_telegram.py` (+ optional `narrative.py`; wording via `present.py`) | `logs/daily_report/<run>/message_1.txt`, `message_2.txt`, `narrative.json` |
| Send | `hermes send -t telegram` at the delivery time | the brief (Telegram HTML) + `report.md` as a file attachment |

The first refresh loads the trailing 120 days (about 900 paced requests). Later runs fetch only bars after
the last stored one, a handful of requests. Requests are sequential, at least 0.6 s apart, and 1.5 s apart
when a `lighter_backfill_lake.py` process is running. When Lighter serves its human-verification page, the
client waits and then gives up; it never tries to bypass the check.

## Sections and evidence labels

Every section carries one label. Nothing is `validated` in v0: only a model that the frozen #65 grader has
approved, delivered as a checkpoint through #44, could ever be labelled `validated`.

| Section | Label | Meaning |
| --- | --- | --- |
| Regime | `descriptive` | 1D and 4h close vs the 20-period SMA and its 5-bar slope, 4h close vs EMA50, Wilder ATR(14) of daily bars in $ and %, Bollinger(20,2) %B, and z = (daily close − SMA20) / ATR14. The move counts as stretched when \|z\| ≥ 1.5. Daily bars use New York midnight boundaries. |
| Levels (ICT) | `descriptive` | Prior day and week high/low (ET days; weeks start Monday 00:00 ET), the midnight ET open, Asia (20:00–00:00 ET) and London (02:00–05:00 ET) high/low, and the nearest unfilled 4h and 1h fair value gaps. A gap exists only once its third candle has closed, and it is filled once price trades through its far edge. Sweeps over the last 24h are a wick past a level and then a close back inside it. |
| Watch list | `hypothesis` | Rule `fade-v0`. Only when \|z\| ≥ 1.5. The limit sits at fade-side liquidity: when price is stretched up, the nearest high-type level above price, preferring one swept on the high side in the last 24h; when stretched down, the mirror with low-type levels. The stop is 1.5 × daily ATR beyond the entry. The target is the opposite end of the entry level's own range (PDH↔PDL, PWH↔PWL, Asia H↔L, London H↔L), or the nearest level beyond price on the other side when that pair is unusable. The order is valid for 72h. R multiple and position size are shown for `risk_per_trade_usd`. **HYPOTHESIS — not validated.** |
| Volatility outlook | `baseline-under-test` | A HAR-RV forecast (daily, weekly and monthly lags, OLS refitted each day on the last 90 days) of realised variance (sum of squared 5m log returns) over the 07:00–10:00 ET session and over the next 24h. It is shown as σ %, next to a 30-day climatology, with a causal trailing 30-day QLIKE for HAR vs climatology. |
| Context | `descriptive` | Lighter funding as a signed hourly rate in % (positive means longs pay), with its 7-day mean vs the prior 7 days. Also data freshness: the close of the last 5m bar and its age. |
| Calendar | `descriptive` | Today's USD High/Medium events from the free Forex Factory weekly JSON (`nfs.faireconomy.media`). When the feed fails, the report says **calendar unavailable**; events are never invented. |
| Forward ledger | `hypothesis` | See below. |
| Journal | `descriptive` | A blank template: what you took or skipped and why, the result in R, rule breaks, one lesson. |

## Forward signal ledger: the clean forward test

`reports/signals_ledger.csv` is append-only. Each watch-list candidate is written once per
(date, rule version, symbol, side), together with its generation time and a sha256 hash of the input data,
and rows are never rewritten. Re-running a day adds nothing. Each report rescores every earlier candidate
from 5m bars after its generation time:

- filled or not within 72h;
- then stop, target or timeout (exit at the last close);
- a stop in the fill bar, or a stop and target in the same bar, counts as a stop (conservative).

Each report then prints a per-rule tally: resolved, open, fill rate, win rate (Wilson 95% interval), and
average R (t 95% interval). The sealed shadow and holdout tiers were exposed on 2026-12-02, so this ledger,
which starts after that date, is the only clean forward evidence for `fade-v0`. Do not edit it by hand.

## Timing and configuration

All settings are in `configs/daily_report.yaml`:

- `ny_session_open: "07:00"`, `deliver_minutes_before: 60` and `generate_minutes_before_delivery: 20` give
  generation at 05:40 ET and delivery at 06:00 ET.
- Times are New York wall-clock times, so delivery is at 11:00 UTC in winter (EST) and 10:00 UTC in summer
  (EDT). Never hard-code an offset.
- Check the times with:
  `.venv/bin/python -m scripts.daily_report.common --print-schedule [--date YYYY-MM-DD]`.

**To change the session time or the symbols:**

1. Edit `ny_session_open` (for example `"09:30"` for the cash open) or `symbols` in
   `configs/daily_report.yaml` on a branch.
2. Commit, tag `daily-report-v0.N+1`, push, and re-pin (below).
3. Run `scripts/daily_report/install_schedule.sh` from the pinned worktree. It reads the cron time from the
   config and replaces the job.

A new symbol loads its own 120 days on its first run, which takes about 7 minutes per symbol. Run
`refresh_data` once by hand first so the first scheduled report is not late.

## Where things live (server)

| What | Path |
| --- | --- |
| Development worktree (branch `daily-report/v0`) | `/root/ethpredict/daily-report` |
| Pinned production worktree (detached at a tag) | `/root/ethpredict/daily-report-pinned` |
| Data lake (git-ignored) | `/root/ethpredict/daily-report/data/lake/live_report/` |
| Reports, ledger, `LAST_GOOD` | `/root/ethpredict/daily-report/reports/` (git-ignored) |
| Run logs (one directory per run) | `/root/ethpredict/daily-report/logs/daily_report/<UTC run id>/run.log` |
| Hermes wrapper | `~/.hermes/scripts/daily_report.sh`, which executes the pinned `run_daily.sh` |

## Scheduler and failure handling

Hermes cron job `daily-ny-report` runs `"40 5 * * *"` with `--timezone America/New_York --no-agent
--catch-up off --deliver telegram --failure-deliver telegram`. The script refreshes, builds and formats within
a 15-minute budget, sleeps until 06:00 ET, and sends with `hermes send`. Its stdout is empty on success, so
Hermes adds nothing.

- When a step fails, a **failure notice** names the step and the last good report date. It is sent at the
  delivery time, and the script exits non-zero, so Hermes also posts its own failure notice.
- When the data is stale (the last 5m bar is more than 10 min old at generation), the report is sent with a
  **STALE** banner, followed by a failure notice.

Useful commands (on the server, with `export PATH=/root/.local/bin:$PATH`):

```bash
hermes cron list                      # job, schedule and next run
hermes cron runs                      # past executions
hermes cron pause <job_id>            # pause the daily report
hermes cron resume <job_id>
cat /root/ethpredict/daily-report/reports/LAST_GOOD
ls -t /root/ethpredict/daily-report/logs/daily_report | head
# Manual test through the real pipeline (prefix [TEST], no ledger writes, sends immediately):
DAILY_REPORT_HOME=/root/ethpredict/daily-report /root/ethpredict/daily-report-pinned/scripts/daily_report/run_daily.sh --test
# One-shot [TEST] through Hermes cron, 10 minutes ahead:
/root/ethpredict/daily-report-pinned/scripts/daily_report/install_schedule.sh --test 10
```

## Re-pinning to a new tag

```bash
cd /root/ethpredict/daily-report && git tag daily-report-v0.N+1 && git push origin daily-report-v0.N+1
/root/ethpredict/daily-report/scripts/daily_report/pin.sh daily-report-v0.N+1   # checkout + uv sync --frozen
/root/ethpredict/daily-report-pinned/scripts/daily_report/install_schedule.sh  # only if the timing changed
```

## What the owner sees

1. **The brief** (`format_telegram.py`). It is Telegram HTML: Hermes sends any text containing tags with
   `parse_mode=HTML`, and anything else as Markdown, which turned `prior_day_low` into italics in v0.3. Per
   symbol it shows the price, trend icons, a one-line stretch reading ("near its 20-day average (−0.62 ATR)"),
   the daily range, NY-session volatility against its 30-day usual ("quieter than usual"), funding, and a
   monospace **level ladder** with `▶ PRICE NOW` placed among today's levels, % distance and ⚡ for levels
   swept in the last 24h. A fade-v0 idea, when there is one, is a small monospace card. All dynamic text is
   escaped; a test checks the tags balance and that no snake_case key reaches Telegram.
2. **The full report** (`render_md.py`, attached as `report.md`). GFM tables for the at-a-glance comparison,
   regime, levels, FVGs, sweeps, volatility, funding, calendar and ledger; box-drawing text diagrams in
   ```` ```text ```` blocks for the day's timeline, the level map and the **fade-v0 decision flowchart**
   (stretched? → direction → entry → stop → target → R). Mermaid is not used, because Telegram's in-app
   Markdown viewer does not render it; the text diagrams render everywhere.

`present.py` holds the shared wording (level names, stretch and volatility phrases, price formatting), so the
brief, the full report and the narrative prompt describe things the same way. It only rewords numbers that
are already in `report.json`.

## Optional narrative

When `narrative.enabled` is set, the worker model (`opencode run` with stdin closed, a 60 s budget split over
2 attempts; `#high` reasoning was too slow) writes 2–3 plain sentences shown as a quote at the top of the
brief. Its input is `narrative.prompt_facts()`: plain-English facts with comparisons already worded
("quieter than usual"), because given raw fields the model confused the QLIKE score with a volatility level.
`narrative.py` rejects the paragraph if it contains a number that is neither in the report JSON nor in those
facts, a field name with an underscore, or the words buy, sell, long or short. On rejection, timeout or error,
the brief goes out without a narrative, and `narrative.json` in the run directory records why.

## Known gaps (v0)

- No model outputs: frozen, grader-approved checkpoints (#44) are out of scope.
- `fade-v0` as specified usually has R < 1, because a 1.5 × daily ATR stop is wide compared with intraday ICT
  ranges. The ledger will show whether its fill and win rates make up for that.
- `fade-v0` and the HAR baseline are untested hypotheses. The ledger needs months of rows before its
  intervals mean anything.
- The ledger scores against the live lake. An outage in 5m data inside a candidate's 72h window can make a
  filled order look unfilled.
- Incremental refresh does not re-check gaps inside data it has already stored. The manifest reports
  `missing_intervals` per dataset.
- The calendar comes from one free feed that covers this week only, with no fallback.
- The checker still rejects some narratives (in v0.3 about 1 in 3, typically a number such as "24 hours" that is
  not in the JSON; 4 of 4 samples passed with the v0.4 prompt). Those days are sent without a narrative.
