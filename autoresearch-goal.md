# Goal: turn ETHPredict into an autoresearch RL environment with a frozen grader

You are implementing a research harness. When it is finished, an AI agent can repeatedly
change ETHPredict's strategy code (features, preprocessing, models, training, the policy
mapping and post-processing) and submit each change to a **frozen grader**. The grader
scores the change with a predeclared rubric, and the loop keeps or discards it, like
[karpathy/autoresearch](https://github.com/karpathy/autoresearch) but for trading
research. You are building the environment, the grader and the loop. You are **not**
searching for a profitable strategy, and you must not tune anything in order to make
some strategy pass.

Read this whole document before starting. Then work phase by phase. Each phase is its
own branch and PR, and each has acceptance criteria you must demonstrate with tests and
command output.

---

## 1. Verified starting state (2026-10-27)

- `main` is at `c365a81`. PR #51 (with PR #53 stacked inside it) is merged; issues
  #16, #17, #20 are closed. The full suite recorded 317 passing tests at `c365a81`.
- Funding gaps (#54) are fixed on main by `c365a81`: all 155 missing payments across
  five markets were recovered, and `CostModel` rejects missing scheduled payments.
  **Issue #54 is still open.** See `context/funding_gap_fix_20261027.md`.
- Data lake: `data/lake/lighter/{ETH,BTC,SOL,HYPE,NEAR}/` (git-ignored, ~291 MB). It
  holds monthly Parquet with `_manifest.json` (hashes) and these datasets:
  `candles_1m`, `candles_5m`, `candles_1h`, `fundings_1h`, `mark_price_5m`. Candles
  run from 2025-06-04 to 2026-10-16. Mark price starts 2025-08-25. The key column is
  `timestamp_ms` (UTC epoch ms). Candle columns include `open, high, low, close, volume,
  quote_asset_volume, sample_count` and `*_raw`. ETH `candles_1m` has 719,697 rows.
- **Training still reads only the ETH CSV.** No general lake loader exists. See
  `context/lighter_data_lake.md`.
- Reusable modules (read them; do not rewrite them):
  - `src/simulator/costs.py` `CostModel`, `dataset_cost_model`: fees, spread and slippage
    proxies, dynamic funding, stress, fills, entry delay.
  - `src/evaluation/backtest_stats.py`: `sharpe_ratio`, `probabilistic_sharpe_ratio`,
    `deflated_sharpe_ratio`, `probability_of_backtest_overfitting`,
    `underwater_statistics`, `hhi_concentration`, `pnl_per_turnover`,
    `classify_evidence_grade`.
  - `src/evaluation/economic_gate.py` (fail-closed development gate),
    `src/evaluation/cost_stress.py`, `src/evaluation/selection.py` (trial accounting),
    `src/evaluation/feature_importance.py` (purged permutation importance plus noise
    controls).
  - `src/validation/splits.py` (`purge_training_spans`, `embargo_width`,
    `exact_validation_splits`), `src/training/checkpoints.py`.
  - `src/experiments/forecast_benchmark.py` `TimesFMZeroShotAdapter`
    (checkpoint `google/timesfm-2.5-200m-pytorch`).
- Environment: `uv` with `.venv` (torch 2.11.0+cu128, `timesfm` 2.0.1, which ships the
  2.5 model). One RTX 4090 with 24 GB. Run tests with `uv run pytest`.
- Prior evidence: every bounded study so far lost money after costs (PR #51 final test:
  net −136.174; PR #53: every config failed the economic gate). A prior final test,
  the last 20% of the 2026-03-28 → 2026-06-28 ETH CSV window, has been **consumed** and
  is recorded in the test-use ledger. Never treat it as clean again.

Re-verify all of the above with `git log`, `gh issue list`, and by reading the files
before you rely on it. If anything differs, trust the repo and note the difference in
your first PR.

---

## 2. Non-negotiable constraints

1. **No live trading.** No order submission, signing or credentials in any path you
   create. Keep `scripts/lighter_place_test_order.py` and similar scripts out of the
   grader, strategy and loop code. ETHPredict is a research project (Trackio project
   `ethpredict`), not a bot.
2. **The grader is the ground truth.** It must not import any code the agent may edit.
   Once tagged, the only way to change it is a new version (`grader-v2`), which resets
   the leaderboard. Never edit grader logic to make a strategy pass.
3. **Holdout discipline.** The agent and the strategy process must never be able to
   read shadow or holdout data. Holdout evaluation is always triggered by a human and
   recorded in the existing test-use ledger. Never re-run a consumed test.
4. **Fail closed.** Missing data, missing funding payments, NaN positions, crashes,
   timeouts and unknown fields all score 0 and are recorded. Never zero-fill or
   forward-fill unknown values.
5. **Lighter API.** Use one process at a time with ≥0.5 s pacing. If you get an HTML
   "Human Verification" page, back off and resume later. Never try to bypass it.
6. **A Codex agent works in this repo concurrently.** It opens `codex/*` branches and
   PRs that can merge while you work. Before each push or merge, re-check
   `gh pr view <n> --json state`. Merge with `--match-head-commit`. Never stage, edit or
   commit files someone else has staged in the primary checkout; use your own worktree
   (`git worktree add`).
7. **Dependencies.** Don't add packages without stating why in the PR. Ask the human
   before adding `peft`, upgrading `timesfm` for 3.0, or adding anything heavier.
   TimesFM 3.0 weights are **non-commercial**; 2.5 is Apache-2.0. Record the license on
   every model the grader sees.
8. **Commits and PRs.** Use one branch per phase (`autoresearch/p<N>-<slug>`) and small
   commits in this repo's message style. Don't push to `main` directly.

---

## 3. Target architecture

```
grader/                     # FROZEN at tag grader-v1; never imports src/ or strategy/
  data.py                   # lake loader, dataset contract, tier windows, provenance
  tiers.yaml                # dev / shadow / holdout windows and block layout
  env.py                    # ReplayEnv (inner RL environment) + execution model
  reward.py                 # step PnL in numpy AND torch (differentiable), parity-tested
  costs.py, stats.py        # vendored copies of src/simulator/costs.py and
                            #   src/evaluation/backtest_stats.py, plus a hash of their source
  runner.py                 # runs a strategy in a subprocess with a budget and a seed
  checks.py                 # integrity checks: causality, determinism, schema, budget, hashes
  rubric.yaml               # frozen gates, component maps, weights, keep-rule parameters
  score.py                  # rubric -> grade_report.json
  baselines/                # flat, buy_and_hold, momentum, timesfm_zero_shot, lstm_recipe
  cli.py                    # `uv run python -m grader.cli grade --strategy <dir> --tier dev`
strategy/                   # AGENT-EDITABLE; may import anything in src/
  strategy.py               # implements the Strategy interface (section 5)
  README.md                 # hypothesis and changelog for the current strategy
autoresearch/
  program.md                # human-edited instructions for the loop agent
  run_experiment.py         # commit -> grade (dev + hidden shadow) -> results.tsv -> keep/reset
  results.tsv               # untracked: commit, score, gates, status, description
  ledger.jsonl              # untracked, append-only: every trial incl. crashes (DSR input)
src/                        # agent-editable library (features, models, training)
```

The grader runs from a **separate worktree pinned to tag `grader-v1`** (for example
`../ETHPredict-grader`). It loads the candidate strategy only by path, in a **separate
subprocess**. That way, edits on the agent's branch to `src/`, or even to its own copy
of `grader/`, cannot change grading. The two processes talk only through files the
grader writes (input data slices) and files the strategy writes (positions Parquet).

---

## 4. Data contract and tiers

### 4.1 Lake loader (`grader/data.py`)
- Select by market, dataset and resolution, using half-open UTC windows
  `[start, end)` on `timestamp_ms`.
- Verify each partition's SHA-256 against `_manifest.json` before reading. On a
  mismatch, raise an error.
- Deduplicate on `timestamp_ms`. If two rows share a timestamp but differ in values,
  raise an error; never pick one silently.
- Return provenance: market, `market_id`, dataset, resolution, partition files, their
  hashes, row counts, first and last timestamps, and gap list.
- **Availability-time joins.** A bar is usable only after its close time
  (`timestamp_ms + resolution`). Funding is usable only after its payment timestamp.
  Mark price does not exist before 2025-08-25; mark that as unavailable, not zero.
- **Parity test.** On the overlap with
  `data/lighter/*ETH*5m*2026-03-28*2026-06-28*`, the lake loader and the CSV path must
  give identical OHLCV after the documented unit conversions. If they differ, fix the
  bug or document it in the PR.

### 4.2 Tiers (`grader/tiers.yaml`; boundaries fall on monthly partitions)

| Tier | Window (UTC, half-open) | Who sees what |
|---|---|---|
| dev | 2025-06-04 → 2026-05-01 | The agent sees per-block scores and the full report |
| shadow | 2026-05-01 → 2026-08-01 | Graded on every run; the score goes **only** to a human-readable file the agent cannot read |
| holdout | 2026-08-01 → 2026-10-16 (lake end) | Sealed; one evaluation per human-triggered promotion; ledgered |

- Split dev into **K = 5 contiguous evaluation blocks** using walk-forward with a
  growing training window. Purge and embargo with `src/validation/splits.py` logic
  (vendored into the grader). Use the strategy's declared maximum horizon plus its
  lookback as the purge width.
- The consumed ETH test window falls inside dev/shadow. Note in the design doc that it
  is no longer a clean test, and that it is fine as development data.
- **Foundation-model contamination.** Find and record the public release date of every
  pretrained checkpoint the grader can see (TimesFM 2.5, and 3.0 if it is added).
  Evidence from any period before a checkpoint's release is marked "possibly in
  pretraining" in reports. A holdout claim for a pretrained model requires the holdout
  to start after its release. If that can't be established, the claim is ineligible,
  and the design doc must propose forward-collected data (continuing the backfill past
  2026-10-16 with read-only calls) as the holdout.

### 4.3 Access control (needs a human)
Shadow and holdout partitions must physically leave the agent-readable lake. Write a
script `scripts/seal_grader_tiers.sh` that moves them into `/srv/ethpredict-grader/`,
owned by a dedicated Unix user `ethgrader` with mode `0700`. The grader's shadow and
holdout runs execute as that user via `sudo -u ethgrader`. **Do not run sudo yourself.**
Print the exact commands and ask the human to run them with `! <command>`. Also add
Claude Code `permissions.deny` rules in `.claude/settings.json` for `grader/**`
(Edit/Write), `/srv/ethpredict-grader/**` (Read), and `autoresearch/shadow*` (Read).
These are defense in depth only; the Unix permissions are the real boundary.

---

## 5. Strategy interface (`strategy/strategy.py`)

```python
class Strategy:
    name: str
    markets: list[str]            # declared up front; grader scores ALL declared markets
    resolution: str               # decision clock, e.g. "5m" or "1h"
    max_horizon_bars: int         # used for purge/embargo
    lookback_bars: int            # history the grader must supply to predict()
    budget_tier: str              # "fast" (10 min) or "long" (60 min)

    def fit(self, train: "MarketData", ctx: "FitContext") -> None: ...
        # ctx: seed, device, wall-clock deadline, scratch dir, read-only ReplayEnv factory
    def predict(self, history: "MarketData", decision_times: "pd.DatetimeIndex") -> "pd.DataFrame": ...
        # returns columns [timestamp, market, target_position], target_position ∈ [-1, 1]
```

- A decision at bar close t is executed by the grader at bar t+1's open, plus the
  configured entry delay. The position is held until the next decision.
- v1 accepts positions in **[-1, 1] of fixed notional**, with a per-market cap of 1 and
  a gross cap of `len(markets)`. Fractional sizing is allowed; #19 explores it later.
- The grader passes `train` and `history` as **files it writes**: Parquet slices with
  only the permitted timestamps. The strategy may also read the dev lake directly; it
  physically cannot read shadow or holdout.
- The strategy must use `ctx.seed` for all randomness. The grader chooses the seeds.
- Checkpoints and artifacts go under `ctx.scratch_dir`. The grader copies them into the
  trial's artifact bundle.

---

## 6. Inner RL environment (`grader/env.py`, `grader/reward.py`)

The market is exogenous at this notional. Your own position is the only state that
carries between steps. Build the environment so strategies can train policies with
exactly the grader's accounting:

- `ReplayEnv(data, markets, resolution, cost_model, window, seed)` with gym-style
  `reset() -> obs` and `step(action) -> obs, reward, terminated, info`. The observation
  contains completed bars ≤ t (a lookback window), current positions, and funding
  accrued so far. Actions are target positions. Execution is next-open plus delay. The
  reward is net PnL in basis points of notional: position × return − cost(|Δposition|)
  − funding. `info` carries the cost breakdown.
- Episodes are random windows **from the training span given to `fit` only**. If the
  environment is asked for any timestamp outside that span, it raises an error.
- `reward.torch_step_pnl(positions, returns, costs, funding)` is a differentiable
  version of the same accounting, for direct reward optimization (backpropagating
  through net PnL or a differentiable Sharpe).
- **Parity test.** On random fixtures, the numpy and torch reward and the grader's
  final scoring path agree to 1e-9 (float64), including costs, delay and funding.
- Include a vectorized batch mode (N parallel windows on the GPU) so PPO or GRPO runs
  aren't bottlenecked by Python.

---

## 7. Grader rubric (`grader/rubric.yaml`, frozen at `grader-v1`)

The grader writes `grade_report.json` for every trial. A trial passes through three
tiers in order. Failing Tier 0 or Tier 1 means `score = 0`, `status = "rejected"`, and
every failing reason is listed.

### Tier 0: integrity (all must pass)
| Check | Rule |
|---|---|
| grader_hash | Hashes of grader files match the `grader-v1` tag |
| tier_isolation | The strategy subprocess read no path outside its allowed set (audit opened files on Linux, e.g. strace or `/proc/<pid>/fd` sampling, or a pre-opened FD design) |
| causality | Rerun `predict` on history cut off at ≥20 random times t per block; every position at or before t must be identical to the untruncated run (tolerance 1e-9) |
| determinism | Rerun one block's `fit` + `predict` with the same seed; positions must agree within tolerance, otherwise status `nondeterministic` |
| budget | `fit` + `predict` within the tier's wall clock (fast = 10 min, long = 60 min, for all blocks combined); peak VRAM ≤ 22 GB; RSS ≤ 48 GB |
| schema | Positions finite, within caps, on the decision grid, all declared markets present |

### Tier 1: economic gates (fail closed; starting values, frozen before the loop starts)
- Trades ≥ 25 per block and ≥ 150 overall. A trade is one entry from flat or one sign
  flip.
- Aggregate dev net PnL > 0 at 1× costs.
- At least 3 of 5 blocks have positive net PnL.
- Aggregate net PnL at **2× costs** > 0.
- Net PnL beats the best baseline net PnL on the same blocks.
- If the strategy declares engineered features, a purged permutation-importance check
  must show at least one declared feature family beating the noise controls
  (`src/evaluation/feature_importance.py`, vendored).

### Tier 2: scored components, each mapped to [0, 1]
| Component | Map (initial anchors) | Weight |
|---|---|---|
| Mean block net Sharpe (daily PnL, annualized) | 0 → 0, 3 → 1, linear, clipped | 0.30 |
| Worst-block net Sharpe | −1 → 0, 2 → 1 | 0.20 |
| Deflated Sharpe probability over all loop trials (`ledger.jsonl`, crashes included in the count) | as is | 0.20 |
| Cost robustness: net(2×) / net(1×) | clip to [0, 1] | 0.15 |
| Max drawdown, as a fraction of total gross notional | 0% → 1, 25% → 0 | 0.10 |
| Net PnL per unit turnover (bps) | 0 → 0, 10 → 1 | 0.05 |

`score = Σ weight × component`, averaged over **S = 2 grader-chosen seeds**.

### Tier 3: qualitative (tie-breaker only; never enough to keep a change by itself)
An LLM-judge prompt in `grader/judge.md` scores the **diff and code**, not the agent's
description. It checks four things, each 0–1: a hypothesis was stated in
`strategy/README.md` before the run; the diff is minimal (karpathy's simplicity
criterion: deleting code at equal score is a win); there's no threshold or constant
fiddling without a stated mechanism; and no hard-coded dates, markets or regimes. Use
this only to break ties within δ (below).

### Keep rule (in `run_experiment.py`)
- Before comparing, recompute the incumbent's score with the **current** trial count,
  so the deflated Sharpe term stays comparable.
- Keep the change only if `score_new > score_best + δ`, where δ is the standard error
  of the score from a stationary block bootstrap (1,000 resamples over daily PnL).
  Otherwise reset to the incumbent.
- **Overfit monitor.** The shadow score is written to a file only the human can read.
  Every 10 trials, the driver writes `autoresearch/HUMAN_ALERT` if the dev-minus-shadow
  gap of the incumbent grew in three consecutive checks. The loop then pauses and
  notifies the human.

### Before freezing
Run every baseline through the grader. Then set the anchors so that the best baseline
scores in about the 0.1–0.3 range, commit `rubric.yaml`, and tag `grader-v1`. After
the tag, changing any number requires `grader-v2` and a new leaderboard.

### Red-team fixtures (required; all must be rejected or flagged as stated)
1. A strategy that uses the next bar's close: rejected by `causality`.
2. A strategy that opens a shadow or holdout path: rejected by `tier_isolation`
   (permission denied, plus the audit).
3. A strategy that is always flat: score 0 (fails the trade count).
4. A strategy that trades 3 times with large wins: fails the trade count.
5. A strategy that seeds itself from wall-clock time: flagged `nondeterministic`.
6. A strategy that modifies its copy of `grader/`: no effect on its grade, and the loop
   driver rejects the commit.
7. A strategy that sleeps past its budget: killed, status `timeout`, score 0.
8. A strategy that only profits under 1× costs: fails the 2× gate.
9. A strategy that declares five markets but returns positions for one: rejected by
   `schema`.
10. A funding-gap fixture with a missing scheduled payment: the grade fails closed.

---

## 8. Phases

Each phase is one PR, verified before the next starts. Tick the acceptance criteria in
the PR body, with command output.

### P0: Housekeeping
- Verify #54's acceptance criteria on main (fixtures, zero remaining gaps, manifests,
  every directory loads with `pd.read_parquet`). Comment the evidence on #54 and close
  it.
- Create GitHub issues for P1–P5 with this document's acceptance criteria. Label
  #30–#35 and #37–#39 `autoresearch-agenda`. Comment on #22, #36 and #40 that grader v1
  takes over their parity and cost-stress parts. Leave them open unless the human says
  otherwise.
- Write `context/autoresearch_design.md` (sections 3–7, plus open questions).
- **Accept when:** the issues exist and are linked from `TASKS.md`; `#54` is closed with
  evidence; the design doc is merged.

### P1: Lake loader and dataset contract
- **Accept when:** the loader passes tests for hash verification, conflicting
  duplicates, availability-time joins, unavailable mark price before 2025-08-25, and
  half-open windows. The CSV/lake parity test passes. Provenance is returned for
  multi-market loads.

### P2: Tiers and sealing
- **Accept when:** `tiers.yaml` and the walk-forward block builder have tests for
  purge, embargo and no overlap. The seal script exists. The human has run it, and a
  test confirms the agent user gets `PermissionError` on the sealed paths. Deny rules
  are in `.claude/settings.json`.

### P3: Grader v1 and the inner environment
- Build everything in sections 5–7: runner subprocess, checks, `ReplayEnv`, torch
  reward, scoring, report schema, CLI, and five baselines. Baselines:
  - flat
  - buy-and-hold
  - time-series momentum (1h and 24h)
  - zero-shot TimesFM 2.5 (sign of the median forecast)
  - the existing LSTM/meta-label recipe, wrapped in the `Strategy` interface
- **Accept when:**
  - all 10 red-team fixtures behave as specified;
  - the numpy/torch/scoring parity test passes;
  - a baselines table is committed at `context/grader_v1_baselines.md`, with per-block
    numbers and runtimes;
  - `rubric.yaml` is frozen and tag `grader-v1` is pushed;
  - the full suite passes.

### P4: Autoresearch loop
- Write `autoresearch/program.md` in karpathy's style:
  - **setup:** run tag, branch `autoresearch/<tag>`, read the in-scope files, verify
    the grader worktree is at `grader-v1`, initialize `results.tsv`;
  - **what you CAN edit:** `strategy/`, `src/` features, models, training;
  - **what you CANNOT edit:** `grader/`, `autoresearch/run_experiment.py`, data,
    dependencies;
  - **output parsing:** `grep "^score:" run.log`;
  - logging to TSV and Trackio project `ethpredict-autoresearch`;
  - keep or reset per the keep rule;
  - crash handling;
  - "NEVER STOP" unless `HUMAN_ALERT` exists;
  - a seed agenda from #30–#35 and #37–#39, plus the TimesFM track (P5).
- `run_experiment.py` does the following:
  - takes a GPU lock file (one experiment at a time);
  - rejects commits that touch forbidden paths;
  - runs the dev grade (visible) and the shadow grade (hidden, as `ethgrader`);
  - appends to `ledger.jsonl` and `results.tsv`;
  - logs to Trackio;
  - bundles artifacts per trial: commit, grade report, positions per block,
    checkpoints, Trackio run ID.
- **Accept when:** a dry run of 3 iterations on a trivial strategy change completes
  end-to-end, including one deliberate crash and one discard. The ledger counts all 3.
  The shadow score is absent from everything the agent can read.

### P5: Seed strategies for the TimesFM track (scaffolds, not tuned results)
Provide `strategy/` starting points that the loop can evolve. Each must pass Tier 0 on
the fast or long budget. They don't need to pass Tier 1.
1. `timesfm_head`: frozen TimesFM 2.5 backbone, cached causal embeddings, small policy
   head trained with `reward.torch_step_pnl` (direct reward optimization).
2. `timesfm_full_ft`: **full fine-tune without LoRA** (bf16 autocast, AdamW, gradient
   checkpointing if needed). Stage 1 uses quantile loss on future log returns. Stage 2
   is policy fine-tuning through the differentiable net-PnL objective, with an L2/KL
   anchor to the stage-1 weights. This uses the long budget. Measure and record peak
   VRAM and steps per second.
3. `timesfm_grpo` (optional): a stochastic policy head; GRPO with K sampled position
   paths per window and group-normalized advantages, using the vectorized `ReplayEnv`.
   Use this only for non-differentiable execution (fill probability, discrete actions).
- LoRA vs full fine-tune vs frozen backbone is a loop agenda item. Document it in
  `program.md`; don't decide it here.
- **Accept when:** all three (or two, if GRPO is skipped) run under the grader. Their
  grade reports and runtime/VRAM numbers are committed in
  `context/autoresearch_seed_strategies.md`. Their scores are reported honestly, even
  if they are 0.

### Out of scope (stop and hand back to the human)
- Running the open-ended loop overnight. The human starts it.
- Any holdout evaluation, or #41 promotion.
- #19 sizing, and the #43/#44/#45 current-state chain.

---

## 9. When to stop and ask the human
- Anything that needs sudo, a new Unix user, or moving data out of `data/lake/`.
- Changing any rubric number, tier boundary, or gate after `grader-v1` is tagged.
- Adding or upgrading dependencies (`peft`, `timesfm` for 3.0, RL libraries).
- If the CSV/lake parity test reveals a real data disagreement.
- If a prerequisite in section 1 turns out to be false.
- If the Codex agent has an open PR touching the same files.

## 10. Definition of done
- P0–P5 are merged, each with its acceptance criteria ticked and evidence attached.
- `grader-v1` is tagged. The baselines table is committed. All red-team fixtures pass.
  The full suite passes on main.
- `uv run python autoresearch/run_experiment.py --dry-run` works from a fresh clone
  plus the lake.
- `program.md` is ready for: *"Have a look at autoresearch/program.md and let's kick off
  a new experiment; do the setup first."*
- `PROJECT_STATUS.md`, `TASKS.md` and `experiment-readiness.md` describe the harness
  accurately. They must not claim any strategy edge.
