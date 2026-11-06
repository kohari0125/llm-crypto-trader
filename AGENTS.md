# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository.
Read this before editing. When this file and `README.md`/`TODO.md` disagree,
**trust the code and `config.py`** — the docs describe an earlier design.

## What this is

`fx_experiment` is an async (asyncio) **crypto/FX LLM decision-experiment
toolkit**. It streams market data, asks one or more LLM "analysts" for short-
horizon directional predictions, aggregates them, runs a System One decision
model, evaluates realized outcomes, and paper-trades the results.

- **No live broker and no live order routing anywhere.** The trading layer is a
  simulated paper broker. Nothing here places real orders.
- Determinism and auditability are first-class: every prompt, model output,
  decision, and trade is persisted to SQLite with hashes.

## Environment

- **Python 3.12**, virtualenv in `.venv/`. The package is installed editable;
  import it as `fx_experiment` and invoke the CLI as `fx-experiment`.
  Always use `.venv/bin/python` / `.venv/bin/pytest` / `.venv/bin/fx-experiment`
  so you hit the right interpreter.
- **No numpy, no pandas.** Math (Ridge regression, indicators, returns) is pure
  Python + `decimal`/`statistics`. Do not add a numeric dependency without
  asking.
- **Git repository on branch `main`** with no remote configured. Commit freely on
  `main`; **do not `git push`** (there is no remote) and do not add one without
  asking. `.gitignore` excludes `.venv/`, `var/` (runtime DBs/logs), and caches —
  keep it that way.
- **`ruff` is configured in `pyproject.toml` (line-length 110) but NOT installed
  in `.venv`.** Lint is not runnable here; rely on `python -m py_compile` and
  the test suite instead.
- **The `sqlite3` CLI is available** (`/usr/bin/sqlite3`, 3.45.1). Use it to
  inspect runtime databases under `var/` directly; open read-only while a run
  is live (e.g. `sqlite3 -readonly var/fx_experiment.sqlite3`).
- LLM endpoints default to a local LM Studio server
  (`http://REMOVED:1234/v1`) and are **faked in tests**
  (`provider: fake` / `fake_systemone`), so tests never need a real model.

## Running the tests

```bash
# full suite (≈55–65s)
.venv/bin/python -m pytest

# a single file / test
.venv/bin/python -m pytest tests/test_decision.py
.venv/bin/python -m pytest tests/test_repro.py::test_strong_signal_opens_long
```

- **`asyncio_mode = "auto"`** (set in `pyproject.toml`). You do **not** need
  `@pytest.mark.asyncio` on `async def` tests.
- **Baseline ≈ 147–149 passed.** Two tests
  (`tests/test_systemone_integration.py`) **skip when the local LM Studio
  server is unreachable**, so the count fluctuates with the network. A red
  "failure" on exactly those two, with everything else green, is an
  environment issue, not a code regression.
- Tests share a **`USD_JPY @ 150.00`** fixture (see `tests/conftest.py`); they
  do **not** run the BTCUSD/DOGE scales of the shipped configs.

## Architecture — the two pipelines (biggest gotcha)

`service.py` picks the active prediction pipeline from
`config.prediction.pipeline_mode`:

| `pipeline_mode` | Class | Analyst pool used |
|-----------------|-------|-------------------|
| `"legacy"` **(default)** | `PredictionPipeline` (`prediction.py`) | `config.agents` (`enabled_agents`) |
| `"refreshed"` | `RolePipeline` (`role_pipeline.py`) | `config.roles` (`enabled_roles`) → the 8 `R1`–`R8` roles |

Consequences that are easy to get wrong:

- There are **two prompt directories**: `config/agents/*.md` (legacy analysts)
  and `config/roles/R*.md` (the R1–R8 roles). Both are loaded by
  `PromptRegistry` (`prompts.py`) and persisted per run.
- A config with `pipeline_mode: refreshed` **uses the roles, not the `agents:`
  list** — even if the YAML also lists `agents`. (e.g.
  `config/live-doge-x8-One-d1.yaml` sets `pipeline_mode: refreshed`; its
  `agents:` block is not what the roles pipeline calls.)
- In the refreshed pipeline the `R1`–`R8` roles are answered by the **System One
  endpoint** (`decision.base_url` / `decision.model`, via
  `SystemOneClient.ask_role`) from per-role minimal snapshots (`roles[].fields`);
  the **chat model** (`llm.*`) is used for the integration call that returns the
  final `BUY`/`SELL`/`HOLD` and for the LLM post-evaluation judge
  (`post_evaluation.py`). `aggressiveness.level` only changes how readily roles
  and the integration call `UP`/`DOWN` vs `NEUTRAL`/`HOLD`, never the trading
  gates. The 6-hour ETH long run (`config/live-eth-x8-One-d1-trade.yaml`: 30 s
  interval, 180 s horizon) used this pipeline.
- Config validation (`config.py:_validate_agents`) only requires **at least
  one** of agents/roles enabled, and `enabled_roles` defaults to the 8 built-in
  roles. In tests, `conftest.py` force-enables all 8 roles regardless of the
  YAML, so `RolePipeline` tests always see R1–R8.

The decision gate order in `decision.py:DecisionEngine.assess` (first match
wins): `TRADING_DISABLED` → `DATA_RELIABILITY_VETO` → `SPREAD_LIMIT` →
`LLM_HOLD` → require `edge_return > 0` → require
`execution_confidence >= min_execution_confidence` → `OPEN_*`.

## Config schema (pydantic, `extra="forbid"`)

`ExperimentConfig` sections (all in `config.py`, all reject unknown keys):
`run`, `time`, `market`, `llm`, `prompts`, `aggregator`, `aggressiveness`,
`decision`, `role_weight`, `trading`, `prediction`, `storage`, `logging`,
`agents`, `roles`.

Because `extra="forbid"` is set, **a typo or stale key in a YAML raises
`ConfigError`** at load — not a silent ignore. Key fields to remember:

- `market.provider`: `gmo_fx` | `gmo_crypto` | `synthetic`.
  `gmo_crypto` **requires** `market.api_symbol` (GMO lists BTC/JPY as `BTC`;
  the internal `symbol` like `BTCUSD`/`DOGE` is a separate experiment name).
- `decision.estimator`: `disabled` (default) | `zero` | `historical_mean` |
  `ridge`. `disabled` = `DisabledEstimator` (no learned edge, safe default).
- `decision.trading_enabled`: **default `False`** → all decisions become
  `TRADING_DISABLED`/HOLD. This is the master paper-trading kill-switch.
- `time.prediction_horizon_s` (default 60.0): the fixed forward horizon `H`
  used for `target_ns = origin_ns + H`. The ETH long-run config pairs
  `prediction_interval_s: 30` with `prediction_horizon_s: 180`.
- `storage.path` / `logging.dir` are resolved relative to the project dir and
  land under `var/`.

## Safety invariants — do not break these

1. **No live trading.** `decision.trading_enabled` defaults to `False` and the
   broker is always simulated. Only the paper-trading trial configs
   (`config/*-trade.yaml`, `config/replay-eth-*.yaml`) set it to `True`; every
   other shipped config keeps it off. Never flip a config to `True` "to make it
   work" and never add a real broker.
2. **`DisabledEstimator` is the safe estimator default.** Enabling `ridge`
   (or any learned estimator) is an evaluation choice, not a default. Only the
   paper-trading trial configs enable `ridge` (the 6-hour ETH long run is one);
   do not carry that into other shipped configs.
3. **Test-only overrides live in `tests/conftest.py`** and must NOT leak into
   shipped configs: `decision.min_real_fraction=0.0`, `USD_JPY@150`, tiny
   horizons (and `decision.trading_enabled=True` outside the deliberate
   paper-trading trial configs). These exist so tests exercise the
   trading/data-quality paths offline.
4. Data-reliability gate: decisions require a minimum fraction of **real**
   (non-synthetic) recent samples (`min_real_fraction`, default 0.5) and veto
   on stale/spread. Keep synthetic data from silently passing as real.

## CLI (`fx-experiment`)

```bash
.venv/bin/fx-experiment config validate -c config/smoke.yaml
.venv/bin/fx-experiment config show     -c config/smoke.yaml
.venv/bin/fx-experiment experiment run  -c config/smoke.yaml --duration 30
.venv/bin/fx-experiment experiment status
.venv/bin/fx-experiment results summary --run-id <id>   # + predictions/trades/decisions/agreement/export/compare
.venv/bin/fx-experiment db info|prune|vacuum
```

`smoke.yaml` (synthetic + fake LLM) is the safe offline config to exercise the
full loop quickly. `offline.yaml` is the CLI default. `live-*.yaml` need the
real GMO endpoints + a reachable LLM; the `*-trade.yaml` variants are the
paper-trading trials (e.g. `live-eth-x8-One-d1-trade.yaml`, used for the 6-hour
ETH long run).

## Module map (`src/fx_experiment/`)

- `config.py` — pydantic schema + `load_config` (path resolution, file checks, hashing).
- `service.py` — `ExperimentService` orchestrator; selects pipeline by `pipeline_mode`.
- `prediction.py` — legacy `PredictionPipeline` (agents).
- `role_pipeline.py` — refreshed `RolePipeline` (roles R1–R8) + estimator refit.
- `aggressiveness.py` — vol/spread-normalized UP/DOWN vs NEUTRAL/HOLD policy;
  `post_evaluation.py` — LLM judge of role signals (`role_signal_evaluations`).
- `aggregation.py` — hybrid role/agent probability aggregation.
- `decision.py` — `DecisionEngine` + gate cascade + `PredictionContext`.
- `estimators.py` — expected-return estimators + `EstimationValidator`.
- `market/` — `synthetic.py` (tests/offline), `gmo_crypto.py` (current live),
  `gmo_fx.py` (legacy), `base.py`.
- `broker.py` — paper-trading broker; `evaluation.py` — outcome metrics.
- `storage.py` — SQLite `Database` (large); `audit.py` — weight/estimation audit.
- `llm.py` / `systemone.py` / `replay.py` / `cli.py` — clients, replay, Typer CLI.
- `models.py` — core dataclasses + output schemas; `indicators.py` — feature math.

## Before you call it done

- Run `.venv/bin/python -m pytest` (or the relevant subset) — it must be green
  (the 2 network-dependent skips are acceptable).
- `python -m py_compile` the files you touched.
- Confirm you did not enable trading or a learned estimator in a shipped config
  outside the paper-trading trial configs.
