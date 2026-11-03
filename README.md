# Crypto LLM Decision Experiment v0.4

A paper-trading research harness for testing whether independent LLM analysts,
aggregated under a fixed 60-second protocol, produce a tradable edge in BTCUSD.

The system is deliberately narrow:

- **Paper trading only.** No private exchange API, API keys, or real orders.
- **Public market data only.** The shipped live adapter uses the GMO Coin crypto
  Public REST and Public WebSocket APIs. Market-data calls require no key.
- **BTCUSD is the internal symbol.** GMO Coin does not list a BTC/USD market.
  The live config maps internal `BTCUSD` to GMO's public `BTC` symbol, whose
  quotes and candles are BTC/JPY. The mapping is explicit in
  `market.api_symbol`.
- **Charts and technical inputs only.** Prompts forbid news, social media,
  fundamentals, order-book data, and external analyst opinions.
- **Fully auditable.** Prompt bodies, SHA-256 digests, input snapshots, LLM
  requests/responses, decisions, orders, trades, and performance are persisted
  to SQLite.

> This is an experiment tool, not financial advice or a production trading
> system. LLM confidences are not calibrated.

## Contents

- [Quick start](#quick-start)
- [Experiment design](#experiment-design)
- [Strategies A / B / C](#strategies-a--b--c)
- [Configuration](#configuration)
- [Live setup](#live-setup)
- [CLI reference](#cli-reference)
- [Metrics](#metrics)
- [Replay semantics](#replay-semantics)
- [Data and audit model](#data-and-audit-model)
- [Testing](#testing)
- [Limitations](#limitations)

## Quick start

Requirements: Python 3.12+, SQLite (bundled with Python), and a POSIX shell.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'

# Validate every shipped configuration.
for cfg in config/offline.yaml config/smoke.yaml config/live.yaml; do
  .venv/bin/fx-experiment config validate -c "$cfg"
done

# Fast synthetic + fake-provider verification (about 15 seconds).
.venv/bin/fx-experiment experiment run -c config/smoke.yaml --duration 14

# Metrics for the newest run.
.venv/bin/fx-experiment results summary -c config/smoke.yaml
```

`config/offline.yaml` uses the same synthetic and fake providers with a
realistic 60-second horizon. `config/live.yaml` is the template for GMO public
crypto market data plus real OpenAI-compatible and System One endpoints.

## Experiment design

Every prediction session follows one fixed sequence:

1. The scheduler wakes at a boundary (every 60 seconds in the offline/live
   configurations) and captures a **fixed snapshot** at `prediction_origin`.
   The snapshot contains the quote at or before the origin, the last closed
   1-minute candles, recent ticks, and deterministic indicators.
2. The target is fixed at `origin + 60s`. Later data never changes the input
   snapshot.
3. All enabled agents run **in parallel** against the same snapshot. Each agent
   uses the same chat model, but its own external Markdown prompt. Agents never
   see each other's output.
4. Deterministic code computes direction, expected return, confidence,
   volatility, agreement, and effective diversity from the valid agent answers.
   `NEUTRAL` agents contribute zero directional return.
5. A separate same-model aggregator call receives the deterministic aggregates
   and the agent answers. It writes only evidence/conflict/uncertainty text;
   all numeric fields are overwritten by the deterministic result.
6. Sessions are processed in **FIFO order**. A delayed session is never
   dropped: it is still stored and evaluated, marked `EXPIRED` when inference
   finishes after its target, and is never tradable.
7. A lightweight decision loop evaluates accounts A, B, and C independently.
   The default interval is 500 ms. Prediction validity, LLM confidence, and
   execution confidence are separate values; deterministic risk gates always
   override an LLM or System One opinion.

Default trading assumptions:

| Setting | Default |
| --- | --- |
| Initial capital per account | ¥1,000,000 |
| Units per signal | 100 |
| Contract size | 0.0001 BTC per unit |
| Position size per signal | 0.01 BTC |
| Max open positions | 1 |
| Max leverage | 10x |
| Commission | 0 bps (config value; GMO taker fees are not deducted automatically) |
| Slippage | 0.1 price unit per side |
| Max spread for entries | 1,000 price units live / 10 synthetic |
| Daily loss stop | 2% |
| Close at prediction target | yes |

For BTC/JPY, one price unit is 1 JPY (GMO's tick size). The legacy schema still
calls this `pip_size`; BTCUSD configs set it to `1.0`. The broker marks longs at
the bid and shorts at the ask. Entry and exit spread, slippage, and commission
are recorded separately in `virtual_orders` and `trade_results`.

## Strategies A / B / C

| Account | Behaviour |
| --- | --- |
| **A — follow** | Trades in the aggregated prediction direction. |
| **B — fade** | Trades against the aggregated prediction direction. |
| **C — adaptive** | Asks System One for a typed target position, prediction validity score, and execution-quality answer, then applies the same deterministic gates. |

A and B hold an existing position while the same prediction remains active and
the target is unchanged. A new session replaces a stale position. C falls back
to `FLAT` (configurable to `hold`) when System One is missing, stale, disabled,
or returns an error.

System One is called through `POST /v1/systemone` with:

```json
{
  "model": "decision-model",
  "state": {"prediction": {}, "market": {}, "features": {}, "position": {}, "costs": {}, "timing": {}, "account": {}, "risk": {}},
  "questions": {
    "target_position": {"type": "choice", "instructions": "...", "criteria": {}},
    "prediction_validity": {"type": "score", "instructions": "...", "criteria": []},
    "execution_quality": {"type": "noul", "instructions": "...", "criteria": {}}
  }
}
```

The expected response is `{"answers": {...}, "usage": {...}}`. System One may
use a different base URL, model, and API-key environment variable from the chat
model. Its probabilities are advisory only and are not treated as calibrated.

## Configuration

All timestamps are UTC nanoseconds in storage. Prices and money are stored as
decimal strings. YAML is validated with Pydantic and unknown keys are rejected.

Key files:

| Path | Purpose |
| --- | --- |
| `config/smoke.yaml` | 5s horizon, synthetic BTCUSD, fake providers, 8 agents. |
| `config/offline.yaml` | 60s horizon, synthetic BTCUSD, fake providers. |
| `config/live.yaml` | GMO crypto public BTC data + real chat/System One endpoints. |
| `config/agents/_common.md` | Shared hard rules and output contract. |
| `config/agents/*.md` | Eight independent analyst lenses. |
| `config/agents/aggregator.md` | Aggregator-only synthesis instructions. |
| `config/decisions/adaptive_systemone.yaml` | Typed System One questions. |

The live market block contains both names:

```yaml
market:
  provider: gmo_crypto
  symbol: BTCUSD        # internal name in quotes, candles, and SQLite
  api_symbol: BTC       # GMO public API symbol (BTC/JPY)
  rest_url: https://api.coin.z.com/public
  ws_url: wss://api.coin.z.com/ws/public/v1
```

`api_symbol` is required for `provider: gmo_crypto`. Configuration is hashed
canonically at run start. Runtime-only paths are excluded from the hash. Prompt
content and hashes are persisted per run, so a later edit cannot silently change
the meaning of an existing run.

For a custom variant, copy a config and change `run.name`, `run.variant`,
`run.seed`, agent prompts, and/or trading modes. Keep `prompts.common` relative
to the config directory or use an absolute path.

## Live setup

The live adapter uses:

- REST base: `https://api.coin.z.com/public`
- WebSocket: `wss://api.coin.z.com/ws/public/v1`
- Ticker subscription: `{"command": "subscribe", "channel": "ticker", "symbol": "BTC"}`

GMO's documentation overview lists the WebSocket base as
`wss://api.coin.z.com/ws/public`, while its own request examples use the
versioned `/v1` endpoint. As of this migration the unversioned URL returns HTTP
404, so the config uses `/v1`.

GMO limits subscribe/unsubscribe control messages to roughly one request per
second per IP. The adapter deduplicates subscriptions and enforces
`market.ws_control_min_interval_s` (default `1.0`). The WebSocket client answers
server pings automatically; reconnects use bounded exponential backoff.

Crypto klines use a single OHLC series:

```text
GET /public/v1/klines?symbol=BTC&interval=1min&date=YYYYMMDD
```

There is no `priceType` parameter and no BID/ASK merge. The adapter records the
OHLC values directly; exchange volume is returned by GMO but is not persisted in
the v0.4 candle schema.

To go live:

1. Copy `config/live.yaml` and set `llm.base_url`, `llm.model`,
   `decision.base_url`, and `decision.model` for your local servers.
2. Export `LLM_API_KEY` and `SYSTEMONE_API_KEY` only if the servers require
   bearer authentication. The configuration stores environment-variable names,
   never secret values.
3. Validate the config:
   `.venv/bin/fx-experiment config validate -c config/live.yaml`
4. Check public data (no key required):
   `.venv/bin/fx-experiment market check -c config/live.yaml`
5. Start a short run first:
   `.venv/bin/fx-experiment experiment run -c config/live.yaml --duration 300`

The harness is read-only against GMO. It does not implement private order
endpoints.

## CLI reference

```text
fx-experiment config validate|show
fx-experiment market check|ticker
fx-experiment agents list|show
fx-experiment decision questions|test
fx-experiment experiment run|start|stop|status
fx-experiment portfolio show
fx-experiment results summary|predictions|trades|decisions|agreement|export|compare
fx-experiment replay run|list
fx-experiment db info|prune|vacuum
```

Common options:

- `-c/--config PATH`: YAML configuration (default `config/offline.yaml`).
- `--run-id ID`: select an existing run where supported.
- `--json`: machine-readable `results summary`.
- `--duration S`: stop after N seconds.
- `--latency recorded|zero`: replay timing mode.

Examples:

```bash
# Detached process with a status file under var/run/.
.venv/bin/fx-experiment experiment start -c config/live.yaml --duration 3600
.venv/bin/fx-experiment experiment status -c config/live.yaml
.venv/bin/fx-experiment experiment stop -c config/live.yaml

# Inspect results.
.venv/bin/fx-experiment results trades -c config/live.yaml
.venv/bin/fx-experiment results compare -c config/live.yaml --limit 5
.venv/bin/fx-experiment results export -c config/live.yaml \
  --what trades --format csv --path var/reports/trades.csv

# Replay decisions and paper trades from a recorded run.
.venv/bin/fx-experiment replay run -c config/live.yaml \
  --source-run-id <run-id> --latency zero
```

## Metrics

`results summary` reports:

- Session counts, queue-wait percentiles, and end-to-end inference latency.
- Prediction status counts, aggregator latency, and prediction latency.
- Prediction accuracy / MAE / range error at 0, 10, 30, and 60 seconds.
- Per-agent direction accuracy and MAE.
- Mean agreement and effective agent count.
- LLM and System One call counts and latency percentiles.
- Per-strategy trades, gross/net PnL, costs, win rate, drawdown, final equity.
- Decision reason mix and data-quality counts.

Caveats:

- Accuracy is measured on a mid-price basis from the fixed origin snapshot.
- `NEUTRAL` accuracy uses `prediction.neutral_accuracy_threshold`.
- LLM confidence and System One probabilities are not calibrated. Do not treat
  them as probabilities without an out-of-sample calibration study.
- A smoke run proves plumbing, not profitability.

## Replay semantics

Replay re-runs **decisions and paper trades** against recorded predictions,
quotes, and ticks. It does not call the LLM again, because sampling is
nondeterministic and a replay is meant to isolate execution logic.

- `--latency recorded`: apply the recorded availability/latency offsets.
- `--latency zero`: make each prediction available immediately at its origin.

Re-inference requires a new experiment run. Replay runs are stored in
`replay_runs` and linked to their source run.

## Data and audit model

SQLite uses WAL mode with one writer connection behind a lock. High-volume
tables can be pruned while predictions, trades, and lineage are retained.

Main tables:

`experiment_runs`, `prompt_versions`, `prediction_inputs`, `agent_sessions`,
`agent_predictions`, `agent_agreement`, `aggregated_predictions`, `llm_calls`,
`systemone_calls`, `decision_logs`, `market_ticks`, `market_candles`,
`virtual_accounts`, `virtual_positions`, `virtual_orders`, `trade_results`,
`performance_snapshots`, `prediction_evaluations`, `data_quality_events`,
`system_snapshots`, `events`, `replay_runs`.

Every order and trade keeps `prediction_id` and `decision_id` lineage where
applicable. Expired predictions remain queryable but cannot produce new trades.

## Testing

```bash
.venv/bin/pytest
.venv/bin/pytest -m slow        # full synthetic end-to-end run
```

The suite covers configuration, models, indicators, storage, broker
accounting, decision gates, System One handling, prediction pipeline, GMO
crypto contract parsing, evaluation, CLI commands, and an end-to-end
synthetic/fake run. Live GMO and LM Studio endpoints are not reachable from
every environment; contract behavior is covered with mocked transports, and
`config/live.yaml` is validated offline.

## Limitations

- **BTCUSD is an internal label only.** GMO Coin's public crypto API lists BTC
  as a BTC/JPY market (`BTC`), not a BTC/USD market. The adapter maps the
  internal `BTCUSD` symbol to GMO `BTC`; no USD conversion is performed.
- GMO's unversioned WebSocket base (`/ws/public`) returned HTTP 404 during
  verification. The shipped config uses `/ws/public/v1`, matching GMO's request
  examples.
- In the development environment the versioned WebSocket connected but did not
  deliver ticker frames, while REST ticker and kline requests succeeded. Verify
  WebSocket delivery from the target host before a long live run.
- GMO crypto kline volume is not persisted; `tick_count` reflects observed
  quotes, not exchange volume.
- The broker is a conservative paper model, not an exchange simulator. It does
  not model queue position, partial fills, financing, maker/taker rebates, or
  market impact.
- `System One` is assumed to implement the documented typed question/response
  contract; the client validates shape but does not calibrate its answers.
