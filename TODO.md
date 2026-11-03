# Crypto LLM Decision Experiment — Implementation TODO

Status: COMPLETE for the v0.4 BTCUSD migration and offline/smoke scope.
GMO public REST ticker/status/klines were verified live. The versioned public
WebSocket connected from this environment but delivered no ticker frames; live
LLM/System One endpoints remain unreachable from here.

## Migration scope

- [x] Switch market endpoints from GMO FX to GMO crypto Public API
  (`https://api.coin.z.com/public`,
  `wss://api.coin.z.com/ws/public/v1`)
- [x] Switch the experiment symbol from `USD_JPY` to internal `BTCUSD`
- [x] Explicitly map internal `BTCUSD` to GMO public symbol `BTC` via
      `market.api_symbol` (GMO lists BTC/JPY as `BTC`; no BTC/USD market)
- [x] Replace BID/ASK kline merge with the crypto single OHLC kline series
- [x] Remove `priceType` from kline requests
- [x] Update configs, prompts, tests, README, and TODO for crypto

## Foundations

- [x] Repository inspection and runtime/dependency check (Python 3.12)
- [x] Project scaffold (`pyproject.toml`, package layout, editable install)
- [x] Config schema + validation + sample YAML (`smoke`, `offline`, `live`)
- [x] English prompt files for 8 roles + aggregator + System One questions
- [x] SQLite schema/storage layer (WAL, single-writer lock, canonical config hash)

## Market data

- [x] Market adapter interface
- [x] GMO crypto Public REST + WebSocket adapter
  (`gmo_crypto.py`, provider `gmo_crypto`)
- [x] REST ticker/status/klines contract
- [x] WebSocket ticker subscribe/unsubscribe dedupe and 1 request/second/IP limit
- [x] Internal-to-GMO symbol mapping (`BTCUSD` -> `BTC`)
- [x] Synthetic BTC-like market adapter for offline runs/tests
- [x] Quote validation, anomaly recording, reconnect/backoff, staleness detection
- [x] 1-minute candle builder + GMO crypto kline bootstrap
- [x] Technical indicators and fixed input snapshot

## LLM prediction pipeline

- [x] OpenAI-compatible chat client + deterministic Fake chat client
- [x] Prompt registry with SHA-256 and immutable per-run prompt snapshot
- [x] Parallel agent execution with timeouts, one retry, and schema validation
- [x] Deterministic aggregation + separate same-model LLM aggregator synthesis
- [x] FIFO session queue, origin/available/target timestamps, expiry without drop
- [x] Full audit persistence (prompts, raw responses, latency, errors, usage)

## Decision + trading

- [x] System One (`POST /v1/systemone`) client + Fake decision model
- [x] Lightweight decision loop (default 500 ms)
- [x] A follow / B fade / C adaptive (System One) strategies
- [x] Paper broker with spread, slippage, commission, independent accounts
- [x] Fractional crypto exposure via `trading.contract_size`
      (100 units x 0.0001 BTC = 0.01 BTC per signal)
- [x] Risk gates: spread, quote age, leverage, daily loss, expiry, remaining time
- [x] Position/order/trade/performance persistence and prediction/decision lineage

## Evaluation + operations

- [x] Prediction evaluation at 0/10/30/60s
- [x] Prediction, agent, trading and system metrics
- [x] Agent agreement / effective diversity
- [x] CLI: config, market, agents, decision, experiment, portfolio, results, db
- [x] Detached start/stop/status with PID/status file and heartbeat
- [x] Replay with recorded/zero latency (decision/trade replay only)
- [x] Export CSV/JSONL
- [x] Retention/prune, VACUUM, graceful shutdown, flatten-on-stop

## Verification

- [x] Unit tests: indicators, config, models, storage, broker, decision, pipeline,
      evaluation, GMO crypto contract, CLI
- [x] End-to-end offline test with synthetic market + fake LLM/System One
- [x] CLI smoke tests
- [x] Live GMO crypto Public REST contract check
      (`/v1/status`, `/v1/ticker?symbol=BTC`,
      `/v1/klines?symbol=BTC&interval=1min`)
- [x] Live GMO crypto Public WebSocket connection check (connected to `/v1`;
      ticker frames unavailable from this environment)
- [x] README with setup, run, metrics, experiment design, limitations

## Verification evidence

Last verified: 2026-11-01 (Asia/Tokyo)

```text
$ .venv/bin/pytest
70 passed in 30.48s

$ .venv/bin/fx-experiment config validate -c config/live.yaml
OK .../config/live.yaml
provider=gmo_crypto symbol=BTCUSD api_symbol=BTC

$ .venv/bin/fx-experiment config validate -c config/offline.yaml
OK .../config/offline.yaml

$ .venv/bin/fx-experiment config validate -c config/smoke.yaml
OK .../config/smoke.yaml

$ .venv/bin/fx-experiment market check -c config/live.yaml --history 5 --wait 2
provider: gmo_crypto symbol: BTCUSD
gmo api symbol: BTC
status: OPEN
ticker: bid=12264829 ask=12264830 mid=12264829.5 spread=1.00 unit
source=gmo_rest_ticker
history: 5 candles

$ .venv/bin/fx-experiment experiment run -c config/smoke.yaml \
    --duration 14 --run-id run_btc_smoke_1
starting run run_btc_smoke_1 (fx-llm-smoke)
run finished: run_btc_smoke_1

$ .venv/bin/fx-experiment results summary -c config/smoke.yaml \
    --run-id run_btc_smoke_1
status=COMPLETED market=synthetic symbol=BTCUSD
Sessions: COMPLETED=3
Predictions: {'ACTIVE': 1, 'EXPIRED': 2}
Trading: A/B/C each recorded 3 trades and independent PnL

$ .venv/bin/fx-experiment replay run -c config/smoke.yaml \
    --source-run-id run_btc_smoke_1 --latency zero
replay complete: replay_7550ec14f65e450c8cea7fad9e33fb9a
trades: 3
```

## Known blockers / follow-ups

- GMO's documentation overview lists `wss://api.coin.z.com/ws/public`, but that
  exact URL returned HTTP 404. The shipped config uses the versioned endpoint
  `wss://api.coin.z.com/ws/public/v1` from GMO's request examples.
- The versioned WebSocket connected from this environment but delivered no
  ticker frames. REST ticker/status/klines work. Verify WS delivery from the
  target host before a long live run; if WS remains silent, add a REST ticker
  polling fallback.
- The configured LM Studio host (`REMOVED:1234`) was unreachable from
  this environment. Run `market check` and a short live experiment from the
  target host.
- `BTCUSD` is an internal label. GMO's `BTC` market is BTC/JPY, so no USD
  conversion occurs in quotes, PnL, or account balances.
- System One answers are advisory and uncalibrated; deterministic risk gates
  remain authoritative.
