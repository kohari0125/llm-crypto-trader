from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from .config import ConfigError, ExperimentConfig, load_config
from .evaluation import Evaluator
from .models import now_ns
from .prompts import PromptRegistry
from .replay import ReplayEngine
from .storage import Database, new_id
from .systemone import SystemOneRequest, make_systemone_client

app = typer.Typer(no_args_is_help=True, help="Crypto LLM decision experiment toolkit.")
config_app = typer.Typer(no_args_is_help=True, help="Validate and inspect configuration.")
market_app = typer.Typer(no_args_is_help=True, help="Inspect public market data.")
agents_app = typer.Typer(no_args_is_help=True, help="Inspect agent prompts.")
decision_app = typer.Typer(no_args_is_help=True, help="Inspect and test System One questions.")
experiment_app = typer.Typer(no_args_is_help=True, help="Run, start, stop, and inspect experiments.")
portfolio_app = typer.Typer(no_args_is_help=True, help="Inspect paper-trading accounts.")
results_app = typer.Typer(no_args_is_help=True, help="Metrics, tables, comparisons, and exports.")
replay_app = typer.Typer(no_args_is_help=True, help="Replay recorded decisions and trades.")
models_app = typer.Typer(no_args_is_help=True, help="Test System One models against snapshots.")
db_app = typer.Typer(no_args_is_help=True, help="Database maintenance.")

app.add_typer(config_app, name="config")
app.add_typer(market_app, name="market")
app.add_typer(agents_app, name="agents")
app.add_typer(decision_app, name="decision")
app.add_typer(experiment_app, name="experiment")
app.add_typer(portfolio_app, name="portfolio")
app.add_typer(results_app, name="results")
app.add_typer(replay_app, name="replay")
app.add_typer(models_app, name="models")
app.add_typer(db_app, name="db")

console = Console()
DEFAULT_CONFIG = "config/offline.yaml"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _load(path: str) -> ExperimentConfig:
    try:
        return load_config(path)
    except ConfigError as exc:
        typer.echo(f"configuration error: {exc}", err=True)
        raise typer.Exit(1) from exc


def _db(config: ExperimentConfig) -> Database:
    return Database(config.db_path())


def _run_id(db: Database, run_id: str | None) -> str:
    if run_id:
        row = db.get_run(run_id)
    else:
        row = db.latest_run()
    if not row:
        typer.echo("no experiment run found", err=True)
        raise typer.Exit(1)
    return str(row["id"])


def _status_path(config: ExperimentConfig) -> Path:
    base = (config.project_dir or Path.cwd()) / "var" / "run"
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{config.config_path.stem if config.config_path else config.run.name}.json"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read_status_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _tail(path: Path, lines: int = 20) -> str:
    if not path.is_file():
        return ""
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _table(title: str, columns: list[str], rows: list[list[Any]]) -> Table:
    table = Table(title=title, show_lines=False)
    for column in columns:
        table.add_column(column)
    for row in rows:
        table.add_row(*[str(v) for v in row])
    return table


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #

@config_app.command("validate")
def config_validate(config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c")) -> None:
    """Validate YAML, prompt files, question files, and path resolution."""
    cfg = _load(config)
    registry = PromptRegistry.load(cfg)
    console.print(f"[bold green]OK[/bold green] {cfg.config_path}")
    console.print(f"run: {cfg.run.name} variant={cfg.run.variant} replicate={cfg.run.replicate}")
    console.print(f"agents: {', '.join(a.id for a in cfg.enabled_agents)}")
    console.print(f"config hash: {cfg.config_hash()}")
    console.print(f"database: {cfg.db_path()}")
    console.print(f"logs: {cfg.log_dir_path()}")
    console.print(
        "prompt hashes: "
        + ", ".join(f"{role}={digest[:10]}" for role, digest in registry.hashes.items())
    )


@config_app.command("show")
def config_show(config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c")) -> None:
    """Print the redacted effective configuration as JSON."""
    cfg = _load(config)
    typer.echo(json.dumps(cfg.redacted_dump(), indent=2, ensure_ascii=False, default=str))


# --------------------------------------------------------------------------- #
# Market
# --------------------------------------------------------------------------- #

async def _market_probe(config_path: str, history_limit: int, wait_quote_s: float) -> dict[str, Any]:
    cfg = load_config(config_path)
    from .market import make_market_adapter

    market = make_market_adapter(cfg)
    received: list[Any] = []

    async def on_quote(quote: Any) -> None:
        received.append(quote)

    market.on_quote = on_quote
    out: dict[str, Any] = {
        "provider": cfg.market.provider,
        "symbol": cfg.market.symbol,
        "api_symbol": cfg.market.api_symbol or cfg.market.symbol,
    }
    try:
        await market.connect()
        await market.subscribe(cfg.market.symbol)
        try:
            out["status"] = await market.get_market_status(cfg.market.symbol)
        except Exception as exc:
            out["status_error"] = f"{type(exc).__name__}: {exc}"
        deadline = time.monotonic() + wait_quote_s
        while not received and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        if received:
            quote = received[-1]
            out["ticker"] = {
                "bid": str(quote.bid),
                "ask": str(quote.ask),
                "mid": str(quote.mid),
                "spread_pips": quote.spread_pips(cfg.market.pip_size),
                "market_ts_ns": quote.market_ts_ns,
                "received_ts_ns": quote.received_ts_ns,
                "status": quote.status,
                "source": quote.source,
            }
        else:
            try:
                quote = await market.get_latest_quote(cfg.market.symbol)
            except Exception as exc:
                quote = None
                out["ticker_error"] = f"{type(exc).__name__}: {exc}"
            if quote is not None:
                out["ticker"] = {
                    "bid": str(quote.bid),
                    "ask": str(quote.ask),
                    "mid": str(quote.mid),
                    "spread_pips": quote.spread_pips(cfg.market.pip_size),
                    "market_ts_ns": quote.market_ts_ns,
                    "status": quote.status,
                    "source": quote.source,
                }
        try:
            candles = await market.get_historical_data(
                cfg.market.symbol, cfg.time.candle_interval_s, history_limit
            )
            out["history"] = [
                {
                    "open_time_ns": c.open_time_ns,
                    "open": str(c.open),
                    "high": str(c.high),
                    "low": str(c.low),
                    "close": str(c.close),
                    "complete": c.complete,
                }
                for c in candles[-history_limit:]
            ]
        except Exception as exc:
            out["history_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            await market.disconnect()
        except Exception:
            pass
    return out


@market_app.command("check")
def market_check(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    history_limit: int = typer.Option(5, "--history", "-n"),
    wait_s: float = typer.Option(2.0, "--wait", help="Seconds to wait for a WebSocket quote."),
    json_output: bool = typer.Option(False, "--json", help="Print raw JSON."),
) -> None:
    """Check public market status, ticker, and historical candles."""
    try:
        out = asyncio.run(_market_probe(config, history_limit, wait_s))
    except Exception as exc:
        typer.echo(f"market check failed: {type(exc).__name__}: {exc}", err=True)
        raise typer.Exit(1) from exc
    if json_output:
        typer.echo(json.dumps(out, indent=2, ensure_ascii=False, default=str))
        return
    console.print(f"provider: {out.get('provider')} symbol: {out.get('symbol')}")
    console.print(f"gmo api symbol: {out.get('api_symbol')}")
    console.print(f"status: {out.get('status', out.get('status_error', '-'))}")
    ticker = out.get("ticker")
    if ticker:
        console.print(
            f"ticker: bid={ticker['bid']} ask={ticker['ask']} mid={ticker['mid']} "
            f"spread={ticker['spread_pips']:.2f} unit source={ticker['source']}"
        )
    else:
        console.print(f"ticker: {out.get('ticker_error', 'unavailable')}")
    history = out.get("history") or []
    if history:
        table = _table(
            "Historical candles",
            ["open_time_ns", "open", "high", "low", "close"],
            [[c["open_time_ns"], c["open"], c["high"], c["low"], c["close"]] for c in history],
        )
        console.print(table)
    else:
        console.print(f"history: {out.get('history_error', 'unavailable')}")


@market_app.command("ticker")
def market_ticker(config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c")) -> None:
    """Print one latest public ticker."""
    market_check(config=config, history_limit=1, wait_s=1.0, json_output=False)


# --------------------------------------------------------------------------- #
# Agents / prompts
# --------------------------------------------------------------------------- #

@agents_app.command("list")
def agents_list(config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c")) -> None:
    """List enabled agents, prompt paths, and SHA-256 digests."""
    cfg = _load(config)
    registry = PromptRegistry.load(cfg)
    rows = []
    for agent in cfg.enabled_agents:
        rows.append(
            [
                agent.id,
                registry.paths[agent.id],
                registry.hashes[agent.id][:16],
                len(registry.agent_texts[agent.id]),
            ]
        )
    console.print(_table("Agents", ["id", "prompt", "sha256", "chars"], rows))
    console.print(f"common: {registry.paths['_common']} ({registry.hashes['_common'][:16]})")
    console.print(f"aggregator: {registry.paths['aggregator']} ({registry.hashes['aggregator'][:16]})")


@agents_app.command("show")
def agents_show(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    agent: str = typer.Option("_common", "--agent", "-a", help="Agent id, _common, or aggregator."),
) -> None:
    """Print one external prompt file."""
    cfg = _load(config)
    registry = PromptRegistry.load(cfg)
    if agent == "_common":
        text = registry.common_text
    elif agent == "aggregator":
        text = registry.aggregator_text
    elif agent in registry.agent_texts:
        text = registry.agent_texts[agent]
    else:
        typer.echo(f"unknown prompt role: {agent}", err=True)
        raise typer.Exit(1)
    typer.echo(text)


# --------------------------------------------------------------------------- #
# Decision / System One
# --------------------------------------------------------------------------- #

@decision_app.command("questions")
def decision_questions(config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c")) -> None:
    """Print the external System One questions YAML."""
    cfg = _load(config)
    typer.echo(cfg.questions_path().read_text(encoding="utf-8"))


@decision_app.command("test")
def decision_test(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    direction: str = typer.Option("UP", "--direction", help="UP, DOWN, or NEUTRAL."),
    validity: float = typer.Option(0.7, "--validity"),
    remaining_s: float = typer.Option(30.0, "--remaining"),
) -> None:
    """Call System One with a representative state (Fake by default)."""
    cfg = _load(config)
    registry = PromptRegistry.load(cfg)
    state = _sample_systemone_state(direction.upper(), validity, remaining_s, cfg)
    client = make_systemone_client(cfg.decision, seed=cfg.run.seed)

    async def call() -> Any:
        try:
            return await client.ask(
                SystemOneRequest(
                    state=state,
                    questions=registry.decision_questions["questions"],
                    prediction_id="demo",
                    context_hash="demo",
                )
            )
        finally:
            await client.close()

    answer = asyncio.run(call())
    console.print(f"provider: {client.provider_name} model: {client.model}")
    console.print(f"endpoint: {client.endpoint}")
    console.print(f"target_position: {answer.target_position.value}")
    console.print(f"validity_score: {answer.validity_score}")
    console.print(f"execution_quality: {answer.execution_quality}")
    console.print(f"choice_confidence: {answer.choice_confidence}")
    console.print(f"latency_ms: {answer.latency_ms:.2f}")
    if answer.error:
        console.print(f"[red]error:[/red] {answer.error}")
        raise typer.Exit(1)
    typer.echo(json.dumps(answer.raw, indent=2, ensure_ascii=False, default=str))


def _sample_systemone_state(
    direction: str,
    validity: float,
    remaining_s: float,
    config: ExperimentConfig,
) -> dict[str, Any]:
    sign = 1 if direction == "UP" else -1 if direction == "DOWN" else 0
    base_mid = float(config.market.synthetic_start_price)
    pip_size = float(config.market.pip_size)
    spread = max(0.3 * pip_size, float(config.market.tick_size))
    bid = base_mid - spread / 2
    ask = base_mid + spread / 2
    mid = (bid + ask) / 2
    return {
        "prediction": {
            "id": "demo",
            "direction": direction,
            "expected_return": sign * 0.0008,
            "expected_remaining_return": sign * 0.0006,
            "confidence": 0.62,
            "expected_volatility": 0.0007,
            "agreement": 0.55,
            "origin_ns": now_ns() - 20_000_000_000,
            "available_at_ns": now_ns() - 19_000_000_000,
            "target_ns": now_ns() + int(remaining_s * 1_000_000_000),
            "base_mid": mid,
        },
        "market": {
            "symbol": config.market.symbol,
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "spread_pips": spread / pip_size,
            "quote_age_ms": 20.0,
            "observed_return_since_origin": sign * 0.0004,
            "returns": {"0.5s": sign * 0.00001, "1s": sign * 0.00002, "5s": sign * 0.0001},
            "status": "OPEN",
        },
        "features": {
            "validity": validity,
            "alignment": sign * 0.5,
            "llm_confidence": 0.62,
            "execution_confidence": 0.8,
            "round_trip_cost_return": 0.000033,
            "expected_edge_return": 0.00057,
            "remaining_fraction": 0.5,
        },
        "position": {
            "strategy": "C",
            "side": None,
            "units": 0,
            "entry_price": None,
            "prediction_id": None,
            "unrealized_jpy": 0.0,
        },
        "costs": {
            "slippage_pips": float(config.trading.slippage_pips),
            "commission_bps": float(config.trading.commission_bps),
            "max_spread_pips": min(
                float(config.market.max_spread_pips),
                float(config.trading.max_spread_pips),
            ),
            "round_trip_return": 0.000033,
        },
        "timing": {"elapsed_s": 20.0, "remaining_s": remaining_s, "progress": 0.5},
        "account": {
            "equity_jpy": float(config.trading.initial_capital_jpy),
            "cash_jpy": float(config.trading.initial_capital_jpy),
            "realized_pnl_jpy": 0.0,
            "day_start_equity_jpy": float(config.trading.initial_capital_jpy),
        },
        "risk": {
            "units_per_signal": int(config.trading.units_per_signal),
            "contract_size": float(config.trading.contract_size),
            "max_positions": int(config.trading.max_positions),
            "max_leverage": float(config.trading.max_leverage),
            "daily_loss_limit_pct": float(config.trading.daily_loss_limit_pct),
            "min_remaining_s": float(config.decision.min_remaining_s),
        },
    }


# --------------------------------------------------------------------------- #
# Experiment
# --------------------------------------------------------------------------- #

async def _foreground_monitor(service: Any, interval_s: float = 5.0) -> None:
    """Print compact runtime status while a foreground experiment is attached."""
    started = time.monotonic()
    while True:
        try:
            if service.stop_requested():
                return
        except Exception:
            return
        await asyncio.sleep(interval_s)
        try:
            snapshot = service.status()
        except Exception:
            return
        elapsed = time.monotonic() - started
        run = snapshot.get("run") or {}
        quote = snapshot.get("last_quote")
        age_ms = snapshot.get("last_tick_age_ms")
        if quote:
            age = f"{age_ms / 1000.0:.1f}s" if age_ms is not None else "-"
            market = (
                f"bid={quote['bid']} ask={quote['ask']} "
                f"src={quote['source']} age={age}"
            )
        else:
            market = "waiting for quote"
        sessions = (
            f"{snapshot.get('sessions_completed', 0)}/"
            f"{snapshot.get('sessions_expired', 0)}/"
            f"{snapshot.get('sessions_failed', 0)}"
        )
        prediction = snapshot.get("latest_prediction")
        if prediction:
            pred = (
                f"{prediction.get('direction')} "
                f"conf={float(prediction.get('confidence') or 0.0):.3f} "
                f"{prediction.get('status')}"
            )
        else:
            pred = "-"
        accounts = " ".join(
            f"{row['strategy']}={float(row['equity']):,.0f}"
            for row in snapshot.get("accounts", [])
        )
        console.print(
            f"[dim]{elapsed:6.0f}s[/dim] {run.get('status', '-')} "
            f"sym={run.get('symbol', '-')} ws={snapshot.get('ws_state', '-')} "
            f"{market} | sessions={sessions} queue={snapshot.get('queue_len', 0)} "
            f"| pred={pred} | {accounts}",
            highlight=False,
        )


@experiment_app.command("run")
def experiment_run(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    duration: float | None = typer.Option(None, "--duration", help="Stop after N seconds."),
    run_id: str | None = typer.Option(None, "--run-id"),
    progress: bool | None = typer.Option(
        None,
        "--progress/--no-progress",
        help="Print periodic status. Defaults to on when stdout is a TTY.",
    ),
) -> None:
    """Run the experiment in the foreground."""
    cfg = _load(config)
    show_progress = progress if progress is not None else sys.stdout.isatty()

    async def main() -> tuple[str, str]:
        from .service import ExperimentService

        service = ExperimentService(cfg, run_id=run_id, duration_s=duration)
        loop = asyncio.get_running_loop()
        for sig, reason in ((signal.SIGINT, "sigint"), (signal.SIGTERM, "sigterm")):
            try:
                loop.add_signal_handler(sig, lambda r=reason: service.request_stop(r))
            except (NotImplementedError, RuntimeError):
                pass
        console.print(f"starting run [bold]{service.run_id}[/bold] ({cfg.run.name})")
        monitor = (
            asyncio.create_task(_foreground_monitor(service), name="foreground-monitor")
            if show_progress
            else None
        )
        try:
            await service.run()
        except Exception as exc:
            typer.echo(f"experiment failed: {type(exc).__name__}: {exc}", err=True)
            raise typer.Exit(1) from exc
        finally:
            if monitor is not None:
                monitor.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await monitor
        return service.run_id, service.stop_reason

    try:
        finished_id, stop_reason = asyncio.run(main())
    except KeyboardInterrupt:
        typer.echo("interrupted", err=True)
        raise typer.Exit(130)
    if stop_reason == "duration_elapsed":
        console.print(f"run finished: {finished_id}")
    else:
        typer.echo(f"run stopped: {finished_id} (stop_reason={stop_reason})", err=True)
        if stop_reason.split("_")[0] in {"sigint", "sigterm"}:
            raise typer.Exit(130)
        if stop_reason == "background_loop_error":
            raise typer.Exit(1)


@experiment_app.command("start")
def experiment_start(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    duration: float | None = typer.Option(None, "--duration"),
) -> None:
    """Start a detached experiment process and write a PID/status file."""
    cfg = _load(config)
    status_path = _status_path(cfg)
    existing = _read_status_file(status_path)
    if existing and _pid_alive(int(existing.get("pid", 0))):
        typer.echo(f"experiment already running (pid {existing['pid']}, run {existing.get('run_id')})", err=True)
        raise typer.Exit(1)
    rid = new_id("run")
    log_path = cfg.log_dir_path() / f"{cfg.run.name}-{rid}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "fx_experiment",
        "experiment",
        "run",
        "--config",
        str(cfg.config_path),
        "--run-id",
        rid,
    ]
    if duration is not None:
        cmd.extend(["--duration", str(duration)])
    with log_path.open("ab") as log_handle:
        process = subprocess.Popen(
            cmd,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            cwd=str(cfg.project_dir or Path.cwd()),
            start_new_session=True,
        )
    payload = {
        "pid": process.pid,
        "run_id": rid,
        "config": str(cfg.config_path),
        "log": str(log_path),
        "started_at_ns": now_ns(),
        "duration_s": duration,
    }
    status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    time.sleep(0.8)
    if process.poll() is not None:
        typer.echo(f"experiment exited immediately (code {process.returncode})", err=True)
        tail = _tail(log_path)
        if tail:
            typer.echo(tail, err=True)
        status_path.unlink(missing_ok=True)
        raise typer.Exit(1)
    console.print(
        f"started pid={process.pid} run={rid}\nlog={log_path}\nstatus={status_path}"
    )


@experiment_app.command("stop")
def experiment_stop(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    timeout: float = typer.Option(20.0, "--timeout"),
) -> None:
    """Stop a detached experiment gracefully."""
    cfg = _load(config)
    status_path = _status_path(cfg)
    payload = _read_status_file(status_path)
    if not payload:
        typer.echo("no detached experiment status file found", err=True)
        raise typer.Exit(1)
    pid = int(payload.get("pid", 0))
    if not _pid_alive(pid):
        typer.echo(f"process {pid} is not running; removing stale status file")
        status_path.unlink(missing_ok=True)
        return
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            break
        time.sleep(0.2)
    if _pid_alive(pid):
        typer.echo(f"process {pid} did not stop within {timeout}s; sending SIGKILL", err=True)
        os.kill(pid, signal.SIGKILL)
        time.sleep(0.5)
    status_path.unlink(missing_ok=True)
    console.print(f"stopped pid={pid} run={payload.get('run_id')}")


@experiment_app.command("status")
def experiment_status(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    run_id: str | None = typer.Option(None, "--run-id"),
) -> None:
    """Show detached process state and the persisted experiment state."""
    cfg = _load(config)
    db = _db(cfg)
    payload = _read_status_file(_status_path(cfg))
    rid = run_id or (payload or {}).get("run_id")
    row = db.get_run(rid) if rid else db.latest_run()
    if not row:
        typer.echo("no experiment run found", err=True)
        raise typer.Exit(1)
    rid = str(row["id"])
    pid = int(payload["pid"]) if payload and payload.get("run_id") == rid else None
    alive = _pid_alive(pid) if pid else False
    heartbeat_age = None
    if row.get("last_heartbeat_ns"):
        heartbeat_age = (now_ns() - int(row["last_heartbeat_ns"])) / 1e9
    console.print(f"run: {rid} name={row['name']} variant={row['variant']}")
    console.print(f"status: {row['status']} stop_reason={row.get('stop_reason')}")
    if pid:
        console.print(f"process: pid={pid} alive={alive} log={payload.get('log') if payload else '-'}")
    console.print(f"heartbeat age: {_fmt(heartbeat_age, 1)}s")
    console.print(f"sessions: {db.count_sessions(rid)}")
    console.print(f"predictions: {db.count_predictions(rid)}")
    accounts = db.get_accounts(rid)
    if accounts:
        console.print(
            _table(
                "Accounts",
                ["strategy", "equity", "cash", "realized_pnl", "unrealized"],
                [[a["strategy"], a["equity"], a["cash"], a["realized_pnl"], a["unrealized_pnl"]] for a in accounts],
            )
        )
    latest = db.latest_aggregated_prediction(rid)
    if latest:
        console.print(
            f"latest prediction: {latest['direction']} ret={latest['expected_return']:.8f} "
            f"conf={latest['confidence']:.3f} status={latest['status']}"
        )
    events = db.get_events(rid, limit=5)
    if events:
        console.print(_table("Recent events", ["ts_ns", "level", "category", "message"], [[e["ts_ns"], e["level"], e["category"], e["message"]] for e in events]))


# --------------------------------------------------------------------------- #
# Portfolio / results
# --------------------------------------------------------------------------- #

@portfolio_app.command("show")
def portfolio_show(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    run_id: str | None = typer.Option(None, "--run-id"),
) -> None:
    """Show paper accounts and open positions."""
    cfg = _load(config)
    db = _db(cfg)
    rid = _run_id(db, run_id)
    accounts = db.get_accounts(rid)
    console.print(
        _table(
            f"Accounts ({rid})",
            ["strategy", "equity", "cash", "realized_pnl", "unrealized"],
            [[a["strategy"], a["equity"], a["cash"], a["realized_pnl"], a["unrealized_pnl"]] for a in accounts],
        )
    )
    positions = db.get_positions(rid, status="OPEN")
    console.print(
        _table(
            "Open positions",
            ["strategy", "side", "units", "entry", "opened_at_ns", "prediction"],
            [[p["strategy"], p["side"], p["units"], p["entry_price"], p["opened_at_ns"], p["prediction_id"]] for p in positions],
        )
        if positions
        else "No open positions."
    )


@results_app.command("summary")
def results_summary(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    run_id: str | None = typer.Option(None, "--run-id"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Print prediction, LLM, agreement, trading, and system metrics."""
    cfg = _load(config)
    db = _db(cfg)
    rid = _run_id(db, run_id)
    metrics = Evaluator(db, cfg).metrics(rid)
    if json_output:
        typer.echo(json.dumps(metrics, indent=2, ensure_ascii=False, default=str))
        return
    run = metrics["run"]
    console.print(f"[bold]Run {run['id']}[/bold] {run['name']} ({run['variant']})")
    console.print(f"status={run['status']} market={run['market_provider']} symbol={run['symbol']}")
    console.print(f"config hash: {run['config_hash']}")
    console.print(
        _table(
            "Sessions",
            ["status", "count"],
            [[k, v] for k, v in sorted(metrics["sessions"]["counts"].items())],
        )
    )
    console.print(
        f"queue wait p50/p95/p99: {_fmt(metrics['sessions']['queue_wait_ms']['p50'])} / "
        f"{_fmt(metrics['sessions']['queue_wait_ms']['p95'])} / "
        f"{_fmt(metrics['sessions']['queue_wait_ms']['p99'])} ms"
    )
    console.print(
        f"session inference p50/p95/p99: {_fmt(metrics['sessions']['inference_ms']['p50'])} / "
        f"{_fmt(metrics['sessions']['inference_ms']['p95'])} / "
        f"{_fmt(metrics['sessions']['inference_ms']['p99'])} ms"
    )
    console.print(
        f"predictions: {metrics['predictions']['status_counts']} "
        f"aggregator p50/p95: {_fmt(metrics['predictions']['aggregator_latency_ms']['p50'])} / "
        f"{_fmt(metrics['predictions']['aggregator_latency_ms']['p95'])} ms"
    )
    llm = metrics.get("llm") or {}
    purpose_rows = [
        [
            purpose,
            str(b["calls"]),
            f"{_fmt((b.get('latency_ms') or {}).get('p50'))}/{_fmt((b.get('latency_ms') or {}).get('p95'))}",
            str(b.get("input_tokens", 0)),
            str(b.get("output_tokens", 0)),
            f"{b.get('cached_input_pct', 0.0)}%",
            str(b.get("failed", 0)),
        ]
        for purpose, b in sorted((llm.get("by_purpose") or {}).items())
    ]
    if purpose_rows:
        console.print(
            _table(
                "LLM usage (in/out tokens)",
                ["purpose", "calls", "p50/p95 ms", "in tok", "out tok", "cached", "failed"],
                purpose_rows,
            )
        )
        console.print(
            f"totals: in={llm.get('total_input_tokens', 0)} out={llm.get('total_output_tokens', 0)} "
            f"cached={llm.get('cached_input_tokens', 0)} ({llm.get('cached_input_pct', 0.0)}%) "
            f"calls_with_usage={llm.get('usage_coverage_pct', 0.0)}% "
            f"parse_failed={llm.get('parse_failed_calls', 0)}"
        )
    eval_rows = []
    for horizon, values in sorted(metrics["predictions"]["eval_by_horizon"].items()):
        eval_rows.append(
            [
                f"{horizon}s",
                values["n"],
                _fmt(values["direction_accuracy"], 4),
                _fmt(values["mean_abs_return_error"], 8),
                _fmt(values["mean_range_error"], 8),
            ]
        )
    if eval_rows:
        console.print(_table("Prediction evaluation (mid basis)", ["horizon", "n", "direction acc", "MAE", "range error"], eval_rows))
    agent_rows = []
    for agent_id, horizons in sorted(metrics["predictions"]["agents"].items()):
        value = horizons.get("60") or next(iter(horizons.values()), {})
        agent_rows.append([agent_id, value.get("n"), _fmt(value.get("direction_accuracy"), 4), _fmt(value.get("mean_abs_return_error"), 8)])
    if agent_rows:
        console.print(_table("Agent evaluation at 60s", ["agent", "n", "direction acc", "MAE"], agent_rows))
    console.print(
        f"agreement mean={_fmt(metrics['agreement']['mean'], 4)} "
        f"effective_agents={_fmt(metrics['agreement']['effective_agents_mean'], 3)} "
        f"samples={metrics['agreement']['samples']}"
    )
    console.print(
        f"LLM calls={metrics['llm']['calls']} agent p50/p95="
        f"{_fmt(metrics['llm']['agent_latency_ms']['p50'])}/{_fmt(metrics['llm']['agent_latency_ms']['p95'])} ms; "
        f"System One p50/p95={_fmt(metrics['systemone']['latency_ms']['p50'])}/"
        f"{_fmt(metrics['systemone']['latency_ms']['p95'])} ms"
    )
    console.print(
        _table(
            "Trading",
            ["strategy", "trades", "net PnL", "gross", "costs", "win rate", "max DD", "final equity"],
            [
                [
                    strategy,
                    values["trades"],
                    values["net_pnl_jpy"],
                    values["gross_pnl_jpy"],
                    values["costs_jpy"],
                    _fmt(values["win_rate"], 4),
                    _fmt(values["max_drawdown"], 6),
                    _fmt(values["final_equity_jpy"], 2),
                ]
                for strategy, values in metrics["trading"].items()
            ],
        )
    )
    reason_rows = [
        [row["strategy"], row["action"], row["reason_code"], row["n"]]
        for row in metrics["decisions"][:15]
    ]
    if reason_rows:
        console.print(_table("Recent decision mix", ["strategy", "action", "reason", "count"], reason_rows))
    if metrics["data_quality"]:
        console.print(f"data quality: {metrics['data_quality']}")


@results_app.command("predictions")
def results_predictions(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    run_id: str | None = typer.Option(None, "--run-id"),
    limit: int = typer.Option(20, "--limit"),
) -> None:
    """List aggregated predictions."""
    cfg = _load(config)
    db = _db(cfg)
    rid = _run_id(db, run_id)
    rows = db.get_aggregated_predictions(rid, limit=limit)
    console.print(
        _table(
            "Predictions",
            ["id", "origin_ns", "direction", "expected_return", "confidence", "agreement", "status", "latency_ms"],
            [
                [
                    r["id"],
                    r["origin_ns"],
                    r["direction"],
                    f"{r['expected_return']:.8f}",
                    f"{r['confidence']:.3f}",
                    f"{r['agreement']:.3f}",
                    r["status"],
                    _fmt(r.get("latency_ms")),
                ]
                for r in rows
            ],
        )
    )


@results_app.command("trades")
def results_trades(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    run_id: str | None = typer.Option(None, "--run-id"),
    strategy: str | None = typer.Option(None, "--strategy"),
) -> None:
    """List closed paper trades."""
    cfg = _load(config)
    db = _db(cfg)
    rid = _run_id(db, run_id)
    rows = db.get_trade_results(rid, strategy)
    console.print(
        _table(
            "Closed trades",
            ["position", "strategy", "gross", "costs", "net", "holding_ms", "closed_at_ns"],
            [
                [r["position_id"], r["strategy"], r["gross_pnl"], r["costs"], r["net_pnl"], r["holding_ms"], r["closed_at_ns"]]
                for r in rows
            ],
        )
    )


@results_app.command("decisions")
def results_decisions(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    run_id: str | None = typer.Option(None, "--run-id"),
    strategy: str | None = typer.Option(None, "--strategy"),
    limit: int = typer.Option(30, "--limit"),
) -> None:
    """List recent decision log rows."""
    cfg = _load(config)
    db = _db(cfg)
    rid = _run_id(db, run_id)
    rows = db.get_decision_logs(rid, strategy, limit)
    console.print(
        _table(
            "Decisions",
            ["ts_ns", "strategy", "action", "target", "reason", "validity", "llm_conf", "exec_conf", "systemone"],
            [
                [
                    r["ts_ns"],
                    r["strategy"],
                    r["action"],
                    r["target_units"],
                    r["reason_code"],
                    _fmt(r["validity"], 3),
                    _fmt(r["llm_confidence"], 3),
                    _fmt(r["execution_confidence"], 3),
                    r["systemone_choice"],
                ]
                for r in rows
            ],
        )
    )


@results_app.command("agreement")
def results_agreement(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    run_id: str | None = typer.Option(None, "--run-id"),
    limit: int = typer.Option(30, "--limit"),
) -> None:
    """List recent agent-agreement records."""
    cfg = _load(config)
    db = _db(cfg)
    rid = _run_id(db, run_id)
    rows = db.get_agreements(rid)[-limit:]
    console.print(
        _table(
            "Agent agreement",
            ["session", "agreement", "effective_agents", "mean_return", "std_return", "pairwise"],
            [
                [r["session_id"], _fmt(r["agreement"], 4), _fmt(r["effective_agents"], 3), f"{r['mean_expected_return']:.8f}", f"{r['std_expected_return']:.8f}", _fmt(r["pairwise_sign_agreement"], 4)]
                for r in rows
            ],
        )
    )


@results_app.command("export")
def results_export(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    run_id: str | None = typer.Option(None, "--run-id"),
    what: str = typer.Option("predictions", "--what", help="predictions, trades, decisions, or evaluations."),
    path: str | None = typer.Option(None, "--path"),
    fmt: str = typer.Option("csv", "--format", help="csv, jsonl, or json."),
) -> None:
    """Export experiment tables to CSV or JSONL."""
    cfg = _load(config)
    db = _db(cfg)
    rid = _run_id(db, run_id)
    evaluator = Evaluator(db, cfg)
    if path is None:
        suffix = {"csv": "csv", "jsonl": "jsonl", "json": "json"}.get(fmt, fmt)
        path = str((cfg.project_dir or Path.cwd()) / "var" / "reports" / f"{rid}-{what}.{suffix}")
    if what == "predictions":
        out = evaluator.export_predictions(rid, path, fmt)
    elif what == "trades":
        out = evaluator.export_trades(rid, path, fmt)
    elif what == "decisions":
        out = evaluator.export_decisions(rid, path, fmt)
    elif what == "evaluations":
        out = evaluator.export_evaluations(rid, path, fmt)
    else:
        typer.echo(f"unknown export target: {what}", err=True)
        raise typer.Exit(1)
    typer.echo(str(out))


@results_app.command("compare")
def results_compare(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    run_ids: str | None = typer.Option(None, "--run-ids", help="Comma-separated run IDs."),
    limit: int = typer.Option(5, "--limit", help="Use the latest N runs when --run-ids is absent."),
) -> None:
    """Compare key metrics across runs (agent variants or trading modes)."""
    cfg = _load(config)
    db = _db(cfg)
    if run_ids:
        ids = [x.strip() for x in run_ids.split(",") if x.strip()]
    else:
        ids = [str(r["id"]) for r in db.list_runs(limit)]
    evaluator = Evaluator(db, cfg)
    rows = []
    for rid in ids:
        m = evaluator.metrics(rid)
        h60 = m["predictions"]["eval_by_horizon"].get(60, {})
        rows.append(
            [
                rid,
                m["run"]["variant"],
                m["sessions"]["counts"].get("COMPLETED", 0),
                m["predictions"]["status_counts"].get("ACTIVE", 0),
                _fmt(h60.get("direction_accuracy"), 4),
                _fmt(m["trading"]["A"]["net_pnl_jpy"], 2),
                _fmt(m["trading"]["B"]["net_pnl_jpy"], 2),
                _fmt(m["trading"]["C"]["net_pnl_jpy"], 2),
                _fmt(m["agreement"]["effective_agents_mean"], 3),
            ]
        )
    # Run IDs are 32-character hex strings; keep them readable in narrow
    # terminals instead of letting Rich ellipsize the identifier.
    wide = Console(width=max(console.width, 160))
    wide.print(
        _table(
            "Run comparison",
            ["run", "variant", "completed", "predictions", "acc@60", "A net", "B net", "C net", "eff agents"],
            rows,
        )
    )


# --------------------------------------------------------------------------- #
# Replay
# --------------------------------------------------------------------------- #

@replay_app.command("run")
def replay_run(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    source_run_id: str | None = typer.Option(None, "--source-run-id"),
    latency: str = typer.Option("recorded", "--latency", help="recorded or zero."),
    max_ticks: int | None = typer.Option(None, "--max-ticks"),
) -> None:
    """Replay recorded predictions and ticks through the A/B/C decision engine."""
    cfg = _load(config)
    db = _db(cfg)
    sid = _run_id(db, source_run_id)
    if latency not in {"recorded", "zero"}:
        typer.echo("--latency must be 'recorded' or 'zero'", err=True)
        raise typer.Exit(1)
    rid = ReplayEngine(cfg, db, sid).run(latency_mode=latency, max_ticks=max_ticks)
    console.print(f"replay complete: {rid} (source {sid}, latency={latency})")
    console.print(f"trades: {len(db.get_trade_results(rid))}")


@replay_app.command("inference")
def replay_inference(
    source_run_id: str = typer.Option(..., "--source-run-id", help="Run whose stored snapshots to replay."),
    config: str | None = typer.Option(None, "--config", "-c", help="Override config; default: the source run's own stored config."),
    max_sessions: int | None = typer.Option(None, "--max-sessions", help="Replay only the first N snapshots (by origin, oldest first)."),
    roles_batch: str | None = typer.Option(None, "--roles-batch", help="Override the replayed config: parallel or single."),
    integration_payload: str | None = typer.Option(None, "--integration-payload", help="Override the replayed config: full or slim."),
) -> None:
    """Replay stored snapshots through the live pipeline (offline, no orders)."""
    from .snapshot_replay import SnapshotReplayRunner

    if config is None:
        # Not locating the source across databases by magic; use the default.
        cfg = _load(DEFAULT_CONFIG)
    else:
        cfg = _load(config)
    db = _db(cfg)
    if db.get_run(source_run_id) is None:
        typer.echo(f"source run not found in this database; check -c ({config or DEFAULT_CONFIG})", err=True)
        raise typer.Exit(1)

    if roles_batch is not None and roles_batch not in ("parallel", "single"):
        typer.echo("--roles-batch must be 'parallel' or 'single'", err=True)
        raise typer.Exit(1)
    if integration_payload is not None and integration_payload not in ("full", "slim"):
        typer.echo("--integration-payload must be 'full' or 'slim'", err=True)
        raise typer.Exit(1)

    runner = SnapshotReplayRunner(cfg, db, source_run_id)

    async def _go() -> str:
        return await runner.run(
            max_sessions=max_sessions,
            roles_batch=roles_batch,
            integration_payload=integration_payload,
            config_path=config,
        )

    try:
        replay_id = asyncio.run(_go())
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1)
    typer.echo(f"replay complete: {replay_id} (source {source_run_id})")


@results_app.command("replay-compare")
def results_replay_compare(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    source_run_id: str = typer.Option(..., "--source-run-id"),
    replay_run_id: str = typer.Option(..., "--replay-run-id"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Compare a snapshot replay against its source run.

    Reports directional participation, candidate accept/reject rates, accuracy
    and net returns (matured horizons only, costs included), latency, and token
    costs for both runs.  Usage: requires the config that opens the database
    holding both runs.
    """
    from .replay_compare import compare_replay

    cfg = _load(config)
    db = _db(cfg)
    try:
        report = compare_replay(
            db,
            source_run_id=source_run_id,
            replay_run_id=replay_run_id,
            source_cfg=cfg,
            replay_cfg=cfg,
        )
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1)
    if json_output:
        typer.echo(json.dumps(report, indent=2, ensure_ascii=False, default=str))
        return

    def _accept(label: str, block: dict) -> None:
        acc = block.get("acceptance") or {}
        typer.echo(
            f"  {label}: eligible={acc.get('eligible', 0)} accepted={acc.get('accepted', 0)} "
            f"rejected={acc.get('rejected', 0)} participation_mean={_fmt(block.get('directional_participation_mean'), 3)}"
        )

    typer.echo(f"matched points: {report['points']}")
    for label in ("source", "replay"):
        block = report[label]
        typer.echo(f"{label} {report[label + '_run_id']}")
        _accept(" ", block)
        typer.echo(
            f"  llm: calls={block['llm_calls']} failures={block['llm_failures_total']} "
            f"p50={_fmt(block.get('llm_latency_p50_ms'))}ms p95={_fmt(block.get('llm_latency_p95_ms'))}ms "
            f"tokens_in={block['input_tokens']} out={block['output_tokens']} cached={block['cached_input_tokens']} "
            f"({block['usage_coverage_pct']}% usage coverage)"
        )
    for label in ("source", "replay"):
        typer.echo(f"{label} evaluation (matured only):")
        for horizon, stats in sorted((report["evaluation"][label]).items(), key=lambda item: int(item[0])):
            typer.echo(
                f"  horizon={horizon}s n={stats['n']} acc={_fmt(stats.get('direction_accuracy'), 4)} "
                f"mean_return={_fmt(stats.get('mean_realized_return'), 6)} "
                f"net_return={_fmt((report['net_returns'][label].get(horizon) or {}).get('mean_net_return'), 6)}"
            )


@replay_app.command("list")
def replay_list(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    source_run_id: str | None = typer.Option(None, "--source-run-id"),
) -> None:
    """List replay runs."""
    cfg = _load(config)
    db = _db(cfg)
    rows = db.get_replays(source_run_id)
    console.print(
        _table(
            "Replays",
            ["id", "source", "mode", "latency", "status", "started_at_ns"],
            [[r["id"], r["source_run_id"], r["mode"], r["latency_mode"], r["status"], r["started_at_ns"]] for r in rows],
        )
    )


# --------------------------------------------------------------------------- #
# System One model sweeps
# --------------------------------------------------------------------------- #

@models_app.command("sweep")
def models_sweep(
    source_run_id: str = typer.Option(..., "--source-run-id", help="Run whose stored snapshots to replay."),
    config: str | None = typer.Option(None, "--config", "-c", help="Override config; default: auto-detect the DB holding the source run."),
    models: str | None = typer.Option(None, "--models", help="Comma-separated model ids to test (skips interactive selection)."),
    base_url: str | None = typer.Option(None, "--base-url", help="Override the System One endpoint used for model discovery."),
    max_sessions: int | None = typer.Option(None, "--max-sessions", help="Replay only the first N snapshots (oldest-first)."),
    output: Path | None = typer.Option(None, "--output", help="Report path (markdown); also writes a sibling .json."),
    strict: bool = typer.Option(False, "--strict", help="Exit non-zero if any candidate is rejected/fails."),
) -> None:
    """Probe System One models against stored snapshots and compare metrics."""
    import asyncio
    import sqlite3 as _sqlite3

    from .model_sweep import sweep_models
    from .storage import Database

    def _find_source_db(run_id: str) -> _Path | None:
        matches = []
        for path in sorted(_Path("var").glob("*.sqlite*")):
            try:
                conn = _sqlite3.connect(f"file:{path}?mode=ro", uri=True)
                row = conn.execute(
                    "SELECT 1 FROM experiment_runs WHERE id=? LIMIT 1", (run_id,)
                ).fetchone()
                conn.close()
                if row:
                    matches.append(path)
            except _sqlite3.Error:
                continue
        if len(matches) == 1:
            return matches[0]
        return None

    if config is not None:
        cfg = _load(config)
        db = Database(cfg.db_path())
        config_path = config
    else:
        db_path = _find_source_db(source_run_id)
        if db_path is None:
            typer.echo(
                f"error: source run {source_run_id} not found in var/*.sqlite3; check --source-run-id or pass --config",
                err=True,
            )
            raise typer.Exit(1)
        cfg = None
        db = Database(db_path)
        config_path = None

    candidate_ids: list[str] | None = None
    if models:
        candidate_ids = [m.strip() for m in models.split(",") if m.strip()]
        if not candidate_ids:
            typer.echo("error: --models given but no ids parsed", err=True)
            raise typer.Exit(1)

    exit_code = asyncio.run(
        sweep_models(
            cfg,
            db,
            source_run_id=source_run_id,
            config_path=config_path,
            models=candidate_ids,
            max_sessions=max_sessions,
            output=output,
            strict=strict,
            base_url=base_url,
        )
    )
    raise typer.Exit(exit_code)


# --------------------------------------------------------------------------- #
# Database maintenance
# --------------------------------------------------------------------------- #

@db_app.command("info")
def db_info(config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c")) -> None:
    """Show database path, size, and table counts."""
    cfg = _load(config)
    db = _db(cfg)
    size = db.path.stat().st_size if db.path.exists() else 0
    console.print(f"database: {db.path} ({size / 1024 / 1024:.2f} MiB)")
    console.print(_table("Tables", ["table", "rows"], [[k, v] for k, v in db.table_counts().items()]))


@db_app.command("prune")
def db_prune(
    config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c"),
    run_id: str | None = typer.Option(None, "--run-id"),
    all_runs: bool = typer.Option(False, "--all", help="Prune high-volume data for every run."),
    vacuum: bool = typer.Option(False, "--vacuum"),
) -> None:
    """Delete high-volume raw ticks/candles/logs while retaining predictions and trades."""
    cfg = _load(config)
    db = _db(cfg)
    if all_runs:
        db.prune(None)
        target = "all runs"
    else:
        rid = _run_id(db, run_id)
        db.prune(rid)
        target = rid
    if vacuum:
        db.vacuum()
    console.print(f"pruned high-volume data for {target}")


@db_app.command("vacuum")
def db_vacuum(config: str = typer.Option(DEFAULT_CONFIG, "--config", "-c")) -> None:
    """Run SQLite VACUUM."""
    cfg = _load(config)
    db = _db(cfg)
    db.vacuum()
    console.print(f"vacuumed {db.path}")


if __name__ == "__main__":
    app()
