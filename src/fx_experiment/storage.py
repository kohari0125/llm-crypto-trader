from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Sequence

from .config import ExperimentConfig, canonical_json
from .models import (
    Candle,
    Direction,
    Position,
    PredictionStatus,
    Quote,
    SessionStatus,
    Side,
)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _loads(value: str | None, default: Any = None) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return default


def _d(value: Decimal | str | float | int | None) -> str | None:
    if value is None:
        return None
    return str(value)


class Database:
    """SQLite persistence layer.

    Writes are serialized by a process-local lock. WAL mode lets CLI readers
    query a live experiment without blocking the writer.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(
            str(self.path),
            check_same_thread=False,
            timeout=30.0,
        )
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.migrate()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ------------------------------------------------------------------ #
    # Migrations
    # ------------------------------------------------------------------ #

    def migrate(self) -> None:
        schema = """
        CREATE TABLE IF NOT EXISTS experiment_runs (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            variant TEXT NOT NULL,
            replicate INTEGER NOT NULL DEFAULT 1,
            status TEXT NOT NULL,
            started_at_ns INTEGER NOT NULL,
            stopped_at_ns INTEGER,
            last_heartbeat_ns INTEGER,
            config_path TEXT,
            config_hash TEXT NOT NULL,
            config_json TEXT NOT NULL,
            code_version TEXT,
            market_provider TEXT,
            symbol TEXT,
            stop_reason TEXT,
            notes TEXT,
            created_at_ns INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_runs_status ON experiment_runs(status, started_at_ns);

        CREATE TABLE IF NOT EXISTS prompt_versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            role TEXT NOT NULL,
            path TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            text TEXT NOT NULL,
            loaded_at_ns INTEGER NOT NULL,
            UNIQUE(run_id, role, sha256)
        );

        CREATE TABLE IF NOT EXISTS market_ticks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            symbol TEXT NOT NULL,
            bid TEXT NOT NULL,
            ask TEXT NOT NULL,
            spread TEXT NOT NULL,
            mid TEXT NOT NULL,
            market_ts_ns INTEGER NOT NULL,
            received_ts_ns INTEGER NOT NULL,
            status TEXT,
            source TEXT,
            is_valid INTEGER NOT NULL DEFAULT 1,
            anomaly_reason TEXT,
            connection_id INTEGER,
            volume REAL
        );
        CREATE INDEX IF NOT EXISTS idx_ticks_run_recv ON market_ticks(run_id, received_ts_ns);
        CREATE INDEX IF NOT EXISTS idx_ticks_run_market ON market_ticks(run_id, market_ts_ns);

        CREATE TABLE IF NOT EXISTS market_candles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            symbol TEXT NOT NULL,
            interval_s INTEGER NOT NULL,
            open_time_ns INTEGER NOT NULL,
            open TEXT NOT NULL,
            high TEXT NOT NULL,
            low TEXT NOT NULL,
            close TEXT NOT NULL,
            bid_close TEXT,
            ask_close TEXT,
            tick_count INTEGER NOT NULL DEFAULT 1,
            complete INTEGER NOT NULL DEFAULT 1,
            source TEXT NOT NULL DEFAULT 'live',
            volume REAL,
            UNIQUE(run_id, symbol, interval_s, open_time_ns)
        );
        CREATE INDEX IF NOT EXISTS idx_candles_run_time ON market_candles(run_id, symbol, interval_s, open_time_ns);

        CREATE TABLE IF NOT EXISTS prediction_inputs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            origin_ns INTEGER NOT NULL,
            target_ns INTEGER NOT NULL,
            captured_at_ns INTEGER NOT NULL,
            snapshot_json TEXT NOT NULL,
            snapshot_sha256 TEXT NOT NULL,
            UNIQUE(run_id, origin_ns)
        );

        CREATE TABLE IF NOT EXISTS agent_sessions (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            origin_ns INTEGER NOT NULL,
            target_ns INTEGER NOT NULL,
            prediction_input_id INTEGER,
            status TEXT NOT NULL,
            enqueued_at_ns INTEGER NOT NULL,
            processing_started_at_ns INTEGER,
            completed_at_ns INTEGER,
            queue_wait_ms REAL,
            inference_ms REAL,
            expired_at_enqueue INTEGER NOT NULL DEFAULT 0,
            error TEXT,
            partial INTEGER NOT NULL DEFAULT 0,
            queue_position INTEGER,
            FOREIGN KEY(prediction_input_id) REFERENCES prediction_inputs(id)
        );
        CREATE INDEX IF NOT EXISTS idx_sessions_run_status ON agent_sessions(run_id, status, origin_ns);

        CREATE TABLE IF NOT EXISTS llm_calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            session_id TEXT,
            purpose TEXT NOT NULL,
            agent_id TEXT,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            endpoint TEXT,
            request_json TEXT,
            prompt_sha256 TEXT,
            started_at_ns INTEGER NOT NULL,
            finished_at_ns INTEGER NOT NULL,
            latency_ms REAL NOT NULL,
            attempt INTEGER NOT NULL DEFAULT 1,
            http_status INTEGER,
            success INTEGER NOT NULL DEFAULT 0,
            error TEXT,
            raw_response TEXT,
            parsed_json TEXT,
            usage_json TEXT,
            request_id TEXT,
            prompt_bytes INTEGER,
            parse_status TEXT NOT NULL DEFAULT 'ok'
        );
        CREATE INDEX IF NOT EXISTS idx_llm_run_purpose ON llm_calls(run_id, purpose, started_at_ns);

        CREATE TABLE IF NOT EXISTS systemone_calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            prediction_id TEXT,
            model TEXT NOT NULL,
            endpoint TEXT,
            questions_sha256 TEXT,
            state_json TEXT NOT NULL,
            questions_json TEXT NOT NULL,
            raw_response TEXT,
            target_position TEXT,
            validity_score REAL,
            execution_quality REAL,
            choice_confidence REAL,
            latency_ms REAL NOT NULL,
            success INTEGER NOT NULL DEFAULT 0,
            error TEXT,
            started_at_ns INTEGER NOT NULL,
            finished_at_ns INTEGER NOT NULL,
            created_at_ns INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_systemone_run_time ON systemone_calls(run_id, created_at_ns);

        CREATE TABLE IF NOT EXISTS agent_predictions (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            prompt_sha256 TEXT,
            rendered_prompt TEXT,
            direction TEXT,
            expected_return REAL,
            confidence REAL,
            expected_volatility REAL,
            key_evidence_json TEXT,
            counter_evidence_json TEXT,
            invalidation_json TEXT,
            reasoning_summary TEXT,
            raw_output TEXT,
            status TEXT NOT NULL,
            started_at_ns INTEGER,
            completed_at_ns INTEGER,
            latency_ms REAL,
            error TEXT,
            llm_call_id INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_agent_pred_session ON agent_predictions(session_id, agent_id);

        CREATE TABLE IF NOT EXISTS aggregated_predictions (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            origin_ns INTEGER NOT NULL,
            available_at_ns INTEGER NOT NULL,
            target_ns INTEGER NOT NULL,
            status TEXT NOT NULL,
            direction TEXT NOT NULL,
            expected_return REAL NOT NULL,
            confidence REAL NOT NULL,
            expected_volatility REAL NOT NULL,
            agreement REAL NOT NULL,
            directional_counts_json TEXT,
            consensus_evidence_json TEXT,
            conflicting_evidence_json TEXT,
            uncertainty TEXT,
            reasoning_summary TEXT,
            deterministic_json TEXT,
            llm_raw_output TEXT,
            prompt_sha256 TEXT,
            latency_ms REAL,
            error TEXT,
            created_at_ns INTEGER NOT NULL,
            base_mid TEXT NOT NULL,
            base_bid TEXT NOT NULL,
            base_ask TEXT NOT NULL,
            snapshot_id INTEGER,
            directional_score REAL,
            neutral_ratio REAL,
            directional_participation REAL,
            directional_agreement REAL,
            expected_return_source TEXT,
            estimator_name TEXT,
            aggregator_parse_status TEXT NOT NULL DEFAULT 'ok'
        );
        CREATE INDEX IF NOT EXISTS idx_agg_run_origin ON aggregated_predictions(run_id, origin_ns);
        CREATE INDEX IF NOT EXISTS idx_agg_run_available ON aggregated_predictions(run_id, available_at_ns);

        CREATE TABLE IF NOT EXISTS role_outputs (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            role_id TEXT NOT NULL,
            choice TEXT,
            score REAL,
            signals_json TEXT,
            probabilities_json TEXT,
            parse_status TEXT NOT NULL DEFAULT 'ok',
            status TEXT NOT NULL,
            started_at_ns INTEGER,
            completed_at_ns INTEGER,
            latency_ms REAL,
            error TEXT,
            llm_call_id INTEGER,
            timed_out INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_role_outputs_session ON role_outputs(session_id, role_id);

        CREATE TABLE IF NOT EXISTS role_probability_scores (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            audit_id TEXT,
            role_id TEXT NOT NULL,
            sample_count INTEGER NOT NULL,
            brier REAL,
            log_loss REAL,
            accuracy REAL,
            weight_from REAL,
            weight_to REAL,
            created_at_ns INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_role_prob_scores_run ON role_probability_scores(run_id, role_id);

        CREATE TABLE IF NOT EXISTS role_weights (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            weights_json TEXT NOT NULL,
            applied_at_ns INTEGER NOT NULL,
            source_audit_id TEXT,
            UNIQUE(run_id, version)
        );

        CREATE TABLE IF NOT EXISTS role_weight_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            role_id TEXT NOT NULL,
            version_from INTEGER,
            version_to INTEGER,
            weight_from REAL,
            weight_to REAL,
            changed_at_ns INTEGER NOT NULL,
            audit_id TEXT
        );

        CREATE TABLE IF NOT EXISTS role_signal_evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            role_id TEXT NOT NULL,
            signal_id TEXT NOT NULL,
            verdict TEXT NOT NULL,
            evidence_json TEXT,
            evaluated_at_ns INTEGER NOT NULL,
            UNIQUE(session_id, role_id, signal_id)
        );

        CREATE TABLE IF NOT EXISTS session_mechanical_evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            aggregated_prediction_id TEXT,
            direction TEXT NOT NULL,
            base_price TEXT NOT NULL,
            realized_price TEXT,
            realized_return REAL,
            direction_correct INTEGER,
            price_deviation REAL,
            evaluated_at_ns INTEGER NOT NULL,
            UNIQUE(session_id, aggregated_prediction_id)
        );

        CREATE TABLE IF NOT EXISTS audits (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            started_at_ns INTEGER NOT NULL,
            completed_at_ns INTEGER,
            session_count INTEGER,
            result_json TEXT,
            status TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS weight_change_proposals (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            audit_id TEXT NOT NULL,
            proposal_json TEXT NOT NULL,
            applied INTEGER NOT NULL DEFAULT 0,
            created_at_ns INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS agent_agreement (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            agreement REAL NOT NULL,
            effective_agents REAL NOT NULL,
            mean_expected_return REAL NOT NULL,
            std_expected_return REAL NOT NULL,
            pairwise_sign_agreement REAL NOT NULL,
            votes_json TEXT NOT NULL,
            created_at_ns INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS prediction_evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            aggregated_prediction_id TEXT NOT NULL,
            agent_prediction_id TEXT NOT NULL DEFAULT '',
            horizon_s INTEGER NOT NULL,
            basis TEXT NOT NULL,
            price TEXT,
            price_ts_ns INTEGER,
            realized_return REAL,
            direction_correct INTEGER,
            expected_return_error REAL,
            range_error REAL,
            flip_time_ms INTEGER,
            evaluated_at_ns INTEGER NOT NULL,
            UNIQUE(aggregated_prediction_id, agent_prediction_id, horizon_s, basis)
        );
        CREATE INDEX IF NOT EXISTS idx_eval_run_pred ON prediction_evaluations(run_id, aggregated_prediction_id);

        CREATE TABLE IF NOT EXISTS decision_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            strategy TEXT NOT NULL,
            ts_ns INTEGER NOT NULL,
            prediction_id TEXT,
            market_tick_id INTEGER,
            quote_age_ms REAL,
            action TEXT NOT NULL,
            target_units INTEGER NOT NULL,
            current_units INTEGER NOT NULL,
            validity REAL,
            alignment REAL,
            expected_remaining_return REAL,
            llm_confidence REAL,
            execution_confidence REAL,
            reason_code TEXT NOT NULL,
            systemone_choice TEXT,
            systemone_validity REAL,
            systemone_execution_quality REAL,
            systemone_confidence_json TEXT,
            decision_latency_ms REAL,
            details_json TEXT,
            created_at_ns INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_decision_run_strategy ON decision_logs(run_id, strategy, ts_ns);

        CREATE TABLE IF NOT EXISTS virtual_accounts (
            run_id TEXT NOT NULL,
            strategy TEXT NOT NULL,
            initial_capital TEXT NOT NULL,
            cash TEXT NOT NULL,
            equity TEXT NOT NULL,
            realized_pnl TEXT NOT NULL,
            unrealized_pnl TEXT NOT NULL,
            day_key TEXT,
            day_start_equity TEXT,
            updated_at_ns INTEGER NOT NULL,
            PRIMARY KEY(run_id, strategy)
        );

        CREATE TABLE IF NOT EXISTS virtual_orders (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            strategy TEXT NOT NULL,
            prediction_id TEXT,
            decision_id INTEGER,
            ts_ns INTEGER NOT NULL,
            side TEXT NOT NULL,
            units INTEGER NOT NULL,
            requested_price TEXT,
            fill_price TEXT NOT NULL,
            spread_cost TEXT NOT NULL,
            slippage_cost TEXT NOT NULL,
            commission TEXT NOT NULL,
            status TEXT NOT NULL,
            reason TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_orders_run_strategy ON virtual_orders(run_id, strategy, ts_ns);

        CREATE TABLE IF NOT EXISTS virtual_positions (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            strategy TEXT NOT NULL,
            prediction_id TEXT,
            open_order_id TEXT,
            close_order_id TEXT,
            side TEXT NOT NULL,
            units INTEGER NOT NULL,
            entry_price TEXT NOT NULL,
            exit_price TEXT,
            entry_mid TEXT,
            exit_mid TEXT,
            opened_at_ns INTEGER NOT NULL,
            closed_at_ns INTEGER,
            stop_price TEXT,
            target_price TEXT,
            status TEXT NOT NULL,
            realized_pnl TEXT NOT NULL DEFAULT '0',
            close_reason TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_positions_run_strategy ON virtual_positions(run_id, strategy, status);

        CREATE TABLE IF NOT EXISTS trade_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            position_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            strategy TEXT NOT NULL,
            prediction_id TEXT,
            gross_pnl TEXT NOT NULL,
            costs TEXT NOT NULL,
            net_pnl TEXT NOT NULL,
            holding_ms INTEGER,
            mae TEXT,
            mfe TEXT,
            opened_at_ns INTEGER,
            closed_at_ns INTEGER,
            UNIQUE(position_id)
        );

        CREATE TABLE IF NOT EXISTS performance_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            strategy TEXT NOT NULL,
            ts_ns INTEGER NOT NULL,
            equity TEXT NOT NULL,
            cash TEXT NOT NULL,
            unrealized TEXT NOT NULL,
            realized TEXT NOT NULL,
            exposure REAL NOT NULL,
            drawdown REAL NOT NULL,
            position_units INTEGER NOT NULL,
            quote_mid TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_perf_run_strategy ON performance_snapshots(run_id, strategy, ts_ns);

        CREATE TABLE IF NOT EXISTS system_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            ts_ns INTEGER NOT NULL,
            ws_state TEXT,
            last_tick_age_ms REAL,
            queue_len INTEGER NOT NULL,
            inflight_sessions INTEGER NOT NULL,
            sessions_completed INTEGER NOT NULL,
            sessions_expired INTEGER NOT NULL,
            systemone_latency_ms REAL,
            decision_jitter_ms REAL,
            memory_mb REAL,
            details_json TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_system_run_time ON system_snapshots(run_id, ts_ns);

        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            ts_ns INTEGER NOT NULL,
            level TEXT NOT NULL,
            category TEXT NOT NULL,
            message TEXT NOT NULL,
            details_json TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_events_run_time ON events(run_id, ts_ns);

        CREATE TABLE IF NOT EXISTS data_quality_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            ts_ns INTEGER NOT NULL,
            kind TEXT NOT NULL,
            market_tick_id INTEGER,
            details_json TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_quality_run_time ON data_quality_events(run_id, ts_ns);

        CREATE TABLE IF NOT EXISTS snapshot_replay_points (
            replay_run_id TEXT NOT NULL,
            source_run_id TEXT NOT NULL,
            source_session_id TEXT NOT NULL,
            replay_session_id TEXT NOT NULL,
            origin_ns INTEGER NOT NULL,
            target_ns INTEGER NOT NULL,
            PRIMARY KEY (replay_run_id, source_session_id)
        );
        CREATE INDEX IF NOT EXISTS idx_replay_points_replay ON snapshot_replay_points(replay_run_id);
        CREATE INDEX IF NOT EXISTS idx_replay_points_source ON snapshot_replay_points(source_run_id);

        CREATE TABLE IF NOT EXISTS replay_runs (
            id TEXT PRIMARY KEY,
            source_run_id TEXT NOT NULL,
            mode TEXT NOT NULL,
            latency_mode TEXT NOT NULL,
            started_at_ns INTEGER NOT NULL,
            completed_at_ns INTEGER,
            status TEXT NOT NULL,
            result_json TEXT,
            error TEXT
        );

        PRAGMA user_version = 1;
        """
        with self._lock, self.conn:
            self.conn.executescript(schema)
        # Backward-compatible column additions (idempotent).
        additions = (
            ("agent_sessions", "role_weight_version", "TEXT"),
            ("llm_calls", "parse_status", "TEXT NOT NULL DEFAULT 'ok'"),
            ("llm_calls", "request_id", "TEXT"),
            ("llm_calls", "prompt_bytes", "INTEGER"),
            ("role_outputs", "probabilities_json", "TEXT"),
            ("role_outputs", "parse_status", "TEXT NOT NULL DEFAULT 'ok'"),
            ("market_ticks", "volume", "REAL"),
            ("market_candles", "volume", "REAL"),
            ("aggregated_predictions", "directional_score", "REAL"),
            ("aggregated_predictions", "neutral_ratio", "REAL"),
            ("aggregated_predictions", "directional_participation", "REAL"),
            ("aggregated_predictions", "directional_agreement", "REAL"),
            ("aggregated_predictions", "expected_return_source", "TEXT"),
            ("aggregated_predictions", "estimator_name", "TEXT"),
            ("aggregated_predictions", "aggregator_parse_status", "TEXT NOT NULL DEFAULT 'ok'"),
        )
        for table, column, declaration in additions:
            self._ensure_column(table, column, declaration)

    def _ensure_column(self, table: str, column: str, declaration: str) -> None:
        columns = {
            str(row["name"])
            for row in self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column in columns:
            return
        try:
            with self._lock, self.conn:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")
        except sqlite3.OperationalError:
            pass

    def get_prediction_inputs(self, run_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        sql = """SELECT id, run_id, origin_ns, target_ns, captured_at_ns, snapshot_json, snapshot_sha256
                   FROM prediction_inputs WHERE run_id=? ORDER BY origin_ns ASC"""
        params: list[Any] = [run_id]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        return [dict(r) for r in self._rows(sql, params)]

    def get_prediction_input_by_origin(self, run_id: str, origin_ns: int) -> dict[str, Any] | None:
        return self._row(
            """SELECT id, run_id, origin_ns, target_ns, captured_at_ns, snapshot_json, snapshot_sha256
               FROM prediction_inputs WHERE run_id=? AND origin_ns=?""",
            (run_id, int(origin_ns)),
        )

    def insert_snapshot_replay_points(self, rows: Sequence[tuple[str, str, str, str, int, int]]) -> int:
        with self._lock, self.conn:
            cur = self.conn.executemany(
                """INSERT OR IGNORE INTO snapshot_replay_points
                   (replay_run_id, source_run_id, source_session_id, replay_session_id, origin_ns, target_ns)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                rows,
            )
            return cur.rowcount

    def get_snapshot_replay_points(self, replay_run_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows(
            """SELECT replay_run_id, source_run_id, source_session_id, replay_session_id, origin_ns, target_ns
               FROM snapshot_replay_points WHERE replay_run_id=? ORDER BY origin_ns""",
            (replay_run_id,),
        )]

    def create_replay(self, replay_id: str, source_run_id: str, mode: str, latency_mode: str, started_at_ns: int) -> None:
        self._write(
            "INSERT INTO replay_runs (id, source_run_id, mode, latency_mode, started_at_ns, status) VALUES (?, ?, ?, ?, ?, 'RUNNING')",
            (replay_id, source_run_id, mode, latency_mode, int(started_at_ns)),
        )

    def complete_replay(self, replay_id: str, *, result_json: str | None = None, error: str | None = None) -> None:
        from .models import now_ns

        self._write(
            """UPDATE replay_runs SET completed_at_ns=?, status=CASE WHEN ? IS NULL THEN 'COMPLETED' ELSE 'FAILED' END,
               result_json=?, error=? WHERE id=?""",
            (now_ns(), error, result_json, error, replay_id),
        )

    # ------------------------------------------------------------------ #
    # Generic helpers
    # ------------------------------------------------------------------ #

    def _write(self, sql: str, params: Sequence[Any] = ()) -> int:
        with self._lock, self.conn:
            cur = self.conn.execute(sql, params)
            return int(cur.lastrowid or 0)

    def _rows(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self.conn.execute(sql, params).fetchall())

    def _row(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self.conn.execute(sql, params).fetchone()

    # ------------------------------------------------------------------ #
    # Runs and prompts
    # ------------------------------------------------------------------ #

    def create_run(self, run_id: str, config: ExperimentConfig, code_version: str) -> None:
        from .models import now_ns

        ts = now_ns()
        self._write(
            """INSERT INTO experiment_runs
               (id,name,variant,replicate,status,started_at_ns,last_heartbeat_ns,config_path,
                config_hash,config_json,code_version,market_provider,symbol,notes,created_at_ns)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id,
                config.run.name,
                config.run.variant,
                config.run.replicate,
                "RUNNING",
                ts,
                ts,
                str(config.config_path),
                config.config_hash(),
                _json(config.redacted_dump()),
                code_version,
                config.market.provider,
                config.market.symbol,
                config.run.notes,
                ts,
            ),
        )

    def update_run_status(self, run_id: str, status: str, stop_reason: str | None = None) -> None:
        from .models import now_ns

        self._write(
            "UPDATE experiment_runs SET status=?, stopped_at_ns=?, stop_reason=? WHERE id=?",
            (status, now_ns(), stop_reason, run_id),
        )

    def heartbeat(self, run_id: str) -> None:
        from .models import now_ns

        self._write("UPDATE experiment_runs SET last_heartbeat_ns=? WHERE id=?", (now_ns(), run_id))

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self._row("SELECT * FROM experiment_runs WHERE id=?", (run_id,))
        return dict(row) if row else None

    def latest_run(self) -> dict[str, Any] | None:
        row = self._row("SELECT * FROM experiment_runs ORDER BY started_at_ns DESC LIMIT 1")
        return dict(row) if row else None

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows("SELECT * FROM experiment_runs ORDER BY started_at_ns DESC LIMIT ?", (limit,))]

    def save_prompt(self, run_id: str, role: str, path: str, sha256: str, text: str) -> None:
        from .models import now_ns

        self._write(
            """INSERT OR IGNORE INTO prompt_versions(run_id,role,path,sha256,text,loaded_at_ns)
               VALUES (?,?,?,?,?,?)""",
            (run_id, role, path, sha256, text, now_ns()),
        )

    # ------------------------------------------------------------------ #
    # Market data
    # ------------------------------------------------------------------ #

    def insert_tick(self, run_id: str, quote: Quote, connection_id: int | None = None) -> int:
        return self._write(
            """INSERT INTO market_ticks
               (run_id,symbol,bid,ask,spread,mid,market_ts_ns,received_ts_ns,status,source,
                is_valid,anomaly_reason,connection_id,volume)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id,
                quote.symbol,
                _d(quote.bid),
                _d(quote.ask),
                _d(quote.spread),
                _d(quote.mid),
                quote.market_ts_ns,
                quote.received_ts_ns,
                quote.status,
                quote.source,
                1 if quote.is_valid else 0,
                quote.anomaly_reason,
                connection_id,
                quote.volume,
            ),
        )

    def upsert_candle(self, run_id: str, candle: Candle) -> None:
        self._write(
            """INSERT INTO market_candles
               (run_id,symbol,interval_s,open_time_ns,open,high,low,close,bid_close,ask_close,
                tick_count,complete,source,volume)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(run_id,symbol,interval_s,open_time_ns) DO UPDATE SET
                 open=excluded.open, high=excluded.high, low=excluded.low, close=excluded.close,
                 bid_close=excluded.bid_close, ask_close=excluded.ask_close,
                 tick_count=excluded.tick_count, complete=excluded.complete, source=excluded.source,
                 volume=excluded.volume""",
            (
                run_id,
                candle.symbol,
                candle.interval_s,
                candle.open_time_ns,
                _d(candle.open),
                _d(candle.high),
                _d(candle.low),
                _d(candle.close),
                _d(candle.bid_close),
                _d(candle.ask_close),
                candle.tick_count,
                1 if candle.complete else 0,
                candle.source,
                candle.volume,
            ),
        )

    def _row_to_candle(self, row: sqlite3.Row) -> Candle:
        return Candle(
            symbol=row["symbol"],
            interval_s=row["interval_s"],
            open_time_ns=row["open_time_ns"],
            open=Decimal(row["open"]),
            high=Decimal(row["high"]),
            low=Decimal(row["low"]),
            close=Decimal(row["close"]),
            tick_count=row["tick_count"],
            complete=bool(row["complete"]),
            source=row["source"],
            bid_close=Decimal(row["bid_close"]) if row["bid_close"] else None,
            ask_close=Decimal(row["ask_close"]) if row["ask_close"] else None,
            volume=float(row["volume"]) if row["volume"] is not None else None,
        )

    def get_candles(
        self,
        run_id: str,
        symbol: str,
        interval_s: int,
        before_ns: int | None = None,
        limit: int | None = None,
    ) -> list[Candle]:
        sql = "SELECT * FROM market_candles WHERE run_id=? AND symbol=? AND interval_s=? AND complete=1"
        params: list[Any] = [run_id, symbol, interval_s]
        if before_ns is not None:
            sql += " AND (open_time_ns + interval_s*1000000000) <= ?"
            params.append(before_ns)
        sql += " ORDER BY open_time_ns DESC"
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._rows(sql, params)
        return [self._row_to_candle(r) for r in reversed(rows)]

    def get_tick_at_or_before(self, run_id: str, ts_ns: int, valid_only: bool = True) -> dict[str, Any] | None:
        sql = "SELECT * FROM market_ticks WHERE run_id=? AND received_ts_ns<=?"
        if valid_only:
            sql += " AND is_valid=1"
        sql += " ORDER BY received_ts_ns DESC LIMIT 1"
        row = self._row(sql, (run_id, ts_ns))
        return dict(row) if row else None

    def get_tick_at_or_after(self, run_id: str, ts_ns: int, valid_only: bool = True) -> dict[str, Any] | None:
        sql = "SELECT * FROM market_ticks WHERE run_id=? AND received_ts_ns>=?"
        if valid_only:
            sql += " AND is_valid=1"
        sql += " ORDER BY received_ts_ns ASC LIMIT 1"
        row = self._row(sql, (run_id, ts_ns))
        return dict(row) if row else None

    def get_ticks_between(
        self, run_id: str, start_ns: int, end_ns: int, valid_only: bool = True, limit: int | None = None
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM market_ticks WHERE run_id=? AND received_ts_ns>=? AND received_ts_ns<=?"
        params: list[Any] = [run_id, start_ns, end_ns]
        if valid_only:
            sql += " AND is_valid=1"
        sql += " ORDER BY received_ts_ns ASC"
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        return [dict(r) for r in self._rows(sql, params)]

    def latest_tick(self, run_id: str) -> dict[str, Any] | None:
        row = self._row(
            "SELECT * FROM market_ticks WHERE run_id=? ORDER BY received_ts_ns DESC LIMIT 1", (run_id,)
        )
        return dict(row) if row else None

    def latest_candles(self, run_id: str, symbol: str, interval_s: int, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._rows(
            """SELECT * FROM market_candles WHERE run_id=? AND symbol=? AND interval_s=?
               ORDER BY open_time_ns DESC LIMIT ?""",
            (run_id, symbol, interval_s, limit),
        )
        return [dict(r) for r in reversed(rows)]

    def save_quality_event(
        self, run_id: str, kind: str, details: dict[str, Any], market_tick_id: int | None = None
    ) -> None:
        from .models import now_ns

        self._write(
            "INSERT INTO data_quality_events(run_id,ts_ns,kind,market_tick_id,details_json) VALUES (?,?,?,?,?)",
            (run_id, now_ns(), kind, market_tick_id, _json(details)),
        )

    def save_event(
        self, run_id: str, level: str, category: str, message: str, details: dict[str, Any] | None = None
    ) -> None:
        from .models import now_ns

        self._write(
            "INSERT INTO events(run_id,ts_ns,level,category,message,details_json) VALUES (?,?,?,?,?,?)",
            (run_id, now_ns(), level, category, message, _json(details or {})),
        )

    # ------------------------------------------------------------------ #
    # Prediction pipeline
    # ------------------------------------------------------------------ #

    def create_prediction_input(
        self,
        run_id: str,
        origin_ns: int,
        target_ns: int,
        captured_at_ns: int,
        snapshot: dict[str, Any],
        sha256: str,
    ) -> int:
        return self._write(
            """INSERT INTO prediction_inputs
               (run_id,origin_ns,target_ns,captured_at_ns,snapshot_json,snapshot_sha256)
               VALUES (?,?,?,?,?,?)""",
            (run_id, origin_ns, target_ns, captured_at_ns, _json(snapshot), sha256),
        )

    def get_prediction_input(self, input_id: int) -> dict[str, Any] | None:
        row = self._row("SELECT * FROM prediction_inputs WHERE id=?", (input_id,))
        if not row:
            return None
        data = dict(row)
        data["snapshot"] = _loads(data.pop("snapshot_json"), {})
        return data

    def create_session(
        self,
        session_id: str,
        run_id: str,
        origin_ns: int,
        target_ns: int,
        prediction_input_id: int,
        enqueued_at_ns: int,
        expired: bool,
        queue_position: int | None,
    ) -> None:
        self._write(
            """INSERT INTO agent_sessions
               (id,run_id,origin_ns,target_ns,prediction_input_id,status,enqueued_at_ns,
                expired_at_enqueue,queue_position)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                session_id,
                run_id,
                origin_ns,
                target_ns,
                prediction_input_id,
                SessionStatus.QUEUED.value,
                enqueued_at_ns,
                1 if expired else 0,
                queue_position,
            ),
        )

    def update_session(self, session_id: str, **fields: Any) -> None:
        if not fields:
            return
        allowed = {
            "status",
            "processing_started_at_ns",
            "completed_at_ns",
            "queue_wait_ms",
            "inference_ms",
            "error",
            "partial",
            "queue_position",
        }
        clean = {k: v for k, v in fields.items() if k in allowed}
        if not clean:
            return
        assignments = ", ".join(f"{k}=?" for k in clean)
        self._write(f"UPDATE agent_sessions SET {assignments} WHERE id=?", (*clean.values(), session_id))

    # ------------------------------------------------------------------ #
    # Role outputs / weights / evaluations
    # ------------------------------------------------------------------ #
    def save_role_output(
        self,
        *,
        output_id: str,
        run_id: str,
        session_id: str,
        role_id: str,
        choice: str | None,
        score: float | None,
        signals: list[dict[str, Any]] | None,
        status: str,
        started_at_ns: int | None,
        completed_at_ns: int | None,
        latency_ms: float | None,
        error: str | None,
        llm_call_id: int | None,
        timed_out: bool = False,
        probabilities: dict[str, float] | None = None,
        parse_status: str = "ok",
    ) -> None:
        import json as _json

        self._write(
            """INSERT INTO role_outputs
               (id,run_id,session_id,role_id,choice,score,signals_json,probabilities_json,parse_status,
                status,started_at_ns,completed_at_ns,latency_ms,error,llm_call_id,timed_out)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                output_id,
                run_id,
                session_id,
                role_id,
                choice,
                score,
                _json.dumps(signals or [], sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str),
                _json.dumps(probabilities or {}, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str),
                parse_status,
                status,
                started_at_ns,
                completed_at_ns,
                latency_ms,
                error,
                llm_call_id,
                1 if timed_out else 0,
            ),
        )

    def get_role_outputs(self, session_id: str) -> list[dict[str, Any]]:
        import json as _json

        rows = self._rows("SELECT * FROM role_outputs WHERE session_id=? ORDER BY role_id", (session_id,))
        result = []
        for row in rows:
            data = dict(row)
            data["signals"] = _json.loads(data.pop("signals_json") or "[]")
            data["probabilities"] = _json.loads(data.pop("probabilities_json") or "{}")
            result.append(data)
        return result

    def matured_role_probability_samples(self, run_id: str, as_of_ns: int) -> list[dict[str, Any]]:
        """Role probability outputs joined to matured realized session outcomes."""
        import json as _json

        rows = self._rows(
            """SELECT ro.role_id, ro.choice, ro.probabilities_json,
                      ro.status AS ro_status, ro.parse_status AS ro_parse_status,
                      s.target_ns, sme.realized_return
               FROM role_outputs ro
               JOIN agent_sessions s ON s.id = ro.session_id
               JOIN session_mechanical_evaluations sme ON sme.session_id = ro.session_id
               WHERE ro.run_id=? AND s.target_ns<=? AND sme.realized_return IS NOT NULL
               ORDER BY s.target_ns""",
            (run_id, as_of_ns),
        )
        result = []
        for row in rows:
            data = dict(row)
            data["probabilities"] = _json.loads(data.pop("probabilities_json") or "{}")
            result.append(data)
        return result

    def save_role_weight(
        self,
        *,
        weight_id: str,
        run_id: str,
        version: int,
        weights: dict[str, float],
        applied_at_ns: int,
        source_audit_id: str | None = None,
    ) -> None:
        import json as _json

        self._write(
            """INSERT OR REPLACE INTO role_weights
               (id,run_id,version,weights_json,applied_at_ns,source_audit_id)
               VALUES (?,?,?,?,?,?)""",
            (
                weight_id,
                run_id,
                version,
                _json.dumps(weights, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str),
                applied_at_ns,
                source_audit_id,
            ),
        )

    def get_latest_role_weight(self, run_id: str) -> dict[str, Any] | None:
        import json as _json

        row = self._row(
            "SELECT * FROM role_weights WHERE run_id=? ORDER BY version DESC LIMIT 1", (run_id,)
        )
        if not row:
            return None
        data = dict(row)
        data["weights"] = _json.loads(data.pop("weights_json") or "{}")
        return data

    def save_role_signal_evaluation(
        self,
        *,
        run_id: str,
        session_id: str,
        role_id: str,
        signal_id: str,
        verdict: str,
        evidence: dict[str, Any] | None = None,
    ) -> None:
        import json as _json
        from .models import now_ns

        self._write(
            """INSERT OR IGNORE INTO role_signal_evaluations
               (run_id,session_id,role_id,signal_id,verdict,evidence_json,evaluated_at_ns)
               VALUES (?,?,?,?,?,?,?)""",
            (
                run_id,
                session_id,
                role_id,
                signal_id,
                verdict,
                _json.dumps(evidence or {}, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str),
                now_ns(),
            ),
        )

    def get_role_signal_evaluations(self, session_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows(
            "SELECT * FROM role_signal_evaluations WHERE session_id=? ORDER BY role_id, signal_id", (session_id,)
        )]

    def save_session_mechanical_evaluation(
        self,
        *,
        run_id: str,
        session_id: str,
        aggregated_prediction_id: str | None,
        direction: str,
        base_price: str,
        realized_price: str | None,
        realized_return: float | None,
        direction_correct: bool | None,
        price_deviation: float | None,
    ) -> None:
        from .models import now_ns

        self._write(
            """INSERT OR IGNORE INTO session_mechanical_evaluations
               (run_id,session_id,aggregated_prediction_id,direction,base_price,realized_price,
                realized_return,direction_correct,price_deviation,evaluated_at_ns)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id,
                session_id,
                aggregated_prediction_id,
                direction,
                base_price,
                realized_price,
                realized_return,
                None if direction_correct is None else (1 if direction_correct else 0),
                price_deviation,
                now_ns(),
            ),
        )

    def save_audit(
        self,
        *,
        audit_id: str,
        run_id: str,
        started_at_ns: int,
        completed_at_ns: int | None,
        session_count: int | None,
        result: dict[str, Any] | None,
        status: str,
    ) -> None:
        import json as _json

        self._write(
            """INSERT OR REPLACE INTO audits
               (id,run_id,started_at_ns,completed_at_ns,session_count,result_json,status)
               VALUES (?,?,?,?,?,?,?)""",
            (
                audit_id,
                run_id,
                started_at_ns,
                completed_at_ns,
                session_count,
                _json.dumps(result or {}, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str),
                status,
            ),
        )

    def save_llm_call(
        self,
        *,
        run_id: str,
        session_id: str | None,
        purpose: str,
        agent_id: str | None,
        provider: str,
        model: str,
        endpoint: str | None,
        request_json: str,
        prompt_sha256: str | None,
        started_at_ns: int,
        finished_at_ns: int,
        latency_ms: float,
        attempt: int,
        http_status: int | None,
        success: bool,
        error: str | None,
        raw_response: str,
        parsed: dict[str, Any] | None,
        usage: dict[str, Any] | None,
        parse_status: str = "ok",
        request_id: str | None = None,
        prompt_bytes: int | None = None,
    ) -> int:
        return self._write(
            """INSERT INTO llm_calls
               (run_id,session_id,purpose,agent_id,provider,model,endpoint,request_json,prompt_sha256,
                started_at_ns,finished_at_ns,latency_ms,attempt,http_status,success,error,raw_response,
                parsed_json,usage_json,parse_status,request_id,prompt_bytes)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id,
                session_id,
                purpose,
                agent_id,
                provider,
                model,
                endpoint,
                request_json,
                prompt_sha256,
                started_at_ns,
                finished_at_ns,
                latency_ms,
                attempt,
                http_status,
                1 if success else 0,
                error,
                raw_response,
                _json(parsed) if parsed is not None else None,
                _json(usage or {}),
                parse_status,
                request_id,
                prompt_bytes,
            ),
        )

    def save_agent_prediction(
        self,
        *,
        prediction_id: str,
        run_id: str,
        session_id: str,
        agent_id: str,
        prompt_sha256: str | None,
        rendered_prompt: str | None,
        output: dict[str, Any] | None,
        raw_output: str,
        status: str,
        started_at_ns: int | None,
        completed_at_ns: int | None,
        latency_ms: float | None,
        error: str | None,
        llm_call_id: int | None,
    ) -> None:
        out = output or {}
        self._write(
            """INSERT INTO agent_predictions
               (id,run_id,session_id,agent_id,prompt_sha256,rendered_prompt,direction,expected_return,
                confidence,expected_volatility,key_evidence_json,counter_evidence_json,invalidation_json,
                reasoning_summary,raw_output,status,started_at_ns,completed_at_ns,latency_ms,error,llm_call_id)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                prediction_id,
                run_id,
                session_id,
                agent_id,
                prompt_sha256,
                rendered_prompt,
                out.get("direction"),
                out.get("expected_return"),
                out.get("confidence"),
                out.get("expected_volatility"),
                _json(out.get("key_evidence", [])),
                _json(out.get("counter_evidence", [])),
                _json(out.get("invalidation_conditions", [])),
                out.get("reasoning_summary"),
                raw_output,
                status,
                started_at_ns,
                completed_at_ns,
                latency_ms,
                error,
                llm_call_id,
            ),
        )

    def get_agent_predictions(self, session_id: str) -> list[dict[str, Any]]:
        rows = self._rows(
            "SELECT * FROM agent_predictions WHERE session_id=? ORDER BY agent_id", (session_id,)
        )
        result: list[dict[str, Any]] = []
        for row in rows:
            data = dict(row)
            data["key_evidence"] = _loads(data.pop("key_evidence_json"), [])
            data["counter_evidence"] = _loads(data.pop("counter_evidence_json"), [])
            data["invalidation_conditions"] = _loads(data.pop("invalidation_json"), [])
            result.append(data)
        return result

    def save_aggregated_prediction(self, prediction: dict[str, Any]) -> None:
        self._write(
            """INSERT INTO aggregated_predictions
               (id,run_id,session_id,origin_ns,available_at_ns,target_ns,status,direction,expected_return,
                confidence,expected_volatility,agreement,directional_counts_json,consensus_evidence_json,
                conflicting_evidence_json,uncertainty,reasoning_summary,deterministic_json,llm_raw_output,
                prompt_sha256,latency_ms,error,created_at_ns,base_mid,base_bid,base_ask,snapshot_id,
                directional_score,neutral_ratio,directional_participation,directional_agreement,
                expected_return_source,estimator_name,aggregator_parse_status)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                prediction["id"],
                prediction["run_id"],
                prediction["session_id"],
                prediction["origin_ns"],
                prediction["available_at_ns"],
                prediction["target_ns"],
                prediction["status"],
                prediction["direction"],
                prediction["expected_return"],
                prediction["confidence"],
                prediction["expected_volatility"],
                prediction["agreement"],
                _json(prediction.get("directional_counts", {})),
                _json(prediction.get("consensus_evidence", [])),
                _json(prediction.get("conflicting_evidence", [])),
                prediction.get("uncertainty", ""),
                prediction.get("reasoning_summary", ""),
                _json(prediction.get("deterministic", {})),
                prediction.get("llm_raw_output"),
                prediction.get("prompt_sha256"),
                prediction.get("latency_ms"),
                prediction.get("error"),
                prediction["created_at_ns"],
                str(prediction["base_mid"]),
                str(prediction["base_bid"]),
                str(prediction["base_ask"]),
                prediction.get("snapshot_id"),
                prediction.get("directional_score"),
                prediction.get("neutral_ratio"),
                prediction.get("directional_participation"),
                prediction.get("directional_agreement"),
                prediction.get("expected_return_source"),
                prediction.get("estimator_name"),
                prediction.get("aggregator_parse_status", "ok"),
            ),
        )

    def save_agent_agreement(
        self,
        run_id: str,
        session_id: str,
        agreement: float,
        effective_agents: float,
        mean_expected_return: float,
        std_expected_return: float,
        pairwise_sign_agreement: float,
        votes: dict[str, Any],
    ) -> None:
        from .models import now_ns

        self._write(
            """INSERT INTO agent_agreement
               (run_id,session_id,agreement,effective_agents,mean_expected_return,std_expected_return,
                pairwise_sign_agreement,votes_json,created_at_ns)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                run_id,
                session_id,
                agreement,
                effective_agents,
                mean_expected_return,
                std_expected_return,
                pairwise_sign_agreement,
                _json(votes),
                now_ns(),
            ),
        )

    def latest_aggregated_prediction(self, run_id: str) -> dict[str, Any] | None:
        row = self._row(
            "SELECT * FROM aggregated_predictions WHERE run_id=? ORDER BY origin_ns DESC LIMIT 1", (run_id,)
        )
        return dict(row) if row else None

    def active_aggregated_prediction(self, run_id: str, at_ns: int) -> dict[str, Any] | None:
        row = self._row(
            """SELECT * FROM aggregated_predictions
               WHERE run_id=? AND status='ACTIVE' AND available_at_ns<=? AND target_ns>?
               ORDER BY origin_ns DESC LIMIT 1""",
            (run_id, at_ns, at_ns),
        )
        return dict(row) if row else None

    def expire_predictions(self, run_id: str, at_ns: int) -> None:
        """Mark predictions whose target has passed as EXPIRED.

        The decision engine still checks target_ns independently, so this is a
        status/audit transition and never a substitute for the trading gate.
        """
        self._write(
            """UPDATE aggregated_predictions SET status='EXPIRED'
               WHERE run_id=? AND status='ACTIVE' AND target_ns<=?""",
            (run_id, at_ns),
        )

    def recent_aggregated_predictions(self, run_id: str, limit: int = 2000) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._rows(
                "SELECT * FROM aggregated_predictions WHERE run_id=? ORDER BY origin_ns ASC LIMIT ?",
                (run_id, limit),
            )
        ]

    def get_sessions(self, run_id: str, limit: int = 5000) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._rows(
                "SELECT * FROM agent_sessions WHERE run_id=? ORDER BY origin_ns ASC LIMIT ?",
                (run_id, limit),
            )
        ]

    def get_llm_calls(self, run_id: str, purpose: str | None = None, limit: int = 10000) -> list[dict[str, Any]]:
        sql = "SELECT * FROM llm_calls WHERE run_id=?"
        params: list[Any] = [run_id]
        if purpose:
            sql += " AND purpose=?"
            params.append(purpose)
        sql += " ORDER BY started_at_ns ASC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self._rows(sql, params)]

    def get_systemone_calls(self, run_id: str, limit: int = 10000) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._rows(
                "SELECT * FROM systemone_calls WHERE run_id=? ORDER BY created_at_ns ASC LIMIT ?",
                (run_id, limit),
            )
        ]

    def get_systemone_latencies(self, run_id: str) -> list[float]:
        return [
            float(r["latency_ms"])
            for r in self._rows(
                "SELECT latency_ms FROM systemone_calls WHERE run_id=? AND success=1", (run_id,)
            )
        ]

    def aggregate_eval_metrics(self, run_id: str) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._rows(
                """SELECT horizon_s, basis, COUNT(*) AS n,
                          AVG(direction_correct) AS accuracy,
                          AVG(ABS(expected_return_error)) AS mean_abs_error,
                          AVG(range_error) AS mean_range_error,
                          AVG(realized_return) AS mean_realized_return
                   FROM prediction_evaluations
                   WHERE run_id=? AND agent_prediction_id=''
                   GROUP BY horizon_s, basis ORDER BY horizon_s""",
                (run_id,),
            )
        ]

    def agent_eval_metrics(self, run_id: str) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._rows(
                """SELECT p.agent_id, e.horizon_s, COUNT(*) AS n,
                          AVG(e.direction_correct) AS accuracy,
                          AVG(ABS(e.expected_return_error)) AS mean_abs_error
                   FROM prediction_evaluations e
                   JOIN agent_predictions p ON p.id=e.agent_prediction_id
                   WHERE e.run_id=? AND e.agent_prediction_id<>''
                   GROUP BY p.agent_id, e.horizon_s ORDER BY p.agent_id, e.horizon_s""",
                (run_id,),
            )
        ]

    def decision_reason_counts(self, run_id: str) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._rows(
                """SELECT strategy, action, reason_code, COUNT(*) AS n
                   FROM decision_logs WHERE run_id=?
                   GROUP BY strategy, action, reason_code ORDER BY strategy, n DESC""",
                (run_id,),
            )
        ]

    def get_events(self, run_id: str, level: str | None = None, limit: int = 2000) -> list[dict[str, Any]]:
        sql = "SELECT * FROM events WHERE run_id=?"
        params: list[Any] = [run_id]
        if level:
            sql += " AND level=?"
            params.append(level)
        sql += " ORDER BY ts_ns DESC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self._rows(sql, params)]

    def count_data_quality(self, run_id: str) -> dict[str, int]:
        rows = self._rows(
            "SELECT kind, COUNT(*) AS n FROM data_quality_events WHERE run_id=? GROUP BY kind", (run_id,)
        )
        return {r["kind"]: r["n"] for r in rows}

    def get_prompt_versions(self, run_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows("SELECT * FROM prompt_versions WHERE run_id=? ORDER BY role", (run_id,))]

    def get_latest_decisions(self, run_id: str, limit: int = 30) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows(
            "SELECT * FROM decision_logs WHERE run_id=? ORDER BY ts_ns DESC LIMIT ?", (run_id, limit)
        )]

    def get_replays(self, source_run_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if source_run_id:
            rows = self._rows(
                "SELECT * FROM replay_runs WHERE source_run_id=? ORDER BY started_at_ns DESC LIMIT ?",
                (source_run_id, limit),
            )
        else:
            rows = self._rows(
                "SELECT * FROM replay_runs ORDER BY started_at_ns DESC LIMIT ?", (limit,)
            )
        return [dict(r) for r in rows]

    def get_aggregated_prediction(self, prediction_id: str) -> dict[str, Any] | None:
        row = self._row("SELECT * FROM aggregated_predictions WHERE id=?", (prediction_id,))
        return dict(row) if row else None

    def aggregated_predictions_for_eval(self, run_id: str, now_ns_value: int) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._rows(
                """SELECT * FROM aggregated_predictions
                   WHERE run_id=? AND target_ns<=?
                   ORDER BY origin_ns ASC""",
                (run_id, now_ns_value),
            )
        ]

    def agent_predictions_for_eval(self, run_id: str, now_ns_value: int) -> list[dict[str, Any]]:
        rows = self._rows(
            """SELECT p.*, s.origin_ns, s.target_ns, i.snapshot_json, i.id AS input_id
               FROM agent_predictions p
               JOIN agent_sessions s ON s.id = p.session_id
               JOIN prediction_inputs i ON i.id = s.prediction_input_id
               WHERE p.run_id=? AND s.target_ns<=? AND p.status='OK'
               ORDER BY s.origin_ns ASC""",
            (run_id, now_ns_value),
        )
        result = []
        for row in rows:
            data = dict(row)
            data["snapshot"] = _loads(data.pop("snapshot_json"), {})
            result.append(data)
        return result

    def matured_prediction_samples(self, run_id: str, as_of_ns: int) -> list[dict[str, Any]]:
        """Matured aggregated predictions joined to their snapshot and realized return.

        Builds the raw material for the walk-forward training set of the
        configured expected-return estimator. `realized_return` is filled in by
        the Evaluator; callers must exclude synthetic data themselves.
        """
        import json as _json

        rows = self._rows(
            """SELECT p.id, p.origin_ns, p.target_ns,
                      i.snapshot_json, p.deterministic_json,
                      sme.realized_return
                 FROM aggregated_predictions p
                 JOIN prediction_inputs i ON i.id = p.snapshot_id
                 LEFT JOIN session_mechanical_evaluations sme
                       ON sme.aggregated_prediction_id = p.id
                WHERE p.run_id=? AND p.target_ns<=?
                ORDER BY p.origin_ns ASC""",
            (run_id, as_of_ns),
        )
        result = []
        for row in rows:
            data = dict(row)
            det = _json.loads(data.pop("deterministic_json") or "{}")
            data["snapshot"] = _loads(data.pop("snapshot_json"), {})
            data["data_quality"] = str(det.get("data_quality") or "unknown")
            data["real_frac"] = det.get("real_frac")
            data["missing_fields"] = list(det.get("missing_fields") or [])
            result.append(data)
        return result

    def save_evaluation(
        self,
        *,
        run_id: str,
        aggregated_prediction_id: str,
        agent_prediction_id: str,
        horizon_s: int,
        basis: str,
        price: str | None,
        price_ts_ns: int | None,
        realized_return: float | None,
        direction_correct: bool | None,
        expected_return_error: float | None,
        range_error: float | None,
        flip_time_ms: int | None,
    ) -> None:
        from .models import now_ns

        self._write(
            """INSERT OR IGNORE INTO prediction_evaluations
               (run_id,aggregated_prediction_id,agent_prediction_id,horizon_s,basis,price,price_ts_ns,
                realized_return,direction_correct,expected_return_error,range_error,flip_time_ms,evaluated_at_ns)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id,
                aggregated_prediction_id,
                agent_prediction_id,
                horizon_s,
                basis,
                price,
                price_ts_ns,
                realized_return,
                None if direction_correct is None else (1 if direction_correct else 0),
                expected_return_error,
                range_error,
                flip_time_ms,
                now_ns(),
            ),
        )

    # ------------------------------------------------------------------ #
    # Decisions, trading, performance
    # ------------------------------------------------------------------ #

    def save_decision_log(
        self,
        *,
        run_id: str,
        strategy: str,
        ts_ns: int,
        prediction_id: str | None,
        market_tick_id: int | None,
        quote_age_ms: float,
        action: str,
        target_units: int,
        current_units: int,
        validity: float,
        alignment: float,
        expected_remaining_return: float,
        llm_confidence: float,
        execution_confidence: float,
        reason_code: str,
        systemone_choice: str | None,
        systemone_validity: float | None,
        systemone_execution_quality: float | None,
        systemone_confidence: dict[str, Any],
        decision_latency_ms: float,
        details: dict[str, Any],
    ) -> int:
        from .models import now_ns

        return self._write(
            """INSERT INTO decision_logs
               (run_id,strategy,ts_ns,prediction_id,market_tick_id,quote_age_ms,action,target_units,
                current_units,validity,alignment,expected_remaining_return,llm_confidence,
                execution_confidence,reason_code,systemone_choice,systemone_validity,
                systemone_execution_quality,systemone_confidence_json,decision_latency_ms,
                details_json,created_at_ns)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id,
                strategy,
                ts_ns,
                prediction_id,
                market_tick_id,
                quote_age_ms,
                action,
                target_units,
                current_units,
                validity,
                alignment,
                expected_remaining_return,
                llm_confidence,
                execution_confidence,
                reason_code,
                systemone_choice,
                systemone_validity,
                systemone_execution_quality,
                _json(systemone_confidence),
                decision_latency_ms,
                _json(details),
                now_ns(),
            ),
        )

    def update_decision_log(
        self,
        decision_id: int,
        *,
        action: str,
        target_units: int,
        reason_code: str,
        details: dict[str, Any],
    ) -> None:
        self._write(
            "UPDATE decision_logs SET action=?,target_units=?,reason_code=?,details_json=? WHERE id=?",
            (action, target_units, reason_code, _json(details), decision_id),
        )

    def save_systemone_call(
        self,
        *,
        run_id: str,
        prediction_id: str | None,
        model: str,
        endpoint: str | None,
        questions_sha256: str,
        state: dict[str, Any],
        questions: dict[str, Any],
        raw_response: dict[str, Any] | None,
        target_position: str | None,
        validity_score: float,
        execution_quality: float,
        choice_confidence: float,
        latency_ms: float,
        success: bool,
        error: str | None,
        started_at_ns: int,
        finished_at_ns: int,
    ) -> int:
        from .models import now_ns

        return self._write(
            """INSERT INTO systemone_calls
               (run_id,prediction_id,model,endpoint,questions_sha256,state_json,questions_json,
                raw_response,target_position,validity_score,execution_quality,choice_confidence,
                latency_ms,success,error,started_at_ns,finished_at_ns,created_at_ns)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id,
                prediction_id,
                model,
                endpoint,
                questions_sha256,
                _json(state),
                _json(questions),
                _json(raw_response) if raw_response is not None else None,
                target_position,
                validity_score,
                execution_quality,
                choice_confidence,
                latency_ms,
                1 if success else 0,
                error,
                started_at_ns,
                finished_at_ns,
                now_ns(),
            ),
        )

    def upsert_account(
        self,
        run_id: str,
        strategy: str,
        initial_capital: Decimal,
        cash: Decimal,
        equity: Decimal,
        realized_pnl: Decimal,
        unrealized_pnl: Decimal,
        day_key: str,
        day_start_equity: Decimal,
    ) -> None:
        from .models import now_ns

        self._write(
            """INSERT INTO virtual_accounts
               (run_id,strategy,initial_capital,cash,equity,realized_pnl,unrealized_pnl,day_key,
                day_start_equity,updated_at_ns)
               VALUES (?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(run_id,strategy) DO UPDATE SET
                 cash=excluded.cash, equity=excluded.equity, realized_pnl=excluded.realized_pnl,
                 unrealized_pnl=excluded.unrealized_pnl, day_key=excluded.day_key,
                 day_start_equity=excluded.day_start_equity, updated_at_ns=excluded.updated_at_ns""",
            (
                run_id,
                strategy,
                str(initial_capital),
                str(cash),
                str(equity),
                str(realized_pnl),
                str(unrealized_pnl),
                day_key,
                str(day_start_equity),
                now_ns(),
            ),
        )

    def get_accounts(self, run_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows("SELECT * FROM virtual_accounts WHERE run_id=? ORDER BY strategy", (run_id,))]

    def save_order(self, order: dict[str, Any]) -> None:
        self._write(
            """INSERT INTO virtual_orders
               (id,run_id,strategy,prediction_id,decision_id,ts_ns,side,units,requested_price,fill_price,
                spread_cost,slippage_cost,commission,status,reason)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                order["id"],
                order["run_id"],
                order["strategy"],
                order.get("prediction_id"),
                order.get("decision_id"),
                order["ts_ns"],
                order["side"],
                order["units"],
                order.get("requested_price"),
                order["fill_price"],
                order["spread_cost"],
                order["slippage_cost"],
                order["commission"],
                order.get("status", "FILLED"),
                order.get("reason"),
            ),
        )

    def save_position(self, position: Position, run_id: str) -> None:
        self._write(
            """INSERT INTO virtual_positions
               (id,run_id,strategy,prediction_id,open_order_id,close_order_id,side,units,entry_price,
                exit_price,entry_mid,exit_mid,opened_at_ns,closed_at_ns,status,realized_pnl,close_reason)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                position.id,
                run_id,
                position.strategy,
                position.prediction_id,
                position.open_order_id,
                position.close_order_id,
                position.side.value,
                position.units,
                str(position.entry_price),
                str(position.exit_price) if position.exit_price is not None else None,
                str(position.entry_mid) if position.entry_mid is not None else None,
                str(position.exit_mid) if position.exit_mid is not None else None,
                position.opened_at_ns,
                position.closed_at_ns,
                position.status,
                str(position.realized_pnl),
                position.close_reason,
            ),
        )

    def update_position_closed(self, position: Position) -> None:
        self._write(
            """UPDATE virtual_positions SET exit_price=?,exit_mid=?,closed_at_ns=?,close_order_id=?,
               status=?,realized_pnl=?,close_reason=? WHERE id=?""",
            (
                str(position.exit_price) if position.exit_price is not None else None,
                str(position.exit_mid) if position.exit_mid is not None else None,
                position.closed_at_ns,
                position.close_order_id,
                position.status,
                str(position.realized_pnl),
                position.close_reason,
                position.id,
            ),
        )

    def save_trade_result(
        self,
        *,
        position_id: str,
        run_id: str,
        strategy: str,
        prediction_id: str | None,
        gross_pnl: Decimal,
        costs: Decimal,
        net_pnl: Decimal,
        holding_ms: int | None,
        mae: Decimal | None,
        mfe: Decimal | None,
        opened_at_ns: int | None,
        closed_at_ns: int | None,
    ) -> None:
        self._write(
            """INSERT OR IGNORE INTO trade_results
               (position_id,run_id,strategy,prediction_id,gross_pnl,costs,net_pnl,holding_ms,mae,mfe,
                opened_at_ns,closed_at_ns)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                position_id,
                run_id,
                strategy,
                prediction_id,
                str(gross_pnl),
                str(costs),
                str(net_pnl),
                holding_ms,
                str(mae) if mae is not None else None,
                str(mfe) if mfe is not None else None,
                opened_at_ns,
                closed_at_ns,
            ),
        )

    def save_performance(
        self,
        *,
        run_id: str,
        strategy: str,
        ts_ns: int,
        equity: Decimal,
        cash: Decimal,
        unrealized: Decimal,
        realized: Decimal,
        exposure: float,
        drawdown: float,
        position_units: int,
        quote_mid: Decimal | None,
    ) -> None:
        self._write(
            """INSERT INTO performance_snapshots
               (run_id,strategy,ts_ns,equity,cash,unrealized,realized,exposure,drawdown,position_units,quote_mid)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id,
                strategy,
                ts_ns,
                str(equity),
                str(cash),
                str(unrealized),
                str(realized),
                exposure,
                drawdown,
                position_units,
                str(quote_mid) if quote_mid is not None else None,
            ),
        )

    def save_system_snapshot(
        self,
        *,
        run_id: str,
        ts_ns: int,
        ws_state: str | None,
        last_tick_age_ms: float | None,
        queue_len: int,
        inflight_sessions: int,
        sessions_completed: int,
        sessions_expired: int,
        systemone_latency_ms: float | None,
        decision_jitter_ms: float | None,
        memory_mb: float | None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self._write(
            """INSERT INTO system_snapshots
               (run_id,ts_ns,ws_state,last_tick_age_ms,queue_len,inflight_sessions,sessions_completed,
                sessions_expired,systemone_latency_ms,decision_jitter_ms,memory_mb,details_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id,
                ts_ns,
                ws_state,
                last_tick_age_ms,
                queue_len,
                inflight_sessions,
                sessions_completed,
                sessions_expired,
                systemone_latency_ms,
                decision_jitter_ms,
                memory_mb,
                _json(details or {}),
            ),
        )

    def save_replay(
        self,
        replay_id: str,
        source_run_id: str,
        mode: str,
        latency_mode: str,
        started_at_ns: int,
        status: str,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        completed_at_ns: int | None = None,
    ) -> None:
        self._write(
            """INSERT INTO replay_runs
               (id,source_run_id,mode,latency_mode,started_at_ns,completed_at_ns,status,result_json,error)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                replay_id,
                source_run_id,
                mode,
                latency_mode,
                started_at_ns,
                completed_at_ns,
                status,
                _json(result) if result is not None else None,
                error,
            ),
        )

    # ------------------------------------------------------------------ #
    # Read helpers for CLI/reports
    # ------------------------------------------------------------------ #

    def get_decision_logs(self, run_id: str, strategy: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        sql = "SELECT * FROM decision_logs WHERE run_id=?"
        params: list[Any] = [run_id]
        if strategy:
            sql += " AND strategy=?"
            params.append(strategy)
        sql += " ORDER BY ts_ns DESC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self._rows(sql, params)]

    def get_orders(self, run_id: str, strategy: str | None = None, limit: int = 1000) -> list[dict[str, Any]]:
        sql = "SELECT * FROM virtual_orders WHERE run_id=?"
        params: list[Any] = [run_id]
        if strategy:
            sql += " AND strategy=?"
            params.append(strategy)
        sql += " ORDER BY ts_ns ASC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self._rows(sql, params)]

    def get_positions(
        self, run_id: str, strategy: str | None = None, status: str | None = None, limit: int = 1000
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM virtual_positions WHERE run_id=?"
        params: list[Any] = [run_id]
        if strategy:
            sql += " AND strategy=?"
            params.append(strategy)
        if status:
            sql += " AND status=?"
            params.append(status)
        sql += " ORDER BY opened_at_ns ASC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self._rows(sql, params)]

    def get_trade_results(self, run_id: str, strategy: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM trade_results WHERE run_id=?"
        params: list[Any] = [run_id]
        if strategy:
            sql += " AND strategy=?"
            params.append(strategy)
        sql += " ORDER BY closed_at_ns ASC"
        return [dict(r) for r in self._rows(sql, params)]

    def get_performance(self, run_id: str, strategy: str | None = None, limit: int = 100000) -> list[dict[str, Any]]:
        sql = "SELECT * FROM performance_snapshots WHERE run_id=?"
        params: list[Any] = [run_id]
        if strategy:
            sql += " AND strategy=?"
            params.append(strategy)
        sql += " ORDER BY ts_ns ASC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self._rows(sql, params)]

    def get_aggregated_predictions(self, run_id: str, limit: int = 1000) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._rows(
                "SELECT * FROM aggregated_predictions WHERE run_id=? ORDER BY origin_ns DESC LIMIT ?",
                (run_id, limit),
            )
        ]

    def get_evaluations(self, run_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows("SELECT * FROM prediction_evaluations WHERE run_id=?", (run_id,))]

    def get_evaluations_for_cache(self) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._rows(
                "SELECT aggregated_prediction_id, agent_prediction_id, horizon_s, basis FROM prediction_evaluations"
            )
        ]

    def get_agreements(self, run_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in self._rows("SELECT * FROM agent_agreement WHERE run_id=?", (run_id,))]

    def get_system_snapshots(self, run_id: str, limit: int = 100000) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._rows(
                "SELECT * FROM system_snapshots WHERE run_id=? ORDER BY ts_ns ASC LIMIT ?", (run_id, limit)
            )
        ]

    def get_llm_calls(self, run_id: str, purpose: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM llm_calls WHERE run_id=?"
        params: list[Any] = [run_id]
        if purpose:
            sql += " AND purpose=?"
            params.append(purpose)
        sql += " ORDER BY started_at_ns ASC"
        rows = []
        for r in self._rows(sql, params):
            row = dict(r)
            try:
                row["usage"] = json.loads(row.pop("usage_json") or "{}")
            except json.JSONDecodeError:
                row["usage"] = {}
            rows.append(row)
        return rows

    def get_llm_latencies(self, run_id: str, purpose: str | None = None) -> list[float]:
        sql = "SELECT latency_ms FROM llm_calls WHERE run_id=? AND success=1"
        params: list[Any] = [run_id]
        if purpose:
            sql += " AND purpose=?"
            params.append(purpose)
        return [float(r["latency_ms"]) for r in self._rows(sql, params)]

    def get_session_latencies(self, run_id: str) -> list[float]:
        rows = self._rows(
            "SELECT inference_ms FROM agent_sessions WHERE run_id=? AND inference_ms IS NOT NULL", (run_id,)
        )
        return [float(r["inference_ms"]) for r in rows]

    def count_sessions(self, run_id: str) -> dict[str, int]:
        rows = self._rows(
            "SELECT status, COUNT(*) AS n FROM agent_sessions WHERE run_id=? GROUP BY status", (run_id,)
        )
        return {r["status"]: r["n"] for r in rows}

    def count_predictions(self, run_id: str) -> dict[str, int]:
        rows = self._rows(
            "SELECT status, COUNT(*) AS n FROM aggregated_predictions WHERE run_id=? GROUP BY status", (run_id,)
        )
        return {r["status"]: r["n"] for r in rows}

    def prune(self, run_id: str | None = None) -> None:
        """Delete high-volume raw data for a run. Predictions/trades are retained."""
        with self._lock, self.conn:
            if run_id:
                self.conn.execute("DELETE FROM market_ticks WHERE run_id=?", (run_id,))
                self.conn.execute("DELETE FROM market_candles WHERE run_id=?", (run_id,))
                self.conn.execute("DELETE FROM decision_logs WHERE run_id=?", (run_id,))
                self.conn.execute("DELETE FROM performance_snapshots WHERE run_id=?", (run_id,))
                self.conn.execute("DELETE FROM system_snapshots WHERE run_id=?", (run_id,))
            else:
                self.conn.execute("DELETE FROM market_ticks")
                self.conn.execute("DELETE FROM market_candles")
                self.conn.execute("DELETE FROM decision_logs")
                self.conn.execute("DELETE FROM performance_snapshots")
                self.conn.execute("DELETE FROM system_snapshots")

    def table_counts(self) -> dict[str, int]:
        names = [
            r["name"]
            for r in self._rows(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        return {name: int(self._row(f"SELECT COUNT(*) AS n FROM {name}")["n"]) for name in names}

    def vacuum(self) -> None:
        with self._lock:
            self.conn.execute("VACUUM")
