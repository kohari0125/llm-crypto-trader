from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from . import __version__
from .config import ExperimentConfig, load_config
from .llm import make_chat_client, make_llm_attempt_recorder
from .models import now_ns
from .prompts import PromptRegistry
from .role_pipeline import RolePipeline
from .storage import Database, new_id
from .systemone import make_systemone_client

logger = logging.getLogger(__name__)

SNAPSHOT_REPLAY_VARIANT = "snapshot-replay"


def config_from_stored_json(config_json: str) -> ExperimentConfig:
    """Rebuild the experiment config that produced a run."""
    return ExperimentConfig.model_validate(json.loads(config_json))


def apply_overrides(
    cfg: ExperimentConfig,
    *,
    roles_batch: str | None = None,
    integration_payload: str | None = None,
) -> ExperimentConfig:
    if roles_batch is None and integration_payload is None:
        return cfg
    update: dict[str, str] = {}
    if roles_batch is not None:
        update["roles_batch"] = roles_batch
    if integration_payload is not None:
        update["integration_payload"] = integration_payload
    return cfg.model_copy(update={"prediction": cfg.prediction.model_copy(update=update)})


class SnapshotReplayRunner:
    """Re-execute the LLM pipeline against stored snapshots, offline.

    No market feed, broker, or orders are involved; the snapshot IS the only
    input.  Timestamps (``origin_ns``/``target_ns``/``captured_at_ns``) and the
    prediction horizon are preserved exactly; predictions in the replay run
    therefore become EXPIRED immediately by design.  Evaluation against the
    *source* run's tick history happens on demand via
    ``Evaluator.evaluate_run(replay_id, market_run_id=source_run_id)``.
    """

    def __init__(self, config: ExperimentConfig, db: Database, source_run_id: str) -> None:
        self.config = config
        self.db = db
        self.source_run_id = source_run_id

    async def run(
        self,
        *,
        max_sessions: int | None = None,
        session_ids: list[str] | None = None,
        roles_batch: str | None = None,
        integration_payload: str | None = None,
        decision_model: str | None = None,
        config_path: str | None = None,
        config: ExperimentConfig | None = None,
    ) -> str:
        source = self.db.get_run(self.source_run_id)
        if source is None:
            raise ValueError(f"source run not found: {self.source_run_id}")

        if config is not None:
            # Callers that resolved a config themselves (e.g. the model sweep
            # with --base-url) must win; re-loading from disk would drop those
            # overrides.
            base_cfg = config
            if base_cfg.market.symbol != source.get("symbol"):
                logger.warning(
                    "replay config symbol %r differs from source symbol %r; comparison will mix asset classes",
                    base_cfg.market.symbol, source.get("symbol"),
                )
        elif config_path is not None:
            base_cfg = load_config(config_path)
            if base_cfg.market.symbol != source.get("symbol"):
                logger.warning(
                    "replay config symbol %r differs from source symbol %r; comparison will mix asset classes",
                    base_cfg.market.symbol, source.get("symbol"),
                )
        else:
            base_cfg = config_from_stored_json(source["config_json"])
            # Stored JSON drops the runtime path fields; restore them so prompt
            # resolution (relative to the original config dir) keeps working.
            source_config_path = source.get("config_path")
            if source_config_path:
                from pathlib import Path as _Path

                cfg_path = _Path(source_config_path).resolve()
                base_cfg = base_cfg.model_copy(
                    update={
                        "config_path": cfg_path,
                        "config_dir": cfg_path.parent,
                        "project_dir": cfg_path.parent.parent,
                    }
                )
        replay_cfg = apply_overrides(base_cfg, roles_batch=roles_batch, integration_payload=integration_payload)
        if decision_model is not None:
            replay_cfg = replay_cfg.model_copy(
                update={"decision": replay_cfg.decision.model_copy(update={"model": decision_model})}
            )
        # Replays can never touch live markets: pin the market to synthetic
        # so even a mis-wired call cannot reach the exchange.
        replay_cfg = self._pin_market_offline(replay_cfg)

        replay_id = new_id("run")
        replay_cfg = replay_cfg.model_copy(
            update={
                "run": replay_cfg.run.model_copy(
                    update={
                        "name": f"{replay_cfg.run.name}-snapshot-replay",
                        "variant": SNAPSHOT_REPLAY_VARIANT,
                        "notes": f"Snapshot replay of {self.source_run_id}",
                    }
                )
            }
        )

        started_at_ns = now_ns()
        self.db.create_run(replay_id, replay_cfg, __version__)
        self.db.create_replay(replay_id, self.source_run_id, "snapshot", "source", started_at_ns)
        self.db.save_event(
            replay_id, "INFO", "replay", "snapshot replay started",
            {"source_run_id": self.source_run_id, "config_hash": None},
        )

        chat_client = make_chat_client(
            replay_cfg.llm,
            recorder=make_llm_attempt_recorder(self.db, replay_id),
        )
        systemone = make_systemone_client(replay_cfg.decision, seed=replay_cfg.run.seed)
        registry = PromptRegistry.load(replay_cfg)
        registry.persist(self.db, replay_id)

        pipeline = RolePipeline(
            config=replay_cfg,
            db=self.db,
            run_id=replay_id,
            registry=registry,
            chat_client=chat_client,
            systemone_client=systemone,
        )

        try:
            inputs = self.db.get_prediction_inputs(self.source_run_id, limit=max_sessions)
            if session_ids:
                wanted = {str(s) for s in session_ids}
                inputs = [row for row in inputs if str(row.get("origin_ns")) in wanted]

            source_sessions = {
                int(row["origin_ns"]): str(row["id"])
                for row in self.db._rows(
                    "SELECT id, origin_ns FROM agent_sessions WHERE run_id=?", (self.source_run_id,)
                )
            }

            await pipeline.start()
            links: list[tuple[str, str, str, str, int, int]] = []
            enqueued = 0
            for row in inputs:
                origin_ns = int(row["origin_ns"])
                target_ns = int(row["target_ns"])
                captured_at_ns = int(row["captured_at_ns"])
                try:
                    snapshot = json.loads(row["snapshot_json"])
                except json.JSONDecodeError as exc:
                    logger.warning("skipping unparsable snapshot for origin_ns=%s: %s", origin_ns, exc)
                    continue
                replay_session_id = pipeline.enqueue(
                    origin_ns=origin_ns,
                    target_ns=target_ns,
                    snapshot=snapshot,
                    captured_at_ns=captured_at_ns,
                )
                if replay_session_id is not None:
                    enqueued += 1
                    source_session_id = source_sessions.get(origin_ns)
                    if source_session_id is not None:
                        links.append(
                            (replay_id, self.source_run_id, source_session_id,
                             replay_session_id, origin_ns, target_ns)
                        )
            idle = await pipeline.wait_idle(timeout_s=600.0)
            if not idle:
                logger.warning("replay pipeline did not become idle within 600s")

            inserted = self.db.insert_snapshot_replay_points(links) if links else 0
            preds = [p for p in self.db.get_aggregated_predictions(replay_id)]
            self.db.heartbeat(replay_id)
            self.db.update_run_status(replay_id, "COMPLETED", "snapshot_replay_complete")
            summary = {
                "enqueued": enqueued,
                "linked_points": inserted,
                "predictions": len(preds),
                "expired": sum(1 for p in preds if p.get("status") == "EXPIRED"),
                "config_path": config_path,
                "roles_batch": replay_cfg.prediction.roles_batch,
                "integration_payload": replay_cfg.prediction.integration_payload,
                "snapshot_count": len(inputs),
            }
            self.db.complete_replay(replay_id, result_json=json.dumps(summary, sort_keys=True), error=None)
            self.db.save_event(
                replay_id, "INFO", "replay", "snapshot replay finished",
                {"predictions": summary["predictions"], "linked_points": summary["linked_points"]},
            )
            return replay_id
        except Exception as exc:
            logger.exception("snapshot replay failed")
            try:
                self.db.complete_replay(replay_id, result_json=json.dumps({"enqueued_error": repr(exc)}), error=repr(exc))
                self.db.heartbeat(replay_id)
                self.db.update_run_status(replay_id, "FAILED", "snapshot_replay_exception")
            except Exception:
                logger.exception("could not record replay failure in database")
            raise
        finally:
            try:
                await pipeline.stop(drain=True, timeout_s=30.0)
            except Exception:
                pass
            try:
                await chat_client.close()
            except Exception:
                pass
            try:
                await systemone.close()
            except Exception:
                pass

    @staticmethod
    def _pin_market_offline(cfg: ExperimentConfig) -> ExperimentConfig:
        """Ensure a replay cannot reference a live market end-to-end."""
        return cfg.model_copy(
            update={"market": cfg.market.model_copy(update={"provider": "synthetic"})}
        )
