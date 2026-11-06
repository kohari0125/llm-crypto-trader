from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import ExperimentConfig, canonical_json, load_decision_questions, sha256_text
from .storage import Database


@dataclass(slots=True)
class PromptRegistry:
    common_text: str
    # Asset-agnostic framing for the refreshed role pipeline. Kept separate from
    # ``common_text`` (the legacy, asset-specific BTCUSD prompt) so its "neutral
    # by default" bias is not injected into role prompts and cancelling the
    # Aggressiveness thresholds.
    role_common_text: str = ""
    agent_texts: dict[str, str] = field(default_factory=dict)
    role_texts: dict[str, str] = field(default_factory=dict)
    aggregator_text: str = ""
    decision_questions_text: str = ""
    decision_questions: dict[str, Any] = field(default_factory=dict)
    paths: dict[str, str] = field(default_factory=dict)
    hashes: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, config: ExperimentConfig) -> "PromptRegistry":
        common_path = config.common_prompt_path()
        common_text = common_path.read_text(encoding="utf-8").strip()
        agent_texts: dict[str, str] = {}
        paths: dict[str, str] = {"_common": str(common_path)}
        hashes: dict[str, str] = {"_common": sha256_text(common_text)}
        role_common_path = config.role_common_prompt_path()
        role_common_text = (
            role_common_path.read_text(encoding="utf-8").strip()
            if role_common_path.is_file()
            else ""
        )
        paths["_role_common"] = str(role_common_path)
        hashes["_role_common"] = sha256_text(role_common_text)
        for agent in config.enabled_agents:
            path = config.agent_prompt_path(agent)
            text = path.read_text(encoding="utf-8").strip()
            agent_texts[agent.id] = text
            paths[agent.id] = str(path)
            hashes[agent.id] = sha256_text(text)
        role_texts: dict[str, str] = {}
        for role in config.enabled_roles:
            path = config.role_prompt_path(role)
            text = path.read_text(encoding="utf-8").strip()
            role_texts[role.id] = text
            paths[role.id] = str(path)
            hashes[role.id] = sha256_text(text)
        aggregator_path = config.aggregator_prompt_path()
        aggregator_text = aggregator_path.read_text(encoding="utf-8").strip()
        paths["aggregator"] = str(aggregator_path)
        hashes["aggregator"] = sha256_text(aggregator_text)
        questions_path = config.questions_path()
        questions_text = questions_path.read_text(encoding="utf-8").strip()
        questions = load_decision_questions(config)
        paths["decision_questions"] = str(questions_path)
        hashes["decision_questions"] = sha256_text(questions_text)
        return cls(
            common_text=common_text,
            role_common_text=role_common_text,
            agent_texts=agent_texts,
            role_texts=role_texts,
            aggregator_text=aggregator_text,
            decision_questions_text=questions_text,
            decision_questions=questions,
            paths=paths,
            hashes=hashes,
        )

    def persist(self, db: Database, run_id: str) -> None:
        db.save_prompt(run_id, "_common", self.paths["_common"], self.hashes["_common"], self.common_text)
        if self.role_common_text:
            db.save_prompt(
                run_id, "_role_common", self.paths["_role_common"], self.hashes["_role_common"], self.role_common_text
            )
        for agent_id, text in self.agent_texts.items():
            db.save_prompt(run_id, agent_id, self.paths[agent_id], self.hashes[agent_id], text)
        for role_id, text in self.role_texts.items():
            db.save_prompt(run_id, role_id, self.paths[role_id], self.hashes[role_id], text)
        db.save_prompt(
            run_id,
            "aggregator",
            self.paths["aggregator"],
            self.hashes["aggregator"],
            self.aggregator_text,
        )
        db.save_prompt(
            run_id,
            "decision_questions",
            self.paths["decision_questions"],
            self.hashes["decision_questions"],
            self.decision_questions_text,
        )

    def render_agent(self, agent_id: str, snapshot: dict[str, Any]) -> str:
        role = self.agent_texts[agent_id]
        snapshot_json = canonical_json(snapshot)
        return f"""{self.common_text}

## Your assigned analysis lens: {agent_id}

{role}

## Fixed market snapshot (identical for every agent)

```json
{snapshot_json}
```

Return exactly one JSON object conforming to the server-side schema. Do not wrap it
in Markdown fences. Do not add commentary outside the JSON object. Do not put literal
double quotation marks inside string values -- paraphrase or escape them."""

    def render_role(
        self,
        role_id: str,
        snapshot: dict[str, Any],
        field_specs: list["RoleFieldSpec"] | None = None,
    ) -> str:
        role = self.role_texts[role_id]
        # Use minimal snapshot when field specs are provided (Case B).
        missing: list[str] = []
        if field_specs:
            from .indicators import build_role_snapshot_with_missing
            effective, missing = build_role_snapshot_with_missing(snapshot, field_specs)
        else:
            effective = snapshot
        snapshot_json = canonical_json(effective)
        data_notes = snapshot.get("data_notes", {}) if isinstance(snapshot, dict) else {}
        quality = data_notes.get("data_quality", "unknown")
        real_frac = data_notes.get("real_frac")
        notes_lines = [f"Data quality: {quality}"]
        if real_frac is not None:
            notes_lines.append(f"Real-market source fraction: {real_frac}")
        if data_notes.get("sources"):
            notes_lines.append(f"Sources: {', '.join(data_notes['sources'])}")
        if missing:
            notes_lines.append(
                "MISSING FIELDS (treat as unavailable, do not invent values): "
                + ", ".join(f"`{path}`" for path in missing)
            )
        if quality in {"synthetic", "mixed"}:
            notes_lines.append(
                "Some or all inputs are synthetic; lower confidence and avoid "
                "inferring real-market direction from fabricated data."
            )
        notes = "\n".join(notes_lines)
        return f"""{self.role_common_text}

## Your assigned role: {role_id}

{role}

## Data quality and missing fields

{notes}

## Fixed market snapshot (identical for every role)

```json
{snapshot_json}
```

Return exactly one JSON object conforming to the server-side schema. Do not wrap it
in Markdown fences. Do not add commentary outside the JSON object. Do not put literal
double quotation marks inside string values -- paraphrase or escape them."""

    def render_aggregator(self, payload: dict[str, Any]) -> str:
        payload_json = canonical_json(payload)
        return f"""{self.aggregator_text}

## Aggregation input (deterministic code computations + verbatim agent outputs)

```json
{payload_json}
```

Return exactly one JSON object conforming to the server-side schema. Do not wrap it
in Markdown fences. Do not add commentary outside the JSON object. Do not put literal
double quotation marks inside string values -- paraphrase or escape them."""

    def agent_prompt_hash(self, agent_id: str, rendered: str) -> str:
        _ = agent_id
        return sha256_text(rendered)

    def file_hash(self, key: str) -> str:
        return self.hashes[key]
