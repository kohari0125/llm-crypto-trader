"""System One model sweep: replay a source run's snapshots through candidate models.

Discovers models from the source config's System One endpoint, lets the user
pick candidates interactively (or via ``--models``), probes each candidate with
one tiny ``ask_role`` call, then replays the source snapshots through it and
reports per-model metrics against the unmodified source (d1-2b) baseline.

The tool never touches trading gates; snapshots are read-only inputs, replays
run under ``decision.provider`` as configured, and every replay links back to
the source via ``snapshot_replay_points``.
"""

from __future__ import annotations

import asyncio
import httpx
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DecisionConfig, ExperimentConfig, load_config
from .replay_compare import _mid_pct, _round_trip_cost_rate
from .snapshot_replay import SnapshotReplayRunner
from .storage import Database
from .systemone import SystemOneRequest, make_systemone_client

__all__ = ["sweep_models"]

_PROBE_QUESTIONS = {"role_output": {"instructions": "Pick one of UP, DOWN, or NEUTRAL."}}
_PROBE_STATE = {"role_id": "sweep_probe", "snapshot": {"quote": {"spread_pips": 1.0}}}


def _utcnow_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _base_url(config: ExperimentConfig, override: str | None) -> str:
    return override or config.decision.base_url


def models_endpoint(base_url: str) -> list[str]:
    """GET {base}/models (with a /v1 fallback) and return model ids, or [] on any error."""
    base = base_url.rstrip("/")
    candidates = [f"{base}/models"]
    if not base.endswith("/v1"):
        candidates.append(f"{base}/v1/models")
    for url in candidates:
        try:
            response = httpx.get(url, timeout=5.0)
            body = response.json()
        except Exception:
            continue
        data = body.get("data") if isinstance(body, dict) else None
        if isinstance(data, list):
            ids = [str(m.get("id") or "") for m in data if isinstance(m, dict)]
            return [i for i in ids if i]
    return []



def prompt_select(discovered: list[str], baseline: str) -> list[str]:
    """Interactive checkbox-style selection. Returns the chosen model ids."""
    print("Discovered System One models at the source endpoint:")
    for i, name in enumerate(discovered, 1):
        marker = " (baseline / source)" if name == baseline else ""
        print(f"  {i:2d}. {name}{marker}")
    while True:
        raw = input(
            "Choose models to test (comma-separated numbers or ids,"
            " 'a' = all, 'q' = abort): "
        ).strip()
        if raw.lower() == "q":
            raise SystemExit("aborted by user")
        if raw.lower() == "a":
            return list(discovered)
        chosen: list[str] = []
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            if token.isdigit():
                idx = int(token)
                if 1 <= idx <= len(discovered):
                    chosen.append(discovered[idx - 1])
                continue
            if token in discovered:
                chosen.append(token)
        if chosen:
            return chosen


async def probe_model(
    cfg: DecisionConfig,
    model: str,
    *,
    timeout_s: float = 20.0,
    client_factory: Any = None,
) -> tuple[bool, str]:
    """One tiny System One call; True iff the endpoint accepts the model."""
    factory = client_factory or make_systemone_client
    decision = cfg.model_copy(update={"model": model, "timeout_ms": int(timeout_s * 1000)})
    client = factory(decision, seed=None)

    try:
        answer = await client.ask_role(SystemOneRequest(state=_PROBE_STATE, questions=_PROBE_QUESTIONS))
    except Exception as exc:
        if asyncio.iscoroutinefunction(getattr(client, "close", None)):
            await client.close()
        return False, f"{type(exc).__name__}: {exc}"
    if asyncio.iscoroutinefunction(getattr(client, "close", None)):
        await client.close()
    if getattr(answer, "error", None):
        return False, str(answer.error)
    output = getattr(answer, "output", None)
    if output is None:
        return False, "empty answer"
    return True, ""


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _row_metrics(db: Database, run_id: str) -> dict[str, Any]:
    calls = db.get_llm_calls(run_id)
    latencies = [float(c["latency_ms"]) for c in calls]
    failures = sum(1 for c in calls if int(c.get("success") or 0) != 1)
    tokens = {"input": 0, "output": 0, "cached": 0}
    for c in calls:
        usage = c.get("usage") or {}
        tokens["input"] += int(usage.get("prompt_tokens") or 0)
        tokens["output"] += int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        tokens["cached"] += int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
    return {
        "llm_calls": len(calls),
        "llm_failures": failures,
        "llm_latency_p50_ms": _mid_pct(latencies, 50),
        "llm_latency_p95_ms": _mid_pct(latencies, 95),
        "input_tokens": tokens["input"],
        "output_tokens": tokens["output"],
        "cached_input_tokens": tokens["cached"],
    }


def joined_eligibility(db: Database, run_id: str) -> float | None:
    rows = db._rows(
        """SELECT json_extract(deterministic_json, '$.signal.eligible') AS eligible
             FROM aggregated_predictions WHERE run_id=?""",
        (run_id,),
    )
    n = len(rows)
    elig = sum(1 for r in rows if r["eligible"] in (1, True, "true"))
    return (elig / n) if n else None


def joined_accepted(db: Database, run_id: str) -> float | None:
    rows = db._rows(
        """SELECT llm_raw_output FROM aggregated_predictions WHERE run_id=?""",
        (run_id,),
    )
    hits = 0
    total = 0
    for row in rows:
        raw = row["llm_raw_output"]
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("candidate_accepted"), bool):
            total += 1
            hits += 1 if obj["candidate_accepted"] else 0
    return (hits / total) if total else None


def _aggregate_matches(
    db: Database,
    source_run_id: str,
    replay_run_id: str,
) -> dict[str, Any]:
    joined = db._rows(
        """SELECT p.origin_ns,
                   s.direction AS src_direction, r.direction AS rpl_direction,
                   s.deterministic_json AS src_det, r.deterministic_json AS rpl_det,
                   s.directional_participation AS src_participation,
                   r.directional_participation AS rpl_participation
               FROM snapshot_replay_points p
               JOIN aggregated_predictions s ON s.session_id = p.source_session_id
               JOIN aggregated_predictions r ON r.session_id = p.replay_session_id
              WHERE p.source_run_id=? AND p.replay_run_id=?
              ORDER BY p.origin_ns""",
        (source_run_id, replay_run_id),
    )

    def _det(raw: Any) -> dict[str, Any]:
        try:
            return json.loads(raw) if isinstance(raw, str) and raw.strip() else {}
        except json.JSONDecodeError:
            return {}

    pp_src, pp_rpl = [], []
    acc_src, acc_rpl = 0, 0
    elig_src = elig_rpl = 0
    for row in joined:
        src_det, rpl_det = _det(row["src_det"]), _det(row["rpl_det"])
        pp_src.append(float(row["src_participation"] or 0))
        pp_rpl.append(float(row["rpl_participation"] or 0))
        if src_det.get("candidate_accepted") is True:
            acc_src += 1
        if rpl_det.get("candidate_accepted") is True:
            acc_rpl += 1
        if (src_det.get("signal") or {}).get("eligible"):
            elig_src += 1
        if (rpl_det.get("signal") or {}).get("eligible"):
            elig_rpl += 1
    n = len(joined)
    return {
        "points": n,
        "source_participation_mean": _mean(pp_src),
        "replay_participation_mean": _mean(pp_rpl),
        "source_eligible": elig_src,
        "replay_eligible": elig_rpl,
        "source_accepted": acc_src,
        "replay_accepted": acc_rpl,
        "source_eligible_frac": (elig_src / n) if n else 0.0,
        "replay_eligible_frac": (elig_rpl / n) if n else 0.0,
        "source_accepted_frac": (acc_src / n) if n else 0.0,
        "replay_accepted_frac": (acc_rpl / n) if n else 0.0,
    }


def _direction_hit_rate(db: Database, run_id: str) -> dict[int, dict[str, Any]]:
    eval_rows = [
        r for r in db.get_evaluations(run_id)
        if str(r.get("agent_prediction_id") or "") == ""
        and str(r.get("basis") or "mid") == "mid"
    ]
    by_h: dict[int, dict[str, Any]] = {}
    for row in eval_rows:
        h = int(row["horizon_s"])
        slot = by_h.setdefault(h, {"n": 0, "hits": 0, "mean_return": 0.0})
        slot["n"] += 1
        if row["direction_correct"]:
            slot["hits"] += 1
        slot["mean_return"] += float(row["realized_return"] or 0.0)
    out: dict[int, dict[str, Any]] = {}
    for h, slot in by_h.items():
        n = slot["n"]
        out[h] = {
            "n": n,
            "accuracy": slot["hits"] / n if n else None,
            "mean_return": slot["mean_return"] / n if n else None,
        }
    return out


def _net_returns(db: Database, run_id: str, pip_size: float, slippage_pips: float) -> dict[int, float | None]:
    eval_rows = [
        r for r in db.get_evaluations(run_id)
        if str(r.get("agent_prediction_id") or "") == ""
        and str(r.get("basis") or "mid") == "mid"
    ]
    preds = {p["id"]: p for p in db.get_aggregated_predictions(run_id)}
    by_h: dict[int, list[float]] = {}
    for row in eval_rows:
        h = int(row["horizon_s"])
        realized = float(row["realized_return"] or 0.0)
        pred = preds.get(str(row["aggregated_prediction_id"])) or {}
        mid = float(pred.get("base_mid") or 0.0)
        ask = float(pred.get("base_ask") or mid)
        bid = float(pred.get("base_bid") or mid)
        cost = _round_trip_cost_rate(mid, ask, bid, pip_size, slippage_pips)
        by_h.setdefault(h, []).append(realized - cost)
    return {h: (sum(v) / len(v) if v else None) for h, v in by_h.items()}


def _wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n <= 0:
        return None
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return max(0.0, center - half), min(1.0, center + half)


def _fmt_pct(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "n/a"


def _fmt_money(value: float | None) -> str:
    return f"{value:+.2e}" if value is not None else "n/a"


def format_report(results: list[dict[str, Any]], *, source_run_id: str, source_meta: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# System One model sweep — {source_run_id}")
    lines.append("")
    lines.append(f"- source run: `{source_run_id}` | variant={source_meta.get('variant')} | symbol={source_meta.get('symbol')}")
    lines.append(f"- baseline model: {source_meta.get('baseline_model')}")
    lines.append("")
    lines.append("| model | calls | fail | p50 ms | p95 ms | in/out tokens | part. | elig. | accepted | acc@0s | acc@10s | acc@30s | acc@60s | net ret (60s) | verdict |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in results:
        h = row.get("accuracy", {})
        calls = row.get("llm_calls", 0)
        fails = row.get("llm_failures", 0)
        p50 = row.get("llm_latency_p50_ms")
        p95 = row.get("llm_latency_p95_ms")
        p50_s = f"{p50:.0f}" if p50 is not None else "n/a"
        p95_s = f"{p95:.0f}" if p95 is not None else "n/a"
        tokens = f"{row.get('input_tokens', 0)}/{row.get('output_tokens', 0)}"
        acc = {int(k): v.get("accuracy") for k, v in h.items()}
        acc_s = lambda k: _fmt_pct(acc.get(k))
        net60 = row.get("net_return", {}).get(60)
        verdict = row.get("verdict", "?")
        lines.append(
            f"| {row['model']} | {calls} | {fails} | {p50_s} | {p95_s} | {tokens} | "
            f"{_fmt_pct(row.get('participation'))} | {_fmt_pct(row.get('eligible'))} | "
            f"{_fmt_pct(row.get('accepted'))} | {acc_s(0)} | {acc_s(10)} | {acc_s(30)} | {acc_s(60)} | "
            f"{_fmt_money(net60)} | {verdict} |"
        )
    lines.append("")
    lines.append("## Details")
    for row in results:
        lines.append(f"- `{row['model']}` — {row.get('verdict')}" + (f"; reason: {row['reason']}" if row.get("reason") else ""))
    lines.append("")
    lines.append("Generated by fx-experiment models sweep. Snapshot replays of the source run; trading untouched.")
    return "\n".join(lines)


async def sweep_models(
    config: ExperimentConfig | None,
    db: Database,
    *,
    source_run_id: str,
    config_path: str | None,
    models: list[str] | None,
    max_sessions: int | None,
    output: Path | None,
    strict: bool,
    base_url: str | None = None,
) -> int:
    source = db.get_run(source_run_id)
    if source is None:
        print(f"error: source run not found: {source_run_id}", file=sys.stderr)
        return 2
    # Reuse the source run's own config by default, else the caller-supplied one.
    if config_path is not None:
        source_cfg = load_config(config_path)
    else:
        from .snapshot_replay import config_from_stored_json

        source_cfg = config_from_stored_json(source["config_json"])
    if base_url is not None:
        source_cfg = source_cfg.model_copy(
            update={"decision": source_cfg.decision.model_copy(update={"base_url": base_url})}
        )
    baseline_model = source_cfg.decision.model

    base_url = base_url or _base_url(source_cfg, None)
    if models is None:
        discovered = models_endpoint(base_url)
        if not discovered:
            print(f"no models discovered at {base_url}", file=sys.stderr)
            discovered = [baseline_model]
        if not sys.stdin.isatty():
            print("error: refusing to prompt in non-interactive mode; pass --models", file=sys.stderr)
            return 2
        candidates = prompt_select(discovered, baseline_model)
    else:
        candidates = list(dict.fromkeys(models))

    source_meta = {
        "variant": source.get("variant"),
        "symbol": source.get("symbol"),
        "baseline_model": baseline_model,
    }
    print(f"source: {source_run_id} | baseline model: {baseline_model} | candidates: {', '.join(candidates)}")

    # Baseline metrics from the source run itself (no replay needed).
    results: list[dict[str, Any]] = []
    Evaluator = _load_evaluator()
    source_cfg_rt = source_cfg  # used for evaluator cost context
    Evaluator(db, source_cfg_rt).evaluate_run(source_run_id, market_run_id=source_run_id)
    src_eval = _direction_hit_rate(db, source_run_id)
    results.append(_row_from(
        db, source_run_id, model=baseline_model, verdict="BASELINE",
        eval_rows=src_eval, cost_cfg=source_cfg_rt, participation=None,
        eligibility_frac=joined_eligibility(db, source_run_id),
        accepted_frac=joined_accepted(db, source_run_id),
    ))

    for candidate in candidates:
        if candidate == baseline_model:
            continue
        ok, reason = await probe_model(source_cfg.decision, candidate)
        if not ok:
            results.append({
                "model": candidate,
                "verdict": "REJECTED",
                "reason": reason,
                "llm_calls": 0,
                "llm_failures": 0,
            })
            print(f"[{candidate}] probe rejected: {reason}")
            continue
        replay_cfg = source_cfg.model_copy(
            update={"decision": source_cfg.decision.model_copy(update={"model": candidate})}
        )
        runner = SnapshotReplayRunner(replay_cfg, db, source_run_id)
        try:
            replay_id = await runner.run(
                max_sessions=max_sessions,
                decision_model=candidate,
                config=replay_cfg,
            )
        except Exception as exc:  # noqa: BLE001 - sweep continues with other candidates
            results.append({
                "model": candidate,
                "verdict": "FAILED",
                "reason": f"{type(exc).__name__}: {exc}",
                "llm_calls": 0,
                "llm_failures": 0,
            })
            print(f"[{candidate}] replay failed: {exc}")
            continue
        Evaluator(db, replay_cfg).evaluate_run(replay_id, market_run_id=source_run_id)
        rpl_eval = _direction_hit_rate(db, replay_id)
        joined = _aggregate_matches(db, source_run_id, replay_id)
        row = _row_from(
            db, replay_id, model=candidate, verdict="OK",
            eval_rows=rpl_eval, cost_cfg=replay_cfg,
            participation=joined["replay_participation_mean"],
            eligibility_frac=joined["replay_eligible_frac"],
            accepted_frac=joined["replay_accepted_frac"],
            points=joined["points"],
        )
        row["matched_points"] = row.get("points")
        results.append(row)
        print(f"[{candidate}] replay {replay_id} complete ({row.get('matched_points', 0)} matched points)")

    for row in results:
        if row.get("verdict") in ("OK", "BASELINE"):
            row["verdict"] = _classify(row, baseline_model, results)

    if output is not None:
        out_md = output.with_suffix(".md") if output.suffix != ".md" else output
        out_json = out_md.with_suffix(".json")
    else:
        ts = _utcnow_key()
        out_md = Path("var/reports") / f"models-sweep-{source_run_id}-{ts}.md"
        out_json = out_md.with_suffix(".json")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    report = format_report(results, source_run_id=source_run_id, source_meta=source_meta)
    out_md.write_text(report, encoding="utf-8")
    out_json.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(report)
    print(f"\nreport written: {out_md} (+ {out_json.name})")

    if strict and any(r.get("verdict") in ("REJECTED", "FAILED") for r in results):
        return 1
    return 0


def _load_evaluator() -> Any:
    from .evaluation import Evaluator

    return Evaluator


def _row_from(
    db: Database,
    run_id: str,
    *,
    model: str,
    verdict: str,
    eval_rows: dict[int, dict[str, Any]],
    cost_cfg: ExperimentConfig,
    participation: float | None = None,
    eligibility_frac: float | None = None,
    accepted_frac: float | None = None,
    points: int | None = None,
) -> dict[str, Any]:
    metrics = _row_metrics(db, run_id)
    net = _net_returns(db, run_id, float(cost_cfg.market.pip_size), float(cost_cfg.trading.slippage_pips))
    accuracy = {str(int(h)): {"n": v["n"], "accuracy": v["accuracy"], "mean_return": v["mean_return"]} for h, v in eval_rows.items()}
    return {
        "model": model,
        "verdict": verdict,
        **metrics,
        "participation": participation,
        "eligible": eligibility_frac,
        "accepted": accepted_frac,
        "points": points,
        "accuracy": accuracy,
        "net_return": {str(h): v for h, v in net.items()},
    }


def _classify(row: dict[str, Any], baseline_model: str, all_rows: list[dict[str, Any]]) -> str:
    if row.get("model") == baseline_model:
        return "BASELINE"
    base = next((r for r in all_rows if r.get("model") == baseline_model), None)
    if base is None:
        return "?"

    def _acc60(r: dict[str, Any]) -> float | None:
        return (r.get("accuracy") or {}).get("60", {}).get("accuracy")

    base_acc = _acc60(base)
    row_acc = _acc60(row)
    if base_acc is None or row_acc is None:
        return "UNMEASURED"
    margin = 0.02
    if row_acc >= base_acc + margin:
        return "BETTER"
    if row_acc <= base_acc - margin:
        return "WORSE"
    return "COMPARABLE"
