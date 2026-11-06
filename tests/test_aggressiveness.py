from __future__ import annotations

import pytest

import math

from fx_experiment.aggressiveness import (
    DEFAULT_PROFILES,
    classify,
    directional_participation,
    probabilities,
    resolve,
    window_volatility,
)
from fx_experiment.config import AggressivenessConfig
from fx_experiment.models import Direction


def _snap(move: float, vol: float, *, close: float = 150.0, spread: float = 0.3) -> dict:
    """A minimal snapshot: the move in the canonical ``returns`` windows and the
    horizon vol / close / spread in ``indicators`` (the shape build_snapshot emits).

    Every return window is set to the same ``move`` so the result is independent
    of which window the reference picks for the horizon.
    """
    returns = {key: move for key in ("0.5s", "1s", "5s", "15s", "60s")}
    indicators = {
        "returns.0.5s": move,
        "returns.1s": move,
        "horizon_volatility": vol,
        "close": close,
        "spread_pips": spread,
    }
    return {"returns": returns, "indicators": indicators}


def _snap_full(
    move: float,
    per_candle_vol: float | None,
    *,
    close: float = 150.0,
    spread: float | None = 0.3,
    pip_size: float | None = 0.01,
    interval_s: float = 60.0,
    horizon_s: float | None = 120.0,
    with_120s: bool = False,
) -> dict:
    """A snapshot shaped like ``build_snapshot`` output, with the fields the
    WS6 signal report consumes (returns, realized vol, pip size, candle
    interval, origin/target)."""
    returns = {key: move for key in ("0.5s", "1s", "5s", "15s", "60s")}
    if with_120s:
        returns["120s"] = move
    indicators = {
        "close": close,
        "horizon_volatility": per_candle_vol,
    }
    if per_candle_vol is not None:
        indicators["realized_volatility"] = {"60": per_candle_vol, "30": per_candle_vol, "15": per_candle_vol, "5": per_candle_vol}
    if pip_size is not None:
        indicators["pip_size"] = pip_size
    quote = {"mid": close}
    if spread is not None:
        quote["spread_pips"] = spread
    candles = [{"t": 0, "interval_s": interval_s}] if interval_s else [{"t": 0}]
    return {
        "returns": returns,
        "indicators": indicators,
        "quote": quote,
        "candles": candles,
        "origin_ns": 0,
        "target_ns": int(horizon_s * 1e9) if horizon_s else None,
    }


def test_window_volatility_scales_with_window():
    # per-candle sigma 0.001 on 60s candles: a 60s window is 1 sigma, 120s is sqrt(2).
    s = _snap_full(0.0, 0.001)
    assert window_volatility(s, 60.0) == pytest.approx(0.001)
    assert window_volatility(s, 120.0) == pytest.approx(0.001 * math.sqrt(2.0))
    # No realized vol -> None.
    s_novol = _snap_full(0.0, None)
    assert window_volatility(s_novol, 60.0) is None
    # No candle interval info (payload + timestamps) -> None.
    s_noint = _snap_full(0.0, 0.001, interval_s=None)
    s_noint["candles"] = [{"t": 0}]  # a single candle: no delta to infer from
    assert window_volatility(s_noint, 60.0) is None
    # Interval falls back to the median of candle timestamps when the payload
    # lacks interval_s.
    s_ts = _snap_full(0.0, 0.001)
    s_ts["candles"] = [{"t": 0}, {"t": 60}, {"t": 120}, {"t": 240}]  # a 120s gap
    assert window_volatility(s_ts, 60.0) == pytest.approx(0.001)


def test_signal_report_eligibility_and_units():
    aggr = DEFAULT_PROFILES["aggressive"]

    # Strong move: 3x the 60s vol, clears the 0.25x bar, the spread (0.3 pips =
    # 0.02x the 60s vol) is tiny, and the directional probability clears 0.4.
    s = _snap_full(0.003, 0.001)
    rep = aggr.signal_report(s)
    assert rep["direction"] == "UP"
    assert rep["eligible"] is True
    assert rep["move_window_s"] == 60.0
    assert rep["rejection_reasons"] == []
    assert rep["move_vol_multiple"] == pytest.approx(3.0, abs=1e-6)
    assert rep["vol_ok"] and rep["spread_ok"] and rep["probability_ok"]
    # Unit consistency: every magnitude is a multiple of the same vol.
    assert rep["vol_bar"] == pytest.approx(aggr.commit_vol_multiple * rep["window_volatility"])

    # Down moves map to DOWN.
    rep_down = aggr.signal_report(_snap_full(-0.003, 0.001))
    assert rep_down["direction"] == "DOWN"
    assert rep_down["eligible"] is True

    # Tiny move: fails the vol bar and the probability minimum -> NEUTRAL.
    s_tiny = _snap_full(0.0002, 0.001)
    rep_tiny = aggr.signal_report(s_tiny)
    assert rep_tiny["direction"] == "NEUTRAL"
    assert rep_tiny["eligible"] is False
    assert any("commit bar" in r for r in rep_tiny["rejection_reasons"])

    # Move bigger than the vol bar but smaller than the spread -> NOT eligible.
    s_spread = _snap_full(0.0003, 0.001, spread=0.3)  # spread = 0.00002 > move 0.0003? no: 0.3*0.01/150 = 2e-5 < 3e-4
    # Use a fat spread so the move does not clear it.
    s_spread = _snap_full(0.0003, 0.001, spread=5.0)  # 5 pips = 3.3e-4 > move 3e-4
    rep_spread = aggr.signal_report(s_spread)
    assert rep_spread["eligible"] is False
    assert any("spread" in r for r in rep_spread["rejection_reasons"])
    assert rep_spread["spread_ok"] is False

    # Missing vol -> NEUTRAL with an explicit reason, never an invented bar.
    rep_novol = aggr.signal_report(_snap_full(0.003, None))
    assert rep_novol["direction"] == "NEUTRAL"
    assert rep_novol["eligible"] is False
    assert any("volatility unavailable" in r for r in rep_novol["rejection_reasons"])


def test_signal_block_unit_consistent_and_deterministic():
    cons = DEFAULT_PROFILES["conservative"]
    aggr = DEFAULT_PROFILES["aggressive"]
    s = _snap_full(0.003, 0.001)

    block = aggr.signal_block(s)
    assert "Deterministic Signal (aggressive)" in block
    assert "SAME unit" in block
    assert "Never compare a 0..1 probability against a vol multiple" in block
    assert "ELIGIBLE" in block
    assert "PASS" in block and "True" not in block.split("Bar checks")[1].splitlines()[0]
    # Passing the precomputed report renders the exact same text (one compute,
    # identical block in every role prompt of the session).
    assert aggr.signal_block(s, aggr.signal_report(s)) == block
    # Level-specific.
    assert cons.signal_block(s) != block
    # The bars are stated as explicit comparisons in one shared unit, so no
    # reader can misread the spread's vol multiple as a move/spread ratio.
    assert "move clears this bar" in block
    assert "move clears the spread" in block
    assert ">= the spread's vol multiple" in block
    # Safety: never references the trading / decision gates.
    for word in ("trading_enabled", "min_execution_confidence", "max_spread_pips", "units_per_signal"):
        assert word not in block, word

    # NOT eligible path: the block explains why, and the direction is NEUTRAL.
    s_tiny = _snap_full(0.0002, 0.001)
    block_tiny = aggr.signal_block(s_tiny)
    assert "NOT eligible" in block_tiny
    assert "candidate direction: NEUTRAL" in block_tiny


def test_profile_coefficient_ordering():
    cons = DEFAULT_PROFILES["conservative"]
    bal = DEFAULT_PROFILES["balanced"]
    aggr = DEFAULT_PROFILES["aggressive"]
    for attr in ("signal_vol_multiple", "signal_min_prob", "commit_vol_multiple", "commit_prob_min"):
        c, b, a = getattr(cons, attr), getattr(bal, attr), getattr(aggr, attr)
        assert c > b > a, f"{attr}: {c} !> {b} !> {a}"


def test_resolve_and_override():
    assert resolve("balanced").signal_vol_multiple == 1.0
    assert resolve("conservative").commit_vol_multiple == 1.0
    with pytest.raises(ValueError):
        resolve("hedge")
    # A config-defined override (a coefficient dict) wins over the built-in default.
    cfg = AggressivenessConfig(level="balanced", profiles={"balanced": {"signal_vol_multiple": 3.5}})
    assert resolve("balanced", cfg.profiles.get("balanced")).signal_vol_multiple == 3.5
    # The WS2 signal group and WS3 commitment group are disjoint attribute sets.
    assert {"signal_vol_multiple", "signal_min_prob"}.isdisjoint({"commit_vol_multiple", "commit_prob_min"})


def test_three_tier_deterministic():
    cons, bal, aggr = (DEFAULT_PROFILES[k] for k in ("conservative", "balanced", "aggressive"))
    vol = 0.001

    # A 0.3-sigma move clears only the aggressive commit bar.
    s_small = _snap(0.3 * vol, vol)
    assert classify(s_small, aggr) == Direction.UP
    assert classify(s_small, bal) == Direction.NEUTRAL
    assert classify(s_small, cons) == Direction.NEUTRAL

    # A 0.7-sigma move clears the aggressive + balanced bars but not conservative.
    s_mid = _snap(0.7 * vol, vol)
    assert classify(s_mid, aggr) == Direction.UP
    assert classify(s_mid, bal) == Direction.UP
    assert classify(s_mid, cons) == Direction.NEUTRAL

    # A genuinely strong move (2 sigma) agrees across all three -> no false divergence.
    s_strong = _snap(2.0 * vol, vol)
    assert {classify(s_strong, p) for p in (cons, bal, aggr)} == {Direction.UP}

    # A tiny move (0.1 sigma) stays NEUTRAL at every level.
    s_tiny = _snap(0.1 * vol, vol)
    assert {classify(s_tiny, p) for p in (cons, bal, aggr)} == {Direction.NEUTRAL}

    # Participation + probabilities are strictly monotonic on the same data:
    # aggressive yields more directional mass than balanced, which yields more
    # than conservative.
    s = _snap(0.6 * vol, vol)
    assert (
        directional_participation(s, aggr)
        > directional_participation(s, bal)
        > directional_participation(s, cons)
    )
    pa, pc = probabilities(s, aggr), probabilities(s, cons)
    assert pa["UP"] > pc["UP"]
    assert pc["NEUTRAL"] > pa["NEUTRAL"]


def test_prompt_blocks_level_specific_and_adaptive():
    cons = DEFAULT_PROFILES["conservative"]
    aggr = DEFAULT_PROFILES["aggressive"]
    s_low = _snap(0.0008, 0.001)  # move_ratio 0.8
    s_high = _snap(0.0008, 0.002)  # same move, 2x vol -> move_ratio 0.4

    assert "Aggressiveness" in cons.role_prompt_block(s_low)
    # Adaptive: the bar is resolved against the snapshot's current vol.
    assert cons.role_prompt_block(s_low) != cons.role_prompt_block(s_high)
    # Level-specific: conservative and aggressive resolve to different bars.
    assert cons.role_prompt_block(s_low) != aggr.role_prompt_block(s_low)

    ib = cons.integration_block(s_low)
    assert "Aggressiveness" in ib and "commit" in ib.lower()
    assert cons.integration_block(s_low) != aggr.integration_block(s_low)

    # Safety: the blocks never reference the trading / decision gates.
    for blk in (cons.role_prompt_block(s_low), cons.integration_block(s_low), aggr.integration_block(s_high)):
        for word in ("trading_enabled", "min_execution_confidence", "max_spread_pips", "units_per_signal"):
            assert word not in blk, word


async def test_pipeline_no_regression(config, db, quote_factory, history_factory):
    from fx_experiment.indicators import build_snapshot
    from fx_experiment.llm import FakeChatClient
    from fx_experiment.models import now_ns
    from fx_experiment.prompts import PromptRegistry
    from fx_experiment.role_pipeline import RolePipeline
    from fx_experiment.systemone import make_systemone_client

    base_origin = now_ns()
    candles = history_factory(80)
    decision_before = config.decision.model_dump()
    trading_before = config.trading.model_dump()

    directions: dict[str, str] = {}
    predictions: dict[str, dict] = {}
    role_hashes: dict[str, frozenset] = {}
    integ_hashes: dict[str, str] = {}

    for i, level in enumerate(("conservative", "balanced", "aggressive")):
        # Distinct origin per level (prediction_inputs is UNIQUE(run_id, origin_ns)).
        origin = base_origin + i * 1_000_000_000
        target = origin + 5_000_000_000
        config.aggressiveness.level = level
        quote = quote_factory(ts_ns=origin)
        ticks = [{"received_ts_ns": origin - 2_000_000_000, "mid": str(quote.mid)}]
        snapshot = build_snapshot(
            quote=quote,
            candles=candles,
            ticks=ticks,
            origin_ns=origin,
            target_ns=target,
            captured_at_ns=origin,
            pip_size=0.01,
            lookback_candles=config.time.lookback_candles,
            warmup_bars=config.time.warmup_bars,
            market_status="OPEN",
        )

        registry = PromptRegistry.load(config)
        client = FakeChatClient(config.llm, seed=config.run.seed)
        systemone = make_systemone_client(config.decision, seed=config.run.seed)
        pipeline = RolePipeline(
            config=config, db=db, run_id="run_test",
            registry=registry, chat_client=client, systemone_client=systemone,
        )
        try:
            await pipeline.start()
            session_id = pipeline.enqueue(
                origin_ns=origin, target_ns=target, snapshot=snapshot, captured_at_ns=origin
            )
            assert session_id is not None
            assert await pipeline.wait_idle(timeout_s=10.0)

            preds = [p for p in db.get_aggregated_predictions("run_test") if p["session_id"] == session_id]
            assert len(preds) == 1, preds
            predictions[level] = preds[0]
            directions[level] = preds[0]["direction"]
            role_hashes[level] = frozenset(
                r["prompt_sha256"]
                for r in db._rows(
                    "SELECT prompt_sha256 FROM llm_calls WHERE session_id=? AND purpose='role'", (session_id,)
                )
            )
            integ = db._rows(
                "SELECT prompt_sha256 FROM llm_calls WHERE session_id=? AND purpose='integration'", (session_id,)
            )
            integ_hashes[level] = integ[0]["prompt_sha256"] if integ else None
        finally:
            await pipeline.stop()
            await client.close()
            await systemone.close()

    # 1) The fake clients ignore prompt content, so the deterministic outcome is
    #    identical across all three levels -> the Aggressiveness knob changes the
    #    prompt but not the deterministic pipeline behavior (no regression).
    assert len(set(directions.values())) == 1, directions
    keys = (
        "direction", "confidence", "agreement", "directional_score",
        "neutral_ratio", "directional_participation", "directional_agreement",
        "aggregator_parse_status", "expected_return_source",
    )
    ref = predictions["balanced"]
    for level in directions:
        for key in keys:
            assert predictions[level][key] == ref[key], (level, key, predictions[level][key], ref[key])

    # 2) But the prompts DO differ across levels (the Aggressiveness block is
    #    injected and level-specific), proving the knob reaches the model.
    assert role_hashes["conservative"] != role_hashes["aggressive"]
    assert integ_hashes["conservative"] != integ_hashes["aggressive"]
    assert all(role_hashes[level] for level in role_hashes)
    assert all(integ_hashes[level] for level in integ_hashes)

    # 3) The trading / decision gates are untouched by the knob.
    assert config.decision.model_dump() == decision_before
    assert config.trading.model_dump() == trading_before
