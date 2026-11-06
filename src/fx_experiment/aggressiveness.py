"""Aggressiveness: a centralized, volatility-normalized prediction-sensitivity policy.

This module owns the *prediction sensitivity* knobs for the refreshed pipeline.
It has **no** effect on trading authorization (``edge_return > 0``,
``execution_confidence``, ``SPREAD_LIMIT``, ``DATA_RELIABILITY_VETO``,
``trading_enabled``, risk limits, or the paper broker) -- those remain governed
entirely by ``decision``/``trading``.  "More aggressive" therefore means the
prediction layer classifies UP/DOWN vs NEUTRAL/HOLD more readily; it does *not*
mean more trades.

Two non-overlapping coefficient groups (per the WS2/WS3 split):

* **WS2 -- per-role signal sensitivity.**  A role signals UP/DOWN only when its
  characteristic move clears ``signal_vol_multiple`` x the horizon volatility and
  the quoted spread, and only reports a directional choice when its directional
  probability is at least ``signal_min_prob``.
* **WS3 -- final-decision commitment.**  The semantic aggregator commits to
  BUY/SELL only when the net directional evidence clears ``commit_vol_multiple``
  x the horizon volatility *and* its directional probability is at least
  ``commit_prob_min``; otherwise it holds.

All magnitudes are expressed **relative to volatility** (and the spread), so the
same profile auto-scales with the market: a quiet market raises the effective
bar in absolute terms, a volatile one lowers it.  Higher aggressiveness => lower
bars.  Every coefficient is configurable per level so experiments can retune
them without code changes.

The profile renders into the role prompt (WS2) and the final-decision prompt
(WS3) with the *resolved* numbers for the current snapshot, and it also exposes a
**deterministic reference** (``classify`` / ``probabilities``) that applies the
same final-decision bar to a snapshot.  That reference is used only to *measure*
the policy in tests and the WS5 comparative experiment; it does not replace the
LLM in the live path.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, replace
from typing import Any

from .models import Direction

AGGRESSIVENESS_LEVELS = ("conservative", "balanced", "aggressive")

# Coefficient names, used for validation and for the no-overlap invariant.
_SIGNAL_COEFFS = ("signal_vol_multiple", "signal_min_prob")
_COMMIT_COEFFS = ("commit_vol_multiple", "commit_prob_min")
_ALL_COEFFS = _SIGNAL_COEFFS + _COMMIT_COEFFS


@dataclass(slots=True)
class AggressivenessProfile:
    """Vol/spread-normalized prediction-sensitivity thresholds for one level."""

    level: str = "balanced"
    # WS2: role signals UP/DOWN when its move >= signal_vol_multiple * horizon_vol.
    signal_vol_multiple: float = 1.0
    # WS2: role reports NEUTRAL if its directional probability < signal_min_prob.
    signal_min_prob: float = 0.5
    # WS3: final decision commits when net evidence >= commit_vol_multiple * horizon_vol.
    commit_vol_multiple: float = 0.5
    # WS3: final decision commits when directional probability >= commit_prob_min.
    commit_prob_min: float = 0.5

    def __post_init__(self) -> None:
        if self.level not in AGGRESSIVENESS_LEVELS:
            raise ValueError(f"unknown aggressiveness level: {self.level!r}")
        for name in _ALL_COEFFS:
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be a finite value >= 0")
        for name in ("signal_min_prob", "commit_prob_min"):
            if getattr(self, name) > 1.0:
                raise ValueError(f"{name} must be within [0, 1]")

    @classmethod
    def for_level(cls, level: str, overrides: dict[str, float] | None = None) -> "AggressivenessProfile":
        if level not in DEFAULT_PROFILES:
            raise ValueError(f"unknown aggressiveness level: {level!r}")
        profile = replace(DEFAULT_PROFILES[level])
        if overrides:
            known = set(cls.__dataclass_fields__)
            profile = replace(profile, **{k: float(v) for k, v in overrides.items() if k in known})
        profile = replace(profile, level=level)
        return profile

    # -- snapshot-derived magnitudes (the normalization basis) --------------
    @staticmethod
    def horizon_vol(snapshot: dict[str, Any]) -> float | None:
        ind = snapshot.get("indicators") or {}
        value = ind.get("horizon_volatility")
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) and value > 0 else None

    @staticmethod
    def spread_pips(snapshot: dict[str, Any]) -> float | None:
        q = snapshot.get("quote") or {}
        value = q.get("spread_pips")
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) and value >= 0 else None

    @staticmethod
    def mid_price(snapshot: dict[str, Any]) -> float | None:
        q = snapshot.get("quote") or {}
        value = q.get("mid")
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) and value > 0 else None

    # -- prompt / criteria rendering (WS2 + WS3) ----------------------------
    def role_prompt_block(self, snapshot: dict[str, Any]) -> str:
        vol = self.horizon_vol(snapshot)
        vol_txt = f"{vol:.6f}" if vol is not None else "unavailable"
        pips = self.spread_pips(snapshot)
        pips_txt = f"{pips:g}" if pips is not None else "unavailable"
        return (
            "## Aggressiveness "
            f"({self.level}) -- role signal sensitivity\n\n"
            "Decide whether YOUR lens shows a directional signal using a volatility-"
            "normalized bar. Treat a move as a real signal for your lens only if it is\n"
            f"at least {self.signal_vol_multiple:g}x the current horizon volatility "
            f"(horizon volatility = {vol_txt})\n"
            f"and it clears the quoted spread (quoted spread = {pips_txt} pips). "
            "If the directional evidence for\n"
            f"your lens is weaker than that bar, report NEUTRAL (score below "
            f"{self.signal_min_prob:g}). Do not invent a direction\nto look decisive; "
            "NEUTRAL is correct when the move is small relative to the current noise "
            "scale.\n"
        )

    def integration_block(self, snapshot: dict[str, Any]) -> str:
        vol = self.horizon_vol(snapshot)
        vol_txt = f"{vol:.6f}" if vol is not None else "unavailable"
        pips = self.spread_pips(snapshot)
        pips_txt = f"{pips:g}" if pips is not None else "unavailable"
        return (
            "## Aggressiveness "
            f"({self.level}) -- final-decision commitment bar\n\n"
            "You choose the final BUY/SELL/HOLD. Commit to a directional call (BUY or "
            "SELL) only when the net directional evidence is\n"
            f"at least {self.commit_vol_multiple:g}x the current horizon volatility "
            f"(horizon volatility = {vol_txt}; quoted spread = {pips_txt} pips)\n"
            f"AND your directional probability is at least {self.commit_prob_min:g}. "
            "A non-zero directional score is not, by itself, proof of edge.\n"
            "If either bar is not met, choose HOLD. This commitment bar governs only "
            "your prediction; it is independent of any trading gate.\n"
        )

    def criteria(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        """Structured, serializable view of the resolved thresholds (audit/WS3)."""
        return {
            "level": self.level,
            "signal_vol_multiple": round(self.signal_vol_multiple, 6),
            "signal_min_prob": round(self.signal_min_prob, 6),
            "commit_vol_multiple": round(self.commit_vol_multiple, 6),
            "commit_prob_min": round(self.commit_prob_min, 6),
            "horizon_volatility": self.horizon_vol(snapshot),
            "spread_pips": self.spread_pips(snapshot),
        }

    # -- WS6: deterministic signal report + single unit-consistent block ----
    def signal_report(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        """Structured deterministic candidate for one snapshot (WS6 injection).

        Every magnitude is expressed in the *same* unit -- multiples of the
        move-window-matched volatility (and bps) -- so no consumer (LLM or
        test) can compare a 0..1 probability against a return-scale threshold.
        The commit bars use the profile's ``commit_*`` coefficients; the
        ``signal_*`` coefficients are the role-lens analogue and remain part of
        ``criteria``/prompt text for the role layer.
        """
        move, window_s = _selected_return(snapshot)
        vol = window_volatility(snapshot, window_s)
        mid = self.mid_price(snapshot)
        spread_pips = self.spread_pips(snapshot)
        spread_return = None
        if spread_pips is not None and mid:
            pip = (snapshot.get("indicators") or {}).get("pip_size")
            try:
                pip = float(pip) if pip else 1.0
            except (TypeError, ValueError):
                pip = 1.0
            spread_return = (float(spread_pips) * pip) / float(mid)

        vol_bar = self.commit_vol_multiple * vol if vol is not None else None
        move_multiple = (move / vol) if (move is not None and vol) else None
        probs = probabilities(snapshot, self)
        directional_prob = probs["UP"] + probs["DOWN"]

        reasons: list[str] = []
        vol_ok = move is not None and vol is not None and abs(move) >= vol_bar
        if move is None:
            reasons.append("no directional return available in the snapshot")
        elif vol is None:
            reasons.append("horizon volatility unavailable")
        elif vol_bar is None:
            reasons.append("commit vol bar unavailable")
        else:
            if not vol_ok:
                reasons.append(
                    f"|move| {abs(move_multiple):.2f}x window vol is below the "
                    f"{self.commit_vol_multiple:g}x commit bar"
                )
        spread_ok = (
            move is not None
            and spread_return is not None
            and vol is not None
            and abs(move) >= spread_return
        )
        if move is not None and spread_return is not None and not spread_ok:
            reasons.append(
                f"move {abs(move) * 1e4:.1f} bps does not clear the quoted spread "
                f"({spread_return * 1e4:.1f} bps)"
            )
        probability_ok = directional_prob >= self.commit_prob_min
        if not probability_ok:
            reasons.append(
                f"directional probability {directional_prob:.2f} is below the "
                f"{self.commit_prob_min:g} minimum"
            )

        eligible = vol_ok and spread_ok and probability_ok
        if move is None or vol is None or not eligible:
            direction = Direction.NEUTRAL
        else:
            # Sign of the move: eligibility already proved |move| clears the
            # window-matched bar, so the sign is a real directional call.
            # (Not via classify(), which normalizes against the target-horizon
            # vol -- a different unit than the one the bars were checked in.)
            direction = Direction.UP if move > 0 else Direction.DOWN

        return {
            "level": self.level,
            "direction": direction.value,
            "move": move,
            "move_window_s": window_s,
            "window_volatility": vol,
            "move_vol_multiple": move_multiple,
            "vol_bar": vol_bar,
            "vol_ok": vol_ok,
            "spread_pips": spread_pips,
            "spread_return": spread_return,
            "spread_vol_multiple": (spread_return / vol) if (spread_return is not None and vol) else None,
            "spread_ok": spread_ok,
            "probabilities": {k: v for k, v in probs.items()},
            "directional_probability": directional_prob,
            "commit_prob_min": self.commit_prob_min,
            "probability_ok": probability_ok,
            "eligible": eligible,
            "rejection_reasons": reasons if not eligible else [],
        }

    def signal_block(self, snapshot: dict[str, Any], report: dict[str, Any] | None = None) -> str:
        """Single unit-consistent prompt block for the deterministic candidate.

        Replaces the WS2/WS3 blocks in the live path: every threshold is a
        multiple of the same window-matched vol, and the bar check is already
        done in Python, so the model never recomputes (or mixes units of) the
        comparison itself.  Pass the session's precomputed ``report`` to render
        the exact same text everywhere without recomputing.
        """
        rep = report if report is not None else self.signal_report(snapshot)
        vol = rep["window_volatility"]
        move = rep["move"]
        vol_txt = f"{vol:.6f}" if vol is not None else "unavailable"
        spread_pips_txt = f"{rep['spread_pips']:g} pips" if rep["spread_pips"] is not None else "unavailable"
        move_txt = f"{move:+.6f} ({move * 1e4:+.2f} bps)" if move is not None else "unavailable"
        if rep["move_vol_multiple"] is not None:
            move_mult_txt = f"{move:+.6f} = {abs(rep['move_vol_multiple']):.2f}x the {rep['move_window_s']:g}s vol (signed {rep['move_vol_multiple']:+.2f}x)"
        else:
            move_mult_txt = "move or vol unavailable"
        if vol is not None:
            bar_txt = (
                f"{self.commit_vol_multiple:g}x the {rep['move_window_s']:g}s vol; "
                + ("move clears this bar" if rep["vol_ok"] else "move does NOT clear this bar")
            )
        else:
            bar_txt = "unavailable"
        spread_mult_txt = (
            f" = {rep['spread_vol_multiple']:.2f}x the {rep['move_window_s']:g}s vol"
            + ("; move clears the spread" if rep["spread_ok"] else "; move does NOT clear the spread")
            if rep["spread_vol_multiple"] is not None
            else ""
        )
        verdict = "ELIGIBLE for a directional call" if rep["eligible"] else "NOT eligible (HOLD is the reference call)"
        reasons = (
            "\n".join(f"  - {r}" for r in rep["rejection_reasons"])
            if rep["rejection_reasons"]
            else "  - all bars met"
        )
        return (
            f"## Deterministic Signal ({self.level}) -- computed by Python, do not recompute\n\n"
            f"Python has already evaluated the market snapshot against the {self.level} "
            f"aggressiveness bars. All magnitudes below are expressed in the SAME unit: "
            f"multiples of the {rep['move_window_s']:g}s-window volatility "
            f"(vol = {vol_txt}) or bps. Never compare a 0..1 probability against a vol multiple.\n\n"
            f"- Move ({rep['move_window_s']:g}s return): {move_txt}\n"
            f"- Move in vol units: {move_mult_txt}\n"
            f"- Commit vol bar: {bar_txt}\n"
            f"- Quoted spread: {spread_pips_txt}{spread_mult_txt} "
            f"(the spread is a size in vol units; the spread bar passes when the move's vol multiple is >= the spread's vol multiple)\n"
            f"- Directional probability (UP + DOWN): {rep['directional_probability']:.3f} "
            f"vs {self.commit_prob_min:g} minimum\n"
            f"- Verdict: {verdict}; candidate direction: {rep['direction']}\n"
            f"- Bar checks: vol "
            f"{'PASS' if rep['vol_ok'] else 'FAIL'}, spread "
            f"{'PASS' if rep['spread_ok'] else 'FAIL'}, probability "
            f"{'PASS' if rep['probability_ok'] else 'FAIL'}\n"
            f"{reasons}\n"
        )


# -- deterministic reference policy (WS5 tests / comparative experiment) ----
# Return-window keys as produced by build_snapshot (longest first for fallback).
_RETURN_KEY_ORDER = ("60s", "15s", "5s", "1s", "0.5s")


def _horizon_s(snapshot: dict[str, Any]) -> float | None:
    """Forward prediction horizon in seconds, derived from origin/target."""
    try:
        horizon = (float(snapshot["target_ns"]) - float(snapshot["origin_ns"])) / 1e9
    except (KeyError, TypeError, ValueError):
        return None
    return horizon if math.isfinite(horizon) and horizon > 0 else None


def _selected_return(snapshot: dict[str, Any]) -> tuple[float | None, float | None]:
    """The ``(move, window_s)`` pair the policy normalizes against.

    Reads the canonical ``snapshot["returns"]`` window (the same source the LLM,
    System-One, and estimator paths use).  Prefers the window closest to the
    prediction horizon, then falls back to the longest available window, then to
    any finite value.  ``window_s`` is the labelled length of the selected window
    (``None`` for unlabelled keys) -- the basis for window-matched volatility.
    """
    returns = snapshot.get("returns") or {}
    numeric: dict[str, tuple[float, float | None]] = {}
    for key, value in returns.items():
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            numeric[str(key)] = (value, _window_seconds(str(key)))
    if not numeric:
        return None, None

    horizon = _horizon_s(snapshot)
    if horizon is not None:
        labeled = {key: window for key, (_, window) in numeric.items() if window is not None}
        if labeled:
            best = min(labeled, key=lambda key: abs(labeled[key] - horizon))
            return numeric[best][0], labeled[best]

    for key in _RETURN_KEY_ORDER:
        if key in numeric:
            return numeric[key][0], _window_seconds(key)
    key = next(iter(numeric))
    return numeric[key][0], _window_seconds(key)


def _directional_move(snapshot: dict[str, Any]) -> float | None:
    """Signed return over the selected window (fraction of price), the move signal."""
    return _selected_return(snapshot)[0]


def _candle_interval_s(snapshot: dict[str, Any]) -> float | None:
    """Candle interval in seconds, from the payload or the median of timestamps."""
    candles = snapshot.get("candles") or []
    for candle in reversed(candles):
        if not isinstance(candle, dict):
            continue
        try:
            value = float(candle.get("interval_s"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            return value
    ts = [float(c["t"]) for c in candles if isinstance(c, dict) and isinstance(c.get("t"), (int, float))]
    diffs = sorted(b - a for a, b in zip(ts, ts[1:]) if b > a)
    if diffs:
        return statistics.median(diffs)
    return None


def window_volatility(snapshot: dict[str, Any], window_s: float | None) -> float | None:
    """Standard deviation of the return over ``window_s`` seconds.

    The ``realized_volatility`` indicator is a *per-candle* sigma (each candle
    spans the market's candle interval), so the sigma for an arbitrary window is
    ``per_candle * sqrt(window_s / interval_s)`` -- the same diffusion scaling
    ``_attach_horizon_volatility`` uses for the target horizon.  This is what lets
    a move measured over, say, 60 s be compared against a vol bar on the same 60 s
    basis instead of a longer-horizon one.
    """
    if window_s is None or not math.isfinite(window_s) or window_s <= 0:
        return None
    rv = (snapshot.get("indicators") or {}).get("realized_volatility") or {}
    per_candle: float | None = None
    for key in ("60", "30", "15", "5"):
        try:
            value = float(rv.get(key))
        except (TypeError, ValueError):
            value = None
        if value is not None and math.isfinite(value) and value > 0:
            per_candle = value
            break
    if per_candle is None:
        return None
    interval = _candle_interval_s(snapshot)
    if interval is None or interval <= 0:
        return None
    scaled = per_candle * math.sqrt(window_s / interval)
    return scaled if math.isfinite(scaled) and scaled > 0 else None


def _window_seconds(key: str) -> float | None:
    text = str(key)
    if not text.endswith("s"):
        return None
    try:
        return float(text[:-1])
    except ValueError:
        return None


def classify(snapshot: dict[str, Any], profile: AggressivenessProfile) -> Direction:
    """Deterministic final-decision reference for the WS5 comparative experiment.

    Pure function of the snapshot and the profile's ``commit`` thresholds.  The
    three levels are ordered so that, on identical data, ``aggressive`` yields
    directional calls at least as often as ``balanced``, which yields at least
    as often as ``conservative``.  This is a *measurement* of the policy, not a
    replacement for the LLM in the live path.
    """
    vol = profile.horizon_vol(snapshot)
    move = _directional_move(snapshot)
    if vol is None or move is None:
        return Direction.NEUTRAL
    bar = profile.commit_vol_multiple * vol
    if abs(move) > 0.0 and abs(move) >= bar:
        return Direction.UP if move > 0 else Direction.DOWN
    return Direction.NEUTRAL


def probabilities(snapshot: dict[str, Any], profile: AggressivenessProfile) -> dict[str, float]:
    """Deterministic UP/DOWN/NEUTRAL distribution for the WS5 comparison.

    A logistic in ``(|move| - commit_bar) / horizon_vol`` so the aggressive level
    (lower commit bar) produces more directional mass on the same data.
    """
    vol = profile.horizon_vol(snapshot) or 0.0
    move = _directional_move(snapshot) or 0.0
    if vol <= 0 or abs(move) < 1e-12:
        return {"UP": 0.0, "DOWN": 0.0, "NEUTRAL": 1.0}
    bar = profile.commit_vol_multiple * vol
    z = (abs(move) - bar) / vol
    directional_mass = 1.0 / (1.0 + math.exp(-4.0 * z))
    directional_mass = max(0.0, min(1.0, directional_mass))
    up = directional_mass / 2.0 if move > 0 else 0.0
    down = directional_mass / 2.0 if move < 0 else 0.0
    neutral = max(0.0, 1.0 - directional_mass)
    total = up + down + neutral
    return {"UP": up / total, "DOWN": down / total, "NEUTRAL": neutral / total}


def directional_participation(snapshot: dict[str, Any], profile: AggressivenessProfile) -> float:
    """Fraction of probability mass on UP/DOWN -- the WS5 sensitivity measure."""
    probs = probabilities(snapshot, profile)
    return probs["UP"] + probs["DOWN"]


# The three-level default table.  Higher aggressiveness => lower bars.
#
# Justification (all coefficients are vol-multiples or a probability):
#   * commit_vol_multiple scales the final-decision bar as a multiple of the
#     horizon volatility.  balanced = 0.5x (commit on a half-sigma move: a
#     deliberate, non-trivial move), conservative = 1.0x (a full sigma: only
#     clear, strong moves), aggressive = 0.25x (subtle moves qualify).
#   * signal_vol_multiple follows the same 1/2 and 2x pattern around a 1.0x base
#     for the *role* layer (a role must see a full-sigma move in its own lens at
#     balanced).
#   * The probability gates (min directional probability to commit/signal) are
#     0.66 / 0.5 / 0.4 -- higher aggressiveness accepts weaker confidence.
DEFAULT_PROFILES: dict[str, AggressivenessProfile] = {
    "conservative": AggressivenessProfile(
        level="conservative",
        signal_vol_multiple=2.0,
        signal_min_prob=0.66,
        commit_vol_multiple=1.0,
        commit_prob_min=0.66,
    ),
    "balanced": AggressivenessProfile(
        level="balanced",
        signal_vol_multiple=1.0,
        signal_min_prob=0.5,
        commit_vol_multiple=0.5,
        commit_prob_min=0.5,
    ),
    "aggressive": AggressivenessProfile(
        level="aggressive",
        signal_vol_multiple=0.5,
        signal_min_prob=0.4,
        commit_vol_multiple=0.25,
        commit_prob_min=0.4,
    ),
}


def resolve(level: str, overrides: dict[str, float] | None = None) -> AggressivenessProfile:
    """Build a profile for *level*, applying optional per-coefficient overrides."""
    return AggressivenessProfile.for_level(level, overrides)


__all__ = [
    "AGGRESSIVENESS_LEVELS",
    "AggressivenessProfile",
    "DEFAULT_PROFILES",
    "classify",
    "directional_participation",
    "probabilities",
    "resolve",
    "window_volatility",
]
