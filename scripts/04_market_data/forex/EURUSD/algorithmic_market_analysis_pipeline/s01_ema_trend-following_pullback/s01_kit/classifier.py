"""
classifier.py -- S01 trend-pullback regime classifier (Component: strategy)

Maps the causal feature frame to a per-bar S01 suitability score and a
regime label, then groups the bars into regions for the chart.

Algorithm (per M1 bar t, direction d in {+1, -1} from the trend gate):
    1. Gate: d = 0 (EMA 20 / EMA 200 / slope disagree) -> score 0.
    2. Components c_i in [0, 1], each read in the direction d:
           slope, separation, efficiency, structure, integrity,
           htf_bias, pullback
       ramped linearly between the config.RAMP bounds.
    3. Raw score = 100 * sum(w_i * c_i) * room_factor * vol_factor.
    4. Score = EMA(raw, SCORE_SMOOTH); level from config.LEVELS.
    5. Hysteresis: a BULL / BEAR regime opens at score >= HIGH and
       stays open while score >= EXIT_SCORE and d is not reversed.

Output contract:
    regime in {'BULL', 'BEAR', 'NONE'}
    level  in {'VERY_HIGH', 'HIGH', 'MEDIUM', 'LOW'}
    Only BULL / BEAR bars are S01-eligible; NONE means no trade.

Invariants:
    - Deterministic and causal: a bar's label depends only on features
      at or before it, so the same rules can run live.
    - Every point of the score traces back to a named component, so a
      label can always be explained (see `explain`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from s01_kit import config

COMPONENTS = tuple(config.WEIGHTS)


# ─────────────────────────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────────────────────────


def ramp(x: pd.Series, lo: float, hi: float) -> pd.Series:
    """Linear map of `x` from [lo, hi] to [0, 1], clipped; NaN -> 0."""
    return ((x - lo) / (hi - lo)).clip(0.0, 1.0).fillna(0.0)


def factor(x: pd.Series, lo: float, hi: float, floor: float) -> pd.Series:
    """Penalty factor: `floor` at or below `lo`, 1 at or above `hi`."""
    return floor + (1.0 - floor) * ramp(x, lo, hi)


def component_scores(f: pd.DataFrame) -> pd.DataFrame:
    """
    Score each S01 component in [0, 1] in the bar's trend direction.

    Parameters
    ----------
    f : pd.DataFrame
        Output of features.build_features.

    Returns
    -------
    pd.DataFrame
        One column per component plus room_factor and vol_factor.
    """
    d = f["direction"]
    bull = d > 0

    def pick(bull_col: str, bear_col: str) -> pd.Series:
        """Read the bull or bear version of a feature per bar."""
        return f[bull_col].where(bull, f[bear_col])

    c = pd.DataFrame(index=f.index)
    c["slope"] = ramp(d * f["slope_atr"], *config.RAMP["slope"])
    c["separation"] = ramp(d * f["sep_atr"], *config.RAMP["separation"])
    # Signed ER: a straight move against the trend scores zero.
    c["efficiency"] = ramp(d * f["er"], *config.RAMP["efficiency"])
    c["structure"] = pick("struct_bull", "struct_bear")
    c["integrity"] = ramp(pick("integrity_bull", "integrity_bear"),
                          *config.RAMP["integrity"])
    c["htf_bias"] = pick("htf_bull", "htf_bear")
    c["pullback"] = ramp(f["touches"], *config.RAMP["pullback"])

    c["room_factor"] = factor(pick("room_bull", "room_bear"),
                              *config.ROOM_RAMP)
    c["vol_factor"] = factor(f["atr_pips"], *config.VOL_RAMP_PIPS)
    return c


def level_of(score: float) -> str:
    """Return the suitability level name for a 0-100 score."""
    for name, bound in config.LEVELS:
        if score >= bound:
            return name
    return config.LEVELS[-1][0]


# ─────────────────────────────────────────────────────────────────────────────
# Regime state machine
# ─────────────────────────────────────────────────────────────────────────────


def regime_states(score: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """
    Apply entry / exit hysteresis to the smoothed score.

    Parameters
    ----------
    score : np.ndarray
        Smoothed suitability score per bar.
    direction : np.ndarray
        Trend gate per bar, +1 / -1 / 0.

    Returns
    -------
    np.ndarray
        +1 (BULL), -1 (BEAR) or 0 (NONE) per bar.
    """
    enter = dict(config.LEVELS)["HIGH"]
    state = np.zeros(len(score), dtype=int)
    current = 0
    for t, (s, d) in enumerate(zip(score, direction)):
        if current != 0 and (s < config.EXIT_SCORE or d == -current):
            current = 0
        if current == 0 and d != 0 and s >= enter:
            current = int(d)
        state[t] = current
    return state


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Region:
    """A contiguous run of S01-eligible bars in one direction."""

    regime: str  # 'BULL' | 'BEAR'
    start: pd.Timestamp  # first bar open, UTC
    end: pd.Timestamp  # last bar open, UTC
    i0: int  # first bar position in the classified frame
    i1: int  # last bar position (inclusive)
    peak_level: str  # highest level reached inside the region
    mean_score: float
    peak_score: float


def classify(f: pd.DataFrame) -> pd.DataFrame:
    """
    Label every bar with an S01 regime, score and suitability level.

    Parameters
    ----------
    f : pd.DataFrame
        Output of features.build_features (warm-up included).

    Returns
    -------
    pd.DataFrame
        Component scores plus raw_score, score, level, regime and
        regime_level ('VERY_HIGH' / 'HIGH' inside a regime, else '').
    """
    c = component_scores(f)
    weighted = sum(config.WEIGHTS[k] * c[k] for k in COMPONENTS)
    raw = (100.0 * weighted / sum(config.WEIGHTS.values())
           * c["room_factor"] * c["vol_factor"])
    raw = raw.where(f["direction"] != 0, 0.0)

    out = c.copy()
    out["direction"] = f["direction"]
    out["raw_score"] = raw
    out["score"] = raw.ewm(span=config.SCORE_SMOOTH, adjust=False).mean()
    out["level"] = out["score"].map(level_of)

    state = regime_states(out["score"].to_numpy(),
                          f["direction"].to_numpy())
    out["regime"] = np.select([state > 0, state < 0], ["BULL", "BEAR"],
                              default="NONE")
    # Inside a regime the hysteresis band (EXIT_SCORE..HIGH) still counts
    # as HIGH: the trend was established and has not been invalidated.
    very_high = dict(config.LEVELS)["VERY_HIGH"]
    out["regime_level"] = np.where(
        state == 0, "",
        np.where(out["score"] >= very_high, "VERY_HIGH", "HIGH"))
    out["signed_score"] = out["score"] * np.sign(f["direction"])
    return out


def find_regions(labels: pd.DataFrame) -> list[Region]:
    """
    Group consecutive BULL / BEAR bars into regions.

    Regions shorter than MIN_REGION_BARS are dropped: this is a display
    filter only, the per-bar labels keep them.

    Parameters
    ----------
    labels : pd.DataFrame
        Output of `classify`, usually sliced to the chart day.

    Returns
    -------
    list of Region
        Regions in time order.
    """
    regime = labels["regime"].to_numpy()
    regions: list[Region] = []
    i0 = 0
    for i in range(1, len(regime) + 1):
        if i < len(regime) and regime[i] == regime[i0]:
            continue
        if regime[i0] != "NONE" and i - i0 >= config.MIN_REGION_BARS:
            part = labels.iloc[i0:i]
            peak = ("VERY_HIGH" if (part["regime_level"] == "VERY_HIGH")
                    .any() else "HIGH")
            regions.append(Region(regime[i0], part.index[0],
                                  part.index[-1], i0, i - 1, peak,
                                  float(part["score"].mean()),
                                  float(part["score"].max())))
        i0 = i
    return regions


def explain(labels: pd.DataFrame, region: Region) -> pd.Series:
    """
    Return the mean of every component over a region.

    Parameters
    ----------
    labels : pd.DataFrame
        Output of `classify`.
    region : Region
        Region to explain; its i0/i1 index into `labels`.

    Returns
    -------
    pd.Series
        Mean component value (0-1) and penalty factors.
    """
    cols = list(COMPONENTS) + ["room_factor", "vol_factor"]
    return labels.iloc[region.i0:region.i1 + 1][cols].mean()
