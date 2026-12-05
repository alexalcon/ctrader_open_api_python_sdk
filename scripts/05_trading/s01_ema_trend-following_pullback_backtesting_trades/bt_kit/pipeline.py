"""
pipeline.py -- One-day S01 backtest pipeline (Component: pipeline)

Runs Stage 04 (data -> indicators -> HTF map -> features -> regime
labels) and Stage 05 (scanner -> planner -> simulator) for one chart day
and returns everything the runners need to report and draw it. Shared by
`run_backtest.py` (one day) and `run_portfolio.py` (many days), so both
always trade the exact same logic.

Invariants:
    - Stage 04 is called exactly as `plot_s01_regimes.py` calls it, so
      the trades sit on the regimes that chart shows.
    - Each day is independent: features and the HTF map are rebuilt as
      of that day's start, and the book is flat at the day's end.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from chart_kit import config as kit_config
from chart_kit.data import day_bounds, load_or_download
from chart_kit.indicators import add_m1_indicators
from chart_kit.levels import LevelMap, build_level_map
from s01_kit.classifier import classify
from s01_kit.features import build_features

from bt_kit import config
from bt_kit.planner import Skip
from bt_kit.risk import RiskManager
from bt_kit.simulator import Trade, day_positions, run_day

REGIME_SIGN = {"BULL": 1, "BEAR": -1, "NONE": 0}


@dataclass
class DayResult:
    """Inputs and outputs of one backtested day."""

    day: date
    m1: pd.DataFrame  # M1 bars with indicators, warm-up included
    labels: pd.DataFrame  # classifier output over the full frame
    level_map: LevelMap
    first_i: int  # full-frame position of the day's first bar
    trades: list[Trade]
    skips: list[Skip]


def backtest_day(day: date, refresh: bool = False,
                 risk: RiskManager | None = None) -> DayResult:
    """
    Backtest the S01 pullback trades of one chart day.

    Parameters
    ----------
    day : date
        Chart day in CHART_TZ.
    refresh : bool
        Re-download the day's bars even if the CSV cache exists.
    risk : RiskManager, optional
        Shared account / rule engine; None takes every valid plan.

    Returns
    -------
    DayResult
        Trades, rejected setups and the context to chart them.

    Raises
    ------
    ValueError
        If the day has no M1 bars (weekend, holiday) or too little
        history for the HTF map.
    """
    frames = load_or_download(day, refresh=refresh)
    m1 = add_m1_indicators(frames["M1"])
    as_of = pd.Timestamp(day_bounds(day)[0]).tz_convert("UTC")
    level_map = build_level_map(frames, m1, as_of)
    features = build_features(m1, frames["H1"], level_map)
    labels = classify(features)

    regime = labels["regime"].map(REGIME_SIGN).to_numpy()
    atr = (features["atr_pips"] * kit_config.PIP).to_numpy()
    entry_ok = labels["regime_level"].isin(config.ENTRY_LEVELS).to_numpy()
    trades, skips = run_day(m1, regime, entry_ok, atr, level_map, day,
                            risk)
    first_i = int(day_positions(m1.index, day)[0])
    return DayResult(day, m1, labels, level_map, first_i, trades, skips)
